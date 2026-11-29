from collections import defaultdict
from dataclasses import dataclass
from sys import maxsize

import torch

from loopcache.batching import capture
from loopcache.batching.decoder import CyclicDecoder
from loopcache.batching.dynamic import DynamicDecoder
from loopcache.config import resolve_config


@dataclass(frozen=True)
class DecodeRequest:
    rid: str
    input_ids: list[int]
    max_new_tokens: int


def _capture(model, engine):
    group = getattr(model, "tp_group", None)
    if not hasattr(group, "graph_capture") or group.world_size == 1:
        return capture(model, engine)
    stream = torch.cuda.Stream(device=model.device)
    stream.wait_stream(torch.cuda.current_stream(model.device))
    communicator = group.ca_comm
    if communicator is not None:
        previous = communicator.disabled
        communicator.disabled = True
    try:
        with group.graph_capture(stream=stream):
            engine.cycle()
            engine.reset()
            torch.cuda.synchronize(model.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                engine.cycle()
            engine.reset()
    finally:
        if communicator is not None:
            communicator.disabled = previous
    torch.cuda.current_stream(model.device).wait_stream(stream)
    return graph


class _Batch:
    def __init__(self, model, requests, config, seed, prefill_chunk, cuda_graph):
        self.model = model
        self.budget = requests[0].max_new_tokens
        self.graph = None
        self.capture = cuda_graph
        self.engine = None
        prepared = self.prefill(requests, seed, prefill_chunk)
        self.shape = (config["method"], self.budget, len(requests), prepared.capacity)
        self.reserved = len(requests) * prepared.capacity
        self.state_bank = model.state_bank
        ctx = model._request_context
        self.rotary = (
            model.model.freqs_cis
            if model.family == "huginn"
            else ctx.rotary_owner.rotary_emb
        )
        self.context_key = ctx.active_key
        self.metadata = model.context_metadata
        self.tables = model._batch_pointer_tables
        if self.budget > 1:
            dynamic = config["method"] == 1
            cls = DynamicDecoder if dynamic else CyclicDecoder
            self.engine = cls(model, prepared, self.budget, config["options"], ())
            self.cycles = model.total_depth if dynamic else 1
            block_size = self.cycles if dynamic else self.engine.width
            self.offsets = torch.arange(
                min(block_size, self.budget - 1), device=model.device
            )

    def prefill(self, requests, seed, prefill_chunk):
        self.rids = [r.rid for r in requests]
        self.active = {rid: i for i, rid in enumerate(self.rids)}
        self.model._batch_engine = None
        self.model._batch_pointer_tables = {}
        with self.model.attention_context():
            prepared = self.model.prepare_batch(
                [r.input_ids for r in requests], self.budget, seed, prefill_chunk
            )
        self.first = prepared.logits.argmax(-1).tolist()
        return prepared

    def reuse(self, requests, seed, prefill_chunk):
        self.bind()
        self.model.reusable_cache = self.engine.cache
        try:
            prepared = self.prefill(requests, seed, prefill_chunk)
        finally:
            self.model.reusable_cache = None
        engine = self.engine
        lengths = (
            engine.prompt_lengths
            if isinstance(engine, DynamicDecoder)
            else engine.prompt_length
        )
        lengths.copy_(prepared.lengths)
        first = prepared.logits.argmax(-1)
        engine.initial["tokens"][:, 0].copy_(first)
        engine.initial["output"][:, 0].copy_(first)
        engine.reset()

    def bind(self):
        model = self.model
        model.batch_size = len(self.rids)
        model._batch_engine = self.engine
        model._batch_pointer_tables = self.tables
        model.state_bank = self.state_bank
        ctx = model._request_context
        ctx.active_key = self.context_key
        model.context_metadata = self.metadata
        if model.family == "huginn":
            model.model.freqs_cis = self.rotary
        else:
            ctx.rotary_owner.rotary_emb = self.rotary

    def advance(self):
        if self.engine is None:
            return {}
        self.bind()
        if self.capture and self.graph is None:
            disabled = set(range(len(self.rids))) - set(self.active.values())
            self.graph = _capture(self.model, self.engine)
            if disabled:
                self.engine.finished[list(disabled)] = True
        prev = self.engine.count.clone()
        for _ in range(self.cycles):
            if self.graph is None:
                self.engine.cycle()
            else:
                self.graph.replay()
        cols = (prev[:, None] + self.offsets).clamp(max=self.budget)
        delta = self.engine.count - prev
        packed = torch.cat(
            (delta[:, None], self.engine.output.gather(1, cols)), dim=1
        ).tolist()
        return {rid: packed[i][1 : 1 + packed[i][0]] for rid, i in self.active.items()}

    def remove(self, rid):
        index = self.active.pop(rid)
        if self.active and self.engine is not None:
            self.engine.finished[index] = True

    def close(self):
        if self.graph is not None:
            self.graph.reset()
        if self.model._batch_engine is self.engine:
            self.model._batch_engine = None
        if self.model._batch_pointer_tables is self.tables:
            self.model._batch_pointer_tables = {}
        if self.model.state_bank is self.state_bank:
            self.model.state_bank = None


class VerifiedDecoder:
    def __init__(
        self,
        model,
        *,
        method="auto",
        seed=1234,
        prefill_chunk=256,
        cuda_graph=True,
        max_total_tokens=None,
        cyclic_min_tokens=None,
    ):
        if prefill_chunk < 1 or (max_total_tokens is not None and max_total_tokens < 1):
            raise ValueError("Prefill chunk size and token capacity must be positive")
        if cyclic_min_tokens is not None and (
            type(cyclic_min_tokens) is not int or cyclic_min_tokens < 1
        ):
            raise ValueError("cyclic_min_tokens must be a positive integer")
        group = getattr(model, "tp_group", None)
        if isinstance(group, torch.distributed.ProcessGroup):
            world = group.size()
        else:
            world = group.world_size if group is not None else 1
        if cyclic_min_tokens is None and model.name == "ouro-1.4b":
            cyclic_min_tokens = {1: 16384, 2: 32768, 4: 49152, 8: 98304}.get(world)
        self.cyclic_min_tokens = cyclic_min_tokens
        self.long_method = resolve_config(model.name, method, maxsize)["method"]
        self.model = model
        self.method = method
        self.seed = seed
        self.prefill_chunk = prefill_chunk
        self.cuda_graph = cuda_graph
        self.token_limit = maxsize if max_total_tokens is None else max_total_tokens
        self.batches = []
        self.idle = None
        self.by_rid = {}

    @property
    def available_slots(self):
        return self.model.max_batch_size - len(self.by_rid)

    @property
    def available_tokens(self):
        return self.token_limit - sum(batch.reserved for batch in self.batches)

    @staticmethod
    def request_cost(request):
        return len(request.input_ids) + request.max_new_tokens

    def _groups(self, requests):
        groups = defaultdict(list)
        model = self.model
        ctx = model._request_context
        for request in requests:
            capacity = self.request_cost(request)
            length = len(request.input_ids)
            if self.method == "auto" and self.cyclic_min_tokens is not None:
                method = 1 if length < self.cyclic_min_tokens else self.long_method
            else:
                method = resolve_config(model.name, self.method, length)["method"]
            extended = capacity > ctx.original_length and ctx.mode == "yarn"
            fixed = model.family != "ouro" or (extended and ctx.target_length is None)
            length_key = capacity if fixed else (capacity - 1).bit_length()
            groups[method, request.max_new_tokens, extended, length_key].append(request)
        return groups

    def can_admit(self, requests):
        groups = self._groups(requests)
        required = sum(
            len(rows) * max(map(self.request_cost, rows)) for rows in groups.values()
        )
        return (
            len(requests) <= self.available_slots and required <= self.available_tokens
        )

    @torch.inference_mode()
    def admit(self, requests):
        requests = list(requests)
        rids = {r.rid for r in requests}
        if len(rids) != len(requests) or rids.intersection(self.by_rid):
            raise ValueError("Generation request IDs must be unique")
        if any(not len(r.input_ids) or r.max_new_tokens < 1 for r in requests):
            raise ValueError("Expected a nonempty prompt and a positive output budget")
        if not self.can_admit(requests):
            raise ValueError("Requests exceed available decode capacity")
        groups = self._groups(requests)
        added = []
        try:
            if self.idle is not None:
                for key, rows in groups.items():
                    shape = (
                        key[0],
                        key[1],
                        len(rows),
                        max(map(self.request_cost, rows)),
                    )
                    if self.idle.shape == shape:
                        batch, self.idle = self.idle, None
                        added.append(batch)
                        batch.reuse(rows, self.seed, self.prefill_chunk)
                        del groups[key]
                        break
                self.flush()
            for key, rows in groups.items():
                config = resolve_config(self.model.name, key[0], len(rows[0].input_ids))
                batch = _Batch(
                    self.model,
                    rows,
                    config,
                    self.seed,
                    self.prefill_chunk,
                    self.cuda_graph,
                )
                added.append(batch)
        except Exception:
            for batch in added:
                batch.close()
            raise
        self.batches.extend(added)
        first = {}
        for batch in added:
            for rid, token in zip(batch.rids, batch.first):
                self.by_rid[rid] = batch
                first[rid] = [token]
        return first

    @torch.inference_mode()
    def step(self):
        tokens = {}
        for batch in self.batches:
            tokens.update(batch.advance())
        return tokens

    @torch.inference_mode()
    def discard(self, rids):
        for rid in sorted(rids):
            batch = self.by_rid.pop(rid, None)
            if batch is not None:
                batch.remove(rid)
                if not batch.active:
                    self.batches.remove(batch)
                    if batch.graph is not None and hasattr(
                        self.model, "reusable_cache"
                    ):
                        self.flush()
                        self.idle = batch
                    else:
                        batch.close()

    def flush(self):
        if self.idle is not None:
            self.idle.close()
            self.idle = None
