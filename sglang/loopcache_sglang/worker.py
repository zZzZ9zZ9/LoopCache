import logging
import signal
import time
from collections import deque
from http import HTTPStatus

import psutil
import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.distributed import (
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
)
from sglang.srt.managers import io_struct as io
from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH, Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.server_args import set_global_server_args_for_scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import configure_logger, kill_itself_when_parent_died

from sglang.srt.utils.hf_transformers_utils import attach_additional_stop_token_ids

from loopcache.capacity import available_bytes, kv_bytes_per_token

from .decoder import DecodeRequest, VerifiedDecoder
from .model import load_model, resolve_model_name


logger = logging.getLogger(__name__)


def token_capacity(model, args, config, prefill_chunk):
    batch_size = args.max_running_requests
    itemsize = model.dtype.itemsize
    hidden = config.hidden_size
    local_intermediate = (config.intermediate_size + args.tp_size - 1) // args.tp_size
    q_width = model.local_q_heads * config.head_dim
    kv_width = model.local_kv_heads * config.head_dim
    kv = kv_bytes_per_token(config, model.total_depth, model.dtype)
    kv = kv * model.local_kv_heads // config.num_key_value_heads
    seed_bank = hidden * (4 + itemsize) if model.family != "ouro" else 0
    lanes = max(model.total_depth, 32 if model.family != "ouro" else 10)
    split_workspace = (
        4 * lanes * model.local_q_heads * (config.head_dim + 2) + 511
    ) // 512
    position_bytes = kv + seed_bank + split_workspace + 16
    activation_bytes = itemsize * (
        4 * hidden + max(3 * local_intermediate, 4 * q_width + 2 * kv_width)
    )
    graph_bytes = batch_size * lanes * (8 * config.vocab_size + 8 * hidden * itemsize)
    free = available_bytes(model.device)
    usable = free - (512 << 20) - graph_bytes
    slots = max(
        usable // (position_bytes + activation_bytes),
        (usable - batch_size * prefill_chunk * activation_bytes) // position_bytes,
    )
    return min(slots, int(free * args.mem_fraction_static) // position_bytes)


class LoopCacheScheduler(Scheduler):
    def __init__(self, args, ports, gpu, rank, dp_rank):
        self.server_args = args
        self.tp_rank = self.attn_tp_rank = rank
        self.pp_rank = self.attn_cp_rank = 0
        self.dp_rank = dp_rank or 0
        self.tp_size = args.tp_size
        self.enable_trace = False
        self.recv_skipper = self.input_blocker = None
        self.max_recv_per_poll = 128
        self.current_scheduler_metrics_enabled = False
        self.stream_interval = args.stream_interval
        self.disaggregation_mode = DisaggregationMode.NULL
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.pending = deque()
        self.active = {}
        self.generated = 0
        self.busy_seconds = 0.0

        set_global_server_args_for_scheduler(args)
        torch.cuda.set_device(gpu)
        set_custom_all_reduce(not args.disable_custom_all_reduce)
        address = args.dist_init_addr or f"127.0.0.1:{ports.nccl_port}"
        if args.dp_size > 1 and args.nnodes == 1:
            address = f"127.0.0.1:{ports.nccl_port}"
        init_distributed_environment(
            backend="nccl",
            world_size=self.tp_size,
            rank=rank,
            local_rank=gpu,
            distributed_init_method=f"tcp://{address}",
            timeout=args.dist_timeout,
        )
        initialize_model_parallel(tensor_model_parallel_size=self.tp_size)
        self.tp_group = get_tp_group()
        self.tp_cpu_group = self.tp_group.cpu_group
        self.init_ipc_channels(ports)
        self.model_config = args.get_model_config()
        name = args.loopcache_model or resolve_model_name(args.model_path)
        model = load_model(
            name,
            args.model_path,
            device=torch.device("cuda", gpu),
            batch_size=args.max_running_requests,
            tp_group=self.tp_group,
            dtype=self.model_config.dtype,
            context_target=self.model_config.context_len,
        )
        self.tokenizer = None if args.skip_tokenizer_init else model.tokenizer
        if self.tokenizer is not None:
            attach_additional_stop_token_ids(self.tokenizer)
        config = self.model_config.hf_config
        prefill_chunk = (
            args.chunked_prefill_size
            if args.chunked_prefill_size > 0
            else self.model_config.context_len
        )
        budget = token_capacity(
            model, args, config, min(prefill_chunk, self.model_config.context_len)
        )
        budget_tensor = torch.tensor([budget], dtype=torch.int64)
        torch.distributed.all_reduce(
            budget_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        self.max_total_num_tokens = min(
            int(budget_tensor.item()), args.max_total_tokens or budget
        )
        if self.max_total_num_tokens < 2:
            raise ValueError("Insufficient free memory for a recurrent KV cache")
        self.max_req_input_len = (
            min(self.model_config.context_len, self.max_total_num_tokens) - 1
        )
        self.decoder = VerifiedDecoder(
            model,
            method=args.loopcache_method,
            seed=args.random_seed,
            prefill_chunk=prefill_chunk,
            cyclic_min_tokens=args.loopcache_cyclic_min_tokens,
            cuda_graph=not args.disable_cuda_graph,
            max_total_tokens=self.max_total_num_tokens,
        )

    def get_load(self, request=None):
        waiting = len(self.pending)
        used = self.max_total_num_tokens - self.decoder.available_tokens
        return io.GetLoadReqOutput(
            dp_rank=self.dp_rank,
            num_reqs=waiting + len(self.active),
            num_waiting_reqs=waiting,
            num_tokens=used + sum(len(req.origin_input_ids) for req in self.pending),
            ts_tic=time.perf_counter(),
        )

    def validate_request(self, message):
        params = message.sampling_params
        if (
            not message.input_ids
            or min(message.input_ids) < 0
            or max(message.input_ids) >= self.model_config.vocab_size
        ):
            return "Expected nonempty input token IDs inside the model vocabulary"
        if params.top_k != 1:
            return "Set temperature to 0 for greedy LoopCache decoding"
        if (
            params.min_new_tokens
            or params.frequency_penalty
            or params.presence_penalty
            or params.repetition_penalty != 1
        ):
            return "LoopCache requires unmodified greedy logits"
        if any(
            (
                params.regex,
                params.ebnf,
                params.json_schema,
                params.structural_tag,
                params.logit_bias,
                message.custom_logit_processor,
            )
        ):
            return "Logit constraints are unavailable for LoopCache decoding"
        if any(
            (
                message.return_logprob,
                message.return_hidden_states,
                message.return_routed_experts,
                message.return_entropy,
            )
        ):
            return "LoopCache returns verified token IDs and text"
        if any(
            (
                message.mm_inputs,
                message.input_embeds,
                message.session_params,
                message.lora_id,
            )
        ):
            return "LoopCache expects a text generation request"
        if self.tokenizer is None and (params.stop_strs or params.stop_regex_strs):
            return "Text stopping conditions require a tokenizer"
        if len(message.input_ids) + params.max_new_tokens > min(
            self.model_config.context_len, self.max_total_num_tokens
        ):
            return "Requested prompt and output exceed the context or KV capacity"
        limit = self.server_args.max_queued_requests
        if limit is not None and len(self.pending) >= limit:
            return "Generation queue is full"
        return None

    def enqueue(self, message):
        req = Req(
            message.rid,
            message.input_text,
            message.input_ids or [],
            message.sampling_params,
            stream=message.stream,
            eos_token_ids=self.model_config.hf_eos_token_id,
            vocab_size=self.model_config.vocab_size,
            http_worker_ipc=message.http_worker_ipc,
            disagg_mode=self.disaggregation_mode,
        )
        req.tokenizer = self.tokenizer
        if req.sampling_params.max_new_tokens is None:
            limit = min(self.model_config.context_len, self.max_total_num_tokens)
            req.sampling_params.max_new_tokens = max(
                0, limit - len(req.origin_input_ids)
            )
        error = self.validate_request(message)
        if error:
            req.finished_reason = FINISH_ABORT(
                error, HTTPStatus.BAD_REQUEST, "BadRequestError"
            )
        elif req.sampling_params.max_new_tokens == 0:
            req.finished_reason = FINISH_LENGTH(0)
        else:
            req.time_stats.wait_queue_entry_time = time.perf_counter()
            self.pending.append(req)
            return
        self.stream_output_generation([req], False)

    def abort(self, message):
        cancelled = [
            req
            for req in [*self.pending, *self.active.values()]
            if message.abort_all or req.rid == message.rid
        ]
        if not cancelled:
            return
        rids = {req.rid for req in cancelled}
        self.pending = deque(req for req in self.pending if req.rid not in rids)
        self.decoder.discard(rids)
        for req in cancelled:
            self.active.pop(req.rid, None)
            req.finished_reason = FINISH_ABORT("Request aborted")
        self.stream_output_generation(cancelled, False)

    def handle(self, msg):
        if isinstance(msg, io.TokenizedGenerateReqInput):
            self.enqueue(msg)
        elif isinstance(msg, io.BatchTokenizedGenerateReqInput):
            for item in msg.batch:
                self.enqueue(item)
        elif isinstance(msg, io.AbortReq):
            self.abort(msg)
        elif isinstance(msg, io.RpcReqInput):
            if self.recv_from_rpc is not None:
                self.recv_from_rpc.send_pyobj(
                    io.RpcReqOutput(False, f"Unsupported LoopCache RPC {msg.method}")
                )
        else:
            output = self.control(msg)
            if output is not None:
                self.send_to_tokenizer.send_output(output, msg)

    def control(self, msg):
        if isinstance(msg, io.GetInternalStateReq):
            return io.GetInternalStateReqOutput(
                internal_state=dict(
                    method=self.server_args.loopcache_method,
                    token_capacity=self.max_total_num_tokens,
                    running_requests=len(self.active),
                    waiting_requests=len(self.pending),
                )
            )
        if isinstance(msg, io.FlushCacheReqInput):
            idle = not (self.pending or self.active)
            if idle:
                self.decoder.flush()
            return io.FlushCacheReqOutput(success=idle)
        if isinstance(msg, io.GetLoadReqInput):
            return self.get_load()
        if isinstance(msg, io.GetLoadsReqInput):
            used = self.max_total_num_tokens - self.decoder.available_tokens
            limit = self.server_args.max_running_requests
            return io.GetLoadsReqOutput(
                dp_rank=self.dp_rank,
                timestamp=time.time(),
                num_running_reqs=len(self.active),
                num_waiting_reqs=len(self.pending),
                num_used_tokens=used,
                max_total_num_tokens=self.max_total_num_tokens,
                token_usage=used / self.max_total_num_tokens,
                gen_throughput=self.generated / self.busy_seconds
                if self.busy_seconds
                else 0.0,
                cache_hit_rate=0.0,
                utilization=len(self.active) / limit,
                max_running_requests=limit,
            )
        logger.warning("Unsupported LoopCache control message %s", type(msg).__name__)
        return None

    def publish(self, chunks):
        ready = []
        completed = []
        for rid, tokens in chunks.items():
            if not tokens:
                continue
            req = self.active[rid]
            for token in tokens:
                req.output_ids.append(token)
                self.generated += 1
                req.check_finished()
                if req.finished():
                    completed.append(rid)
                    break
            ready.append(req)
        if ready:
            self.stream_output_generation(ready, False)
        if completed:
            self.decoder.discard(completed)
            for rid in completed:
                del self.active[rid]

    def admit(self):
        rows = []
        admitted = []
        while self.pending and len(rows) < self.decoder.available_slots:
            req = self.pending[0]
            row = DecodeRequest(
                req.rid, req.origin_input_ids, req.sampling_params.max_new_tokens
            )
            if not self.decoder.can_admit([*rows, row]):
                break
            rows.append(row)
            admitted.append(self.pending.popleft())
        if rows:
            started = time.perf_counter()
            for req in admitted:
                req.time_stats.forward_entry_time = (
                    req.time_stats.prefill_start_time_host
                ) = started
                self.active[req.rid] = req
            first = self.decoder.admit(rows)
            for req in admitted:
                req.time_stats.prefill_end_time_host = time.perf_counter()
            self.publish(first)

    @torch.inference_mode()
    def run(self):
        while True:
            if not self.active and not self.pending and self.idle_sleeper is not None:
                self.idle_sleeper.poller.poll(1000)
            for message in self.recv_requests():
                self.handle(message)
            if self.active or self.pending:
                start = time.perf_counter()
                self.admit()
                if self.active:
                    self.publish(self.decoder.step())
                self.busy_seconds += time.perf_counter() - start


def run_scheduler_process(
    server_args,
    port_args,
    gpu_id,
    tp_rank,
    attn_cp_rank,
    moe_dp_rank,
    moe_ep_rank,
    pp_rank,
    dp_rank,
    pipe_writer,
):
    kill_itself_when_parent_died()
    configure_logger(server_args, prefix=f" LoopCache TP{tp_rank}")
    parent = psutil.Process().parent()
    try:
        scheduler = LoopCacheScheduler(server_args, port_args, gpu_id, tp_rank, dp_rank)
        pipe_writer.send(
            dict(
                status="ready",
                max_total_num_tokens=scheduler.max_total_num_tokens,
                max_req_input_len=scheduler.max_req_input_len,
            )
        )
        scheduler.run()
    except Exception:
        logger.exception("LoopCache scheduler failed on rank %s", tp_rank)
        parent.send_signal(signal.SIGQUIT)
        raise
