from fastapi import BackgroundTasks
from sglang.srt.entrypoints.engine import init_tokenizer_manager
from sglang.srt.managers import io_struct as io
from sglang.srt.managers.tokenizer_manager import TokenizerManager


class GenerationChannel:
    def __init__(self, socket):
        self.socket = socket

    def send_pyobj(self, message, *args, **kwargs):
        if not isinstance(
            message,
            (
                io.TokenizedGenerateReqInput,
                io.BatchTokenizedGenerateReqInput,
                io.AbortReq,
                io.GetInternalStateReq,
                io.GetLoadReqInput,
                io.GetLoadsReqInput,
                io.FlushCacheReqInput,
                io.WatchLoadUpdateReq,
                io.ActiveRanksOutput,
            ),
        ):
            raise ValueError(
                f"Unsupported LoopCache operation {type(message).__name__}"
            )
        return self.socket.send_pyobj(message, *args, **kwargs)


class LoopCacheTokenizer(TokenizerManager):
    def _check_ids(self, ids):
        seen = set()
        for rid in ids:
            if not isinstance(rid, str) or not rid:
                raise ValueError("Request IDs must be nonempty strings")
            if rid in seen or rid in self.rid_to_state:
                raise ValueError(f"Duplicate request ID {rid!r}")
            seen.add(rid)

    def _should_use_batch_tokenization(self, batch_size, requests):
        return batch_size > 0

    async def _batch_tokenize_and_process(self, batch_size, obj):
        if super()._should_use_batch_tokenization(batch_size, obj):
            return await super()._batch_tokenize_and_process(batch_size, obj)
        return [await self._tokenize_one_request(obj[i]) for i in range(batch_size)]

    def _send_one_request(self, obj, tokenized_obj, created_time=None):
        self._check_ids((obj.rid,))
        return super()._send_one_request(obj, tokenized_obj, created_time)

    def _send_batch_request(self, obj, tokenized_objs, created_time=None):
        ids = [item.rid for item in tokenized_objs]
        self._check_ids(ids)
        if self.server_args.dp_size > 1:
            for i, item in enumerate(tokenized_objs):
                super()._send_one_request(obj[i], item, created_time)
        else:
            super()._send_batch_request(obj, tokenized_objs, created_time)
        for rid in ids:
            self.rid_to_state[rid].loopcache_owner = obj

    def create_abort_task(self, obj):
        async def abort_owned_requests():
            for rid, state in list(self.rid_to_state.items()):
                if getattr(state, "loopcache_owner", state.obj) is obj:
                    self.abort_request(rid)

        tasks = BackgroundTasks()
        tasks.add_task(abort_owned_requests)
        return tasks

    async def pause_generation(self, request):
        raise ValueError("Use abort_request to cancel LoopCache generation")

    async def update_weights_from_disk(self, request):
        raise ValueError("Load a new LoopCache engine to change checkpoints")

    def init_ipc_channels(self, port_args):
        super().init_ipc_channels(port_args)
        self.send_to_scheduler = GenerationChannel(self.send_to_scheduler)


def init_tokenizer(server_args, port_args):
    return init_tokenizer_manager(server_args, port_args, LoopCacheTokenizer)
