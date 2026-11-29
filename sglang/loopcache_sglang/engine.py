from sglang.srt.entrypoints.engine import Engine as SGLangEngine

from .frontend import init_tokenizer
from .settings import LoopCacheArgs
from .worker import run_scheduler_process


class Engine(SGLangEngine):
    server_args_class = LoopCacheArgs
    init_tokenizer_manager_func = staticmethod(init_tokenizer)
    run_scheduler_process_func = staticmethod(run_scheduler_process)
