import argparse
import sys

from sglang.srt.entrypoints.http_server import launch_server

from loopcache.config import MODELS

from .frontend import init_tokenizer
from .settings import LoopCacheArgs
from .worker import run_scheduler_process


def main():
    parser = argparse.ArgumentParser(description="Serve LoopCache with SGLang.")
    LoopCacheArgs.add_cli_args(parser)
    parser.add_argument(
        "--loopcache-method", choices=("auto", "1", "2", "3"), default="auto"
    )
    parser.add_argument("--loopcache-model", choices=MODELS)
    parser.add_argument("--loopcache-cyclic-min-tokens", type=int)
    argv = sys.argv[1:]
    if not any(arg.split("=", 1)[0] in ("--model", "--model-path") for arg in argv):
        argv = ["--model-path", LoopCacheArgs.model_path, *argv]
    args = LoopCacheArgs.from_cli_args(parser.parse_args(argv))
    launch_server(
        args,
        init_tokenizer_manager_func=init_tokenizer,
        run_scheduler_process_func=run_scheduler_process,
    )


if __name__ == "__main__":
    main()
