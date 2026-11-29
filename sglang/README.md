# LoopCache for SGLang

Serve a looped transformer with SGLang’s HTTP server or Python engine. LoopCache uses the same checkpoint to propose and verify tokens. It refines drafts at intermediate loop depths and emits tokens from the full-depth verification path.

## Quick start

Use Linux with NVIDIA CUDA, Python 3.10 or newer, and a C compiler with Python development headers for Triton. Install the adapter in a fresh environment and run the commands below from the LoopCache repository root. The adapter imports the shared decoder and kernels from the top-level `loopcache/` package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ./sglang
python -m loopcache_sglang.launch_server \
    --model-path ByteDance/Ouro-1.4B \
    --trust-remote-code \
    --port 30000
```

Generate a greedy completion with the native SGLang endpoint. The response includes the decoded text, output token IDs, and token counts.

```bash
curl -sS http://127.0.0.1:30000/generate \
    -H 'Content-Type: application/json' \
    -d '{"text":"The capital city of France is","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

Use `"stream": true` in the request for server-sent events. The server also accepts OpenAI-compatible requests at `/v1/completions`. Pass a local checkpoint directory to `--model-path`. If the directory has a custom name, identify its architecture with `--loopcache-model`, for example `--loopcache-model ouro-1.4b`.

## Python engine

```python
from loopcache_sglang.engine import Engine


def main():
    engine = Engine(model_path="ByteDance/Ouro-1.4B", trust_remote_code=True)
    try:
        results = engine.generate(
            ["The purpose of a KV cache is", "One plus one equals"],
            {"temperature": 0, "max_new_tokens": 32},
        )
        for result in results:
            print(result["text"])
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
```

Pass a list of prompts to generate one result per sample. The HTTP endpoint accepts a list in the `text` field or a list of token ID arrays in `input_ids`. The scheduler batches compatible requests, and each request keeps its own generation and stopping state.

## Decoding schedules

Select a schedule at launch with `--loopcache-method`. With `auto`, the scheduler uses each request’s prompt length to choose between dynamic draft refinement and cyclic KV scheduling. To set the minimum prompt length for cyclic scheduling, pass `--loopcache-cyclic-min-tokens N` with `auto`.

| Method | Draft and verification behavior |
| --- | --- |
| `1` | Refine the active draft as tokens progress through recurrent depths. A replacement invalidates its dependent suffix. |
| `2` | Rotate the prefix KV depth each step. The speculative path uses the scheduled cache, and the verification path recomputes at matching depths before committing tokens. |
| `3` | Extend the cyclic schedule with depth-dependent access to a draft’s own KV at selected shallow layers. |

SGLang handles tokenization, request transport, streaming, and detokenization. The LoopCache worker groups compatible requests, advances speculative and verification state on the GPU, and hands verified tokens back to SGLang for per-request stopping. Supported checkpoints include the Ouro and Ouro Thinking 1.4B and 2.6B models, Huginn-3.5B, and the Raven Llama-3.2, OLMo-2, and TinyLlama variants.

## Run a workload

With the server running, send the repository’s LongBench prompts concurrently. Each input line accepts a `prompt` string or an `input_ids` array and an optional `id`.

```bash
python -m loopcache_sglang.benchmark --input examples/longbench.jsonl \
    --concurrency 2 --max-new-tokens 32 --fixed-tokens --warmup
```

The client prints one JSON record per request in input order, then a summary with elapsed wall time and aggregate output tokens per second. Request latency includes server queueing, prefill, decoding, and the HTTP round trip. The optional warm-up request runs before the timer starts.

The adapter targets [SGLang 0.5.9](https://github.com/sgl-project/sglang/tree/v0.5.9). For the method overview and citation, see the [LoopCache project](../README.md).
