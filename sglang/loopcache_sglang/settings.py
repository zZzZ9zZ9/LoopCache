import json
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from transformers import PretrainedConfig
from sglang.srt.server_args import ServerArgs

from loopcache.config import MODELS


@dataclass
class LoopCacheArgs(ServerArgs):
    model_path: str = MODELS["ouro-1.4b"].repo_id
    loopcache_method: str = "auto"
    loopcache_model: str | None = None
    loopcache_cyclic_min_tokens: int | None = None

    def __post_init__(self):
        if self.loopcache_method not in ("auto", "1", "2", "3", 1, 2, 3):
            raise ValueError("loopcache_method must be auto, 1, 2 or 3")
        if self.loopcache_model is not None and self.loopcache_model not in MODELS:
            raise ValueError(f"Unknown LoopCache model {self.loopcache_model!r}")
        if self.pp_size != 1 or self.attn_cp_size != 1 or self.enable_dp_attention:
            raise ValueError(
                "LoopCache supports tensor-parallel groups and data-parallel replicas"
            )
        if self.speculative_algorithm or self.quantization or self.enable_lora:
            raise ValueError(
                "LoopCache requires recurrent weights in their native precision"
            )
        if self.disaggregation_mode != "null" or self.is_embedding:
            raise ValueError("LoopCache serves text generation")
        if self.loopcache_cyclic_min_tokens is not None and (
            type(self.loopcache_cyclic_min_tokens) is not int
            or self.loopcache_cyclic_min_tokens < 1
        ):
            raise ValueError("loopcache_cyclic_min_tokens must be a positive integer")
        if self.chunked_prefill_size is None:
            self.chunked_prefill_size = 512
        if self.chunked_prefill_size != -1 and self.chunked_prefill_size < 1:
            raise ValueError(
                "chunked_prefill_size must be positive, or -1 for a full prefill"
            )
        if self.max_running_requests is None:
            self.max_running_requests = 8
        if self.max_running_requests < 1:
            raise ValueError("max_running_requests must be positive")
        if not self.trust_remote_code:
            raise ValueError(
                "Pass trust_remote_code=True or --trust-remote-code to load the recurrent checkpoint"
            )
        if self.tokenizer_worker_num != 1:
            raise ValueError("LoopCache uses one SGLang tokenizer manager per server")
        if self.tokenizer_path not in (None, self.model_path):
            raise ValueError("Use the tokenizer packaged with the recurrent checkpoint")
        if not Path(self.model_path).is_dir():
            repo_id = self.model_path
            self.served_model_name = self.served_model_name or repo_id
            self.model_path = snapshot_download(repo_id, revision=self.revision)
            self.tokenizer_path = self.model_path
        if self.random_seed is None:
            self.random_seed = 1234
        if self.dtype == "auto":
            self.dtype = "bfloat16"
        self.disable_radix_cache = True
        self.disable_overlap_schedule = True
        self.sleep_on_idle = True
        config, _ = PretrainedConfig.get_config_dict(
            self.model_path, revision=self.revision
        )
        native_length = config.get("max_position_embeddings", config.get("block_size"))
        if native_length:
            overrides = json.loads(self.json_model_override_args)
            overrides["max_position_embeddings"] = max(
                native_length, self.context_length or 0
            )
            self.json_model_override_args = json.dumps(overrides)
        super().__post_init__()
