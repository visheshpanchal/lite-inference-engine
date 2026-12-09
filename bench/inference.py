import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

from bench.data_models import Request
from bench.kv_cache import ContinuousKVCache
from model.config import Config as ModelConfig
from model.qwen3 import Qwen3CausalLM

MODEL = "Qwen/Qwen3-0.6B"
PATH = Path.home() / "models"

snapshot_download(MODEL, cache_dir=PATH)
MODEL_PATH = PATH / "blobs" / "6f" / "6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223"


class Inference:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = Qwen3CausalLM(config).to(device=config.device, dtype=config.dtype)
        self.model.load_state_dict(safe_open(str(MODEL_PATH), framework="pt").get_tensors())
        self.model.eval()

    def encode(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tok.encode(text)

    def decode_token(self, token_id: int) -> str:
        return self.tok.decode([token_id])

    def prefill(self, request: Request, cache: ContinuousKVCache) -> int:
        """Prompt KV Cache"""
        request.metrics.t_process = time.perf_counter()
        input_ids = torch.tensor([request.prompt_token_ids], device=self.config.device)
        next_tokens = self.model.generate_continuous_batch(input_ids, cache, [request.slot])
        return int(next_tokens[0])

    def decode(self, requests: list[Request], cache: ContinuousKVCache) -> list[int]:
        """Single token decode"""
        input_ids = torch.tensor([[r.last_token_id] for r in requests], device=self.config.device)
        next_tokens = self.model.generate_continuous_batch(input_ids, cache, [r.slot for r in requests])
        return next_tokens.tolist()
