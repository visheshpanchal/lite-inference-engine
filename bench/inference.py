import time

import torch
from huggingface_hub import snapshot_download

from bench.engine import Engine
from model.qwen3 import Qwen3CausalLM
from model.config import Config
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
PATH = Path.home() / "models"

snapshot_download(MODEL,cache_dir=PATH)
MODEL_PATH = PATH / "blobs" / "6f"/"6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223"

class Inference:
    def __init__(self, config: Config, mc: dict):
        self.config = config
        self.mc = mc
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = Qwen3CausalLM(config, mc).to(device=config.device, dtype=config.dtype)
        self.model.load_state_dict(safe_open(str(MODEL_PATH), framework="pt").get_tensors())
        self.model.eval()
        self.tok.padding_side = "left"

    def process(self, engine: Engine):
        prompts = engine.get_prompts()

        # Send Request time.
        t_send = time.perf_counter()
        self.mc["t_send"] = t_send

        # Prompt encoding
        tokens = self.tok.encode(prompts, padding=True)
        tokens = torch.tensor(tokens, device=self.config.device)
        outs = self.model.generate(tokens)
        texts = self.tok.batch_decode(outs)

        t_end  = time.perf_counter()

        self.mc["t_end"] = t_end

        return texts



