# We will qwen3-0.6B param model
from dataclasses import dataclass

import torch


@dataclass
class Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_kv_heads: int = 8
    head_dim: int = 128
    num_q_heads: int = 16
    attention_bias: bool = False
    num_attention_heads: int = 16
    num_reps: int = 2

    num_layers: int = 28

    # RMS Norm
    rms_eps: float = 1e-6

    # Rope
    rope_theta: float = 1_000_000.0

    # Device and Tensor config
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16

    # Cache
    use_cache: bool = True
