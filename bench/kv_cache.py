from dataclasses import dataclass

import torch


@dataclass
class KVCacheConfig:
    num_layers: int = 28
    batch_size: int = 4
    num_heads: int = 8
    head_dim: int = 128
    max_seq_len: int = 265
    device: torch.device = torch.device('cuda')
    dtype: torch.dtype = torch.bfloat16


class KVCache:
    """
    This is simple implementation of KV cache

    """

    def __init__(self, config: KVCacheConfig):
        self.config = config
        self.shape = (config.num_layers, config.batch_size, config.num_heads, config.max_seq_len, config.head_dim)
        print(f"Cache Device: {self.config.device}")
        # Cache
        self.k_cache = self._alloc()
        self.v_cache = self._alloc()

        self.lengths = [0] * config.num_layers

    def _alloc(self) -> torch.Tensor:
        # When we have GPU but want to test KV cache on CPU RAM
        pin = self.config.device == "cpu" and torch.cuda.is_available()

        return torch.empty(self.shape, pin_memory=pin, device=self.config.device, dtype=self.config.dtype)

    def layer_check(self, layer_index):
        if not 0 <= layer_index < self.config.num_layers:
            return False

        return True

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):

        if not self.layer_check(layer_idx):
            raise Exception(f"Layer {layer_idx} is not valid")

        if k_new.shape != v_new.shape:
            raise Exception(f"K {k_new.shape} and V {v_new.shape} shape is not valid")

        b, h, t, d = k_new.shape  # Batch, Heads, Tokens, Head dim

        if (b, h, d) != (self.config.batch_size, self.config.num_heads, self.config.head_dim):
            raise Exception(f"B {b}, H {h}, D {d} shape is not valid should be match "
                            f"with {self.config.batch_size, self.config.num_heads, self.config.head_dim}")

        start = self.lengths[layer_idx]
        end = start + t

        if end > self.config.max_seq_len:
            raise Exception(f"Layer {layer_idx} is too long")

        self.k_cache[layer_idx, :, :, start:end].copy_(k_new)
        self.v_cache[layer_idx, :, :, start:end].copy_(v_new)
        self.lengths[layer_idx] = end

    def get(self, layer_idx: int, device: torch.device | str):
        if not self.layer_check(layer_idx):
            raise Exception(f"Layer {layer_idx} is not valid.")
        n = self.lengths[layer_idx]
        return (
            self.k_cache[layer_idx, :, :, :n].to(device=device),
            self.v_cache[layer_idx, :, :, :n].to(device=device)
        )

    def reset_cache(self):
        self.lengths = [0] * self.config.num_layers
