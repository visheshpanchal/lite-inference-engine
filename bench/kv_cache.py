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


class ContinuousKVCache:
    """
    KVCache for continuous layers
    """

    def __init__(self, config: KVCacheConfig):
        self.config = config
        shape = (config.num_layers, config.batch_size, config.num_heads, config.max_seq_len, config.head_dim)
        self.k_cache = torch.zeros(shape, device=config.device, dtype=config.dtype)
        self.v_cache = torch.zeros(shape, device=config.device, dtype=config.dtype)

        self.seq_lens = [0] * config.batch_size  # tokens stored per slot
        self.free_slots = list(range(config.batch_size))

        self._slots: list[int] = []
        self._slot_index: torch.Tensor | None = None
        self._start: list[int] = []
        self._kv_len = 0

    def has_free_slot(self) -> bool:
        return len(self.free_slots) > 0

    def allocate(self) -> int:
        slot = self.free_slots.pop(0)
        self.seq_lens[slot] = 0
        return slot

    def free(self, slot: int):
        self.seq_lens[slot] = 0
        self.free_slots.append(slot)


    def begin_step(self, slots: list[int], num_tokens: int) -> torch.Tensor:
        self._slots = list(slots)
        self._slot_index = torch.tensor(slots, device=self.config.device)
        self._start = [self.seq_lens[s] for s in slots]
        self._kv_len = max(self._start) + num_tokens
        if self._kv_len > self.config.max_seq_len:
            raise Exception(f"Sequence length {self._kv_len} exceeds max_seq_len {self.config.max_seq_len}")
        return torch.tensor(self._start, device=self.config.device)

    def end_step(self, num_tokens: int):
        for s in self._slots:
            self.seq_lens[s] += num_tokens

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        b, h, t, d = k_new.shape
        if b != len(self._slots):
            raise Exception(f"Batch {b} does not match active slots {len(self._slots)}")
        for i, (slot, start) in enumerate(zip(self._slots, self._start)):
            self.k_cache[layer_idx, slot, :, start:start + t].copy_(k_new[i])
            self.v_cache[layer_idx, slot, :, start:start + t].copy_(v_new[i])

    def get(self, layer_idx: int, device: torch.device | str):
        k = self.k_cache[layer_idx, self._slot_index, :, :self._kv_len]
        v = self.v_cache[layer_idx, self._slot_index, :, :self._kv_len]
        return k.to(device=device), v.to(device=device) # (B,H,kv_len, D)
