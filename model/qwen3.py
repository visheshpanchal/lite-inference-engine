import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.kv_cache import ContinuousKVCache
from model.attention import GroupQueryAttention
from model.config import Config
from model.norm import RMSNorm
from model.rope import RotaryEmbedding


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Config, index: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.mlp = MLP(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.self_attn = GroupQueryAttention(cfg, index)
        self.layer_index = index

    def forward(self, x: torch.Tensor, cos, sin, attn_mask, cache: ContinuousKVCache) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x


class Qwen3(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.num_layers)])
        self.rope = RotaryEmbedding(self.cfg.head_dim, self.cfg.rope_theta)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)

    def forward(self, input_ids: torch.Tensor, cache: ContinuousKVCache, start_pos: torch.Tensor):
        B, T = input_ids.shape
        d = self.embed_tokens(input_ids)  # B, T, D

        # This will extend each batch into seq of token bcz we need to calculate attn metrics for each batch
        q_pos = start_pos[:, None] + torch.arange(T, device=input_ids.device)  # B, T
        cos, sin = self.rope(q_pos, d.dtype)

        S = int(q_pos.max()) + 1
        k_pos = torch.arange(S, device=input_ids.device)
        attn_mask = (k_pos[None, None, :] <= q_pos[:, :, None]).unsqueeze(1)  # B, 1, T, S

        for layer in self.layers:
            d = layer(d, cos, sin, attn_mask, cache)

        return self.norm(d)


class Qwen3CausalLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, cache: ContinuousKVCache, start_pos: torch.Tensor | None = None):
        logits = self.lm_head(self.model(input_ids, cache, start_pos)).float()
        return logits

    @torch.no_grad()
    def generate_continuous_batch(self, input_ids: torch.Tensor, cache: ContinuousKVCache, slots: list[int]):
        """
        prefill: input_ids (1, prompt_len), slots [slot]
        decode : input_ids (B, 1) last token of every running request, slots
        """
        T = input_ids.size(1)
        start_pos = cache.begin_step(slots, T)
        logits = self(input_ids, cache, start_pos)
        cache.end_step(T)
        return torch.argmax(logits[:, -1, :], dim=-1)