import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.kv_cache import ContinuousKVCache
from model.config import Config
from model.norm import RMSNorm
from model.rope import apply_rope


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, H_kv, S, d_h) -> (B, H_kv * n_rep, S, d_h). Each KV head is shared by n_rep query heads."""
    if n_rep == 1:
        return x
    B, H_kv, S, d_h = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, S, d_h).reshape(B, H_kv * n_rep, S, d_h)


class GroupQueryAttention(nn.Module):

    def __init__(self, config: Config, layer_index: int) -> None:
        super(GroupQueryAttention, self).__init__()
        self.cfg = config
        self.layer_index = layer_index

        self.q_proj = nn.Linear(config.hidden_size, config.num_q_heads * config.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=config.attention_bias)

        # Qk-Norm
        self.q_norm = RMSNorm(config.head_dim, config.rms_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_eps)

        # out proj
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size,
                                bias=config.attention_bias)

    def reshape_tensor(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        return x.view(B, T, self.cfg.num_attention_heads, self.cfg.head_dim)

    def forward(self, x: torch.Tensor, cos, sin, attn_mask: torch.Tensor, cache: ContinuousKVCache) -> torch.Tensor:
        B, T, hidden_dim = x.shape

        q = self.q_proj(x).view(B, T, self.cfg.num_q_heads, self.cfg.head_dim)  # B, T, 16, 128
        k = self.k_proj(x).view(B, T, self.cfg.num_kv_heads, self.cfg.head_dim)  # B, T, 8 , 128
        v = self.v_proj(x).view(B, T, self.cfg.num_kv_heads, self.cfg.head_dim)  # B, T, 8, 128

        q_norm = self.q_norm(q).transpose(1, 2)  # B, 16, T, 128
        k_norm = self.k_norm(k).transpose(1, 2)  # B, 8, T , 128
        v = v.transpose(1, 2)  # # B, 8, T, 128

        q = apply_rope(q_norm, cos, sin)
        k = apply_rope(k_norm, cos, sin)

        if self.cfg.use_cache:
            cache.update(self.layer_index, k, v)
            k, v = cache.get(self.layer_index, self.cfg.device)

        k = repeat_kv(k, self.cfg.num_reps)
        v = repeat_kv(v, self.cfg.num_reps)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        out = out.transpose(1, 2).reshape(B, T, self.cfg.num_attention_heads * self.cfg.head_dim)

        return self.o_proj(out)
