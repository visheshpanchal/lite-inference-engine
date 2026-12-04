import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.kv_cache import KVCache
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

    def forward(self, x: torch.Tensor, cos, sin, attn_mask, cache: KVCache) -> torch.Tensor:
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

    def forward(self, input_ids: torch.Tensor, cache: KVCache):
        B, T = input_ids.shape
        past = 0
        if self.cfg.use_cache:
            past = cache.lengths[0]  # return last token index
        S = past + T

        d = self.embed_tokens(input_ids)  # B, T, D

        # POS embedding
        pos = torch.arange(past, S, device=input_ids.device).unsqueeze(0).expand(B, T)
        cos, sin = self.rope(pos, d.dtype)

        # Mask
        attn_mask = torch.ones((T, S), dtype=torch.bool, device=input_ids.device).tril(diagonal=past)

        for layer in self.layers:
            d = layer(d, cos, sin, attn_mask, cache)

        return self.norm(d)


class Qwen3CausalLM(nn.Module):
    def __init__(self, cfg: Config, mc: dict):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.mc = mc

    def forward(self, input_ids: torch.Tensor, cache: KVCache):
        logits = self.lm_head(self.model(input_ids, cache)).float()
        return logits

    @torch.no_grad()
    def generate(self, input_ids, cache: KVCache, max_next_token=256, eos_token_ids=(151645, 151643)):

        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        n_out = torch.zeros(input_ids.size(0), dtype=torch.int)

        cache.reset_cache()
        logits = self(input_ids, cache)
        t_n = torch.full((input_ids.size(0),), float("nan"), dtype=torch.float64)
        t_i = []
        for index in range(max_next_token):
            logits = logits[:, -1, :]  # last token
            next_token = torch.argmax(torch.softmax(logits, dim=-1), dim=-1)
            next_token = next_token.unsqueeze(-1)

            if input_ids.is_cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            if index == 0:
                # first output token arrived
                self.mc["t_1"] = t
            t_i.append(t)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            is_eos = torch.isin(next_token.squeeze(1),
                                torch.tensor(eos_token_ids, device=input_ids.device))
            newly_finished = is_eos & ~finished
            t_n[newly_finished.cpu()] = t
            n_out += (~finished).int().cpu()
            finished |= is_eos
            if finished.all():
                break

            if self.cfg.use_cache:
                logits = self(next_token, cache)
            else:
                logits = self(input_ids, cache)

        t_n[~finished.cpu()] = t_i[-1]
        self.mc["t_n"] = t_n
        self.mc["n_out"] = n_out
        self.mc["t_i"] = t_i
        return input_ids
