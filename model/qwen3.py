import torch.nn as nn
import torch.nn.functional as F
from model.norm import RMSNorm
import torch

from model.config import Config
from model.attention import GroupQueryAttention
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
    def __init__(self, cfg: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.mlp = MLP(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.self_attn = GroupQueryAttention(cfg)

    def forward(self, x: torch.Tensor, cos, sin, attn_mask) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x


class Qwen3(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([DecoderLayer(cfg) for i in range(cfg.num_layers)])
        self.rope = RotaryEmbedding(self.cfg.head_dim, self.cfg.rope_theta)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)

    def forward(self, input_ids: torch.Tensor):
        B, T = input_ids.shape

        d = self.embed_tokens(input_ids)  # B, T, D

        # POS embedding
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0).expand(B, T)

        cos, sin = self.rope(pos, d.dtype)

        # Mask
        attn_mask = torch.ones((T, T), dtype=torch.bool, device=input_ids.device).tril(diagonal=0)


        for layer in self.layers:
            d = layer(d, cos, sin, attn_mask)

        return self.norm(d)

class Qwen3CausalLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        logits = self.lm_head(self.model(input_ids)).float()
        return logits

    @torch.no_grad()
    def generate(self, input_ids, max_next_token=256, eos_token_ids=(151645, 151643)):

        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        for _ in range(max_next_token):
            logits = self(input_ids)
            logits = logits[:, -1, :]  # last token
            next_token = torch.argmax(torch.softmax(logits, dim=-1), dim=-1)
            next_token = next_token.unsqueeze(-1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            finished |= torch.isin(next_token.squeeze(1),
                                   torch.tensor(eos_token_ids, device=input_ids.device))
            if finished.all():
                break

        return input_ids




