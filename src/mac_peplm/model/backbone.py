"""24-layer pre-RMSNorm SwiGLU bidirectional encoder over packed sequences (spec 4.1, 4.2)."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .rope_2d import rope_2d, rotate

try:
    from flash_attn import flash_attn_varlen_func
except ImportError:                                      # CPU tests; the GPU jobs check that this import works
    flash_attn_varlen_func = None


@dataclass
class MacConfig:
    vocab_size: int = 512
    num_hidden_layers: int = 24
    hidden_size: int = 768
    num_attention_heads: int = 12
    intermediate_size: int = 1792
    norm_eps: float = 1e-5
    n_scales: int = 4
    n_descriptors: int = 32
    attention: str = "flash"                             # "flash" (FlashAttention-2, cu_seqlens) or "sdpa" (padded)
    checkpointing: bool = False
    compiled: bool = True                                # fuse the element-wise parts on GPU; same weights, same mathematics


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.impl = c.num_attention_heads, c.attention
        self.qkv = nn.Linear(c.hidden_size, 3 * c.hidden_size, bias=False)
        self.out = nn.Linear(c.hidden_size, c.hidden_size, bias=False)

    def forward(self, x, rope, seqlens):
        q, k, v = self.qkv(x).view(x.shape[0], 3, self.heads, -1).unbind(1)
        q, k = rotate(q, *rope), rotate(k, *rope)
        if self.impl == "flash":
            cu, longest = seqlens
            y = flash_attn_varlen_func(q, k, v, cu, cu, longest, longest, causal=False)
        else:
            y = padded_attention(q, k, v, *seqlens)
        return self.out(y.flatten(1))


def padded_attention(q, k, v, cu, longest):
    """Reference implementation: one padded row per sequence, padding masked."""
    n = (cu[1:] - cu[:-1]).long()
    mask = torch.arange(longest, device=q.device)[None] < n[:, None]
    def pad(t):
        p = t.new_zeros(len(n), longest, *t.shape[1:])
        p[mask] = t
        return p.transpose(1, 2)
    y = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=mask[:, None, None])
    return y.transpose(1, 2)[mask]


# GPU fast path. Norms, rotary embedding and SwiGLU are many small element-wise operations that cost more time than the matrix
# products; torch.compile fuses them (2.4x faster on an L40S). Precision is spelled out instead of relying on autocast, and the
# .float() after each output projection keeps inductor from fusing a float32 residual with a bfloat16 product (dtype error in 2.6).
_BF16 = torch.bfloat16


def _rms(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _attention_inputs(x, cos, sin, norm, qkv, heads, eps):
    q, k, v = F.linear(_rms(x, norm, eps).to(_BF16), qkv.to(_BF16)).view(-1, 3, heads, qkv.shape[1] // heads).unbind(1)
    return rotate(q, cos, sin), rotate(k, cos, sin), v


def _residual_update(x, y, out, norm, up, down, eps):
    x = x + F.linear(y, out.to(_BF16)).float()
    a, b = F.linear(_rms(x, norm, eps).to(_BF16), up.to(_BF16)).chunk(2, -1)
    return x + F.linear(F.silu(a) * b, down.to(_BF16)).float()


_attention_inputs = torch.compile(_attention_inputs, dynamic=True)
_residual_update = torch.compile(_residual_update, dynamic=True)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fast, self.eps = c.compiled and c.attention == "flash", c.norm_eps
        self.norm1, self.attn = nn.RMSNorm(c.hidden_size, c.norm_eps), Attention(c)
        self.norm2 = nn.RMSNorm(c.hidden_size, c.norm_eps)
        self.up = nn.Linear(c.hidden_size, 2 * c.intermediate_size, bias=False)
        self.down = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x, rope, seqlens):
        if self.fast and x.is_cuda:
            cu, longest = seqlens
            with torch.autocast("cuda", enabled=False):
                q, k, v = _attention_inputs(x.float(), *rope, self.norm1.weight, self.attn.qkv.weight, self.attn.heads, self.eps)
                y = flash_attn_varlen_func(q, k, v, cu, cu, longest, longest, causal=False)
                return _residual_update(x.float(), y.flatten(1), self.attn.out.weight, self.norm2.weight, self.up.weight, self.down.weight, self.eps)
        x = x + self.attn(self.norm1(x), rope, seqlens)
        a, b = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class MacEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.scales = nn.Embedding(c.n_scales, c.hidden_size)
        self.norm_in = nn.RMSNorm(c.hidden_size, c.norm_eps)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.norm_out = nn.RMSNorm(c.hidden_size, c.norm_eps)

    def forward(self, input_ids, r_idx, l_idx, s_idx, cu_seqlens):
        """All index tensors are flat (T,); cu_seqlens (n_seq + 1,) int32 marks the sequence borders. Returns (T, D)."""
        seqlens = cu_seqlens, int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
        rope = rope_2d(r_idx, l_idx, self.config.hidden_size // self.config.num_attention_heads)
        x = self.norm_in(self.tokens(input_ids) + self.scales(s_idx))
        for block in self.blocks:
            if self.config.checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, rope, seqlens, use_reentrant=False)
            else:
                x = block(x, rope, seqlens)
        return self.norm_out(x)
