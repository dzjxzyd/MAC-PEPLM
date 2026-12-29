"""Split-head 2D rotary embedding: channels 0..31 rotate with the residue index, 32..63 with the intra-residue index (spec 4.3)."""
import torch


def frequencies(dim, base, device=None):
    return base ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)


def rope_2d(r_idx, l_idx, head_dim=64, theta_r=10000.0, theta_l=1000.0):
    """(cos, sin), each (T, head_dim / 2): the first half of the frequencies belongs to r, the second to l."""
    half = head_dim // 2
    a = torch.cat([r_idx.float()[:, None] * frequencies(half, theta_r, r_idx.device),
                   l_idx.float()[:, None] * frequencies(half, theta_l, l_idx.device)], dim=-1)
    return a.cos(), a.sin()


def rotate(x, cos, sin):
    """x: (T, heads, head_dim); consecutive channel pairs are rotated."""
    dtype = x.dtype
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).to(dtype)
