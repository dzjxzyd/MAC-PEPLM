"""Residue-first two-level pooling (spec 4.4): token mean inside each slot, then gated attention over the slots."""
import torch
from torch import nn


def slot_mean(hidden, slot, n_slots, valid):
    """Mean hidden vector of every slot; valid masks out <pad>, <bos>, <eos>, <sep> and <noop>."""
    h = hidden[valid].float()
    out = h.new_zeros(n_slots, h.shape[1]).index_add_(0, slot[valid], h)
    count = h.new_zeros(n_slots).index_add_(0, slot[valid], h.new_ones(len(h)))
    return out / count.clamp(min=1)[:, None]


class GatedPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj, self.score = nn.Linear(dim, dim, bias=False), nn.Linear(dim, 1, bias=False)

    def forward(self, slots, owner, n_seq):
        """slots (S, D), owner (S,) = sequence of each slot -> (n_seq, D)."""
        a = self.score(torch.tanh(self.proj(slots))).squeeze(-1).float()
        top = a.new_full((n_seq,), -torch.inf).scatter_reduce(0, owner, a, "amax")
        w = (a - top[owner].detach()).exp()
        w = w / w.new_zeros(n_seq).index_add(0, owner, w)[owner]
        return slots.new_zeros(n_seq, slots.shape[1], dtype=torch.float32).index_add(0, owner, w[:, None] * slots.float())
