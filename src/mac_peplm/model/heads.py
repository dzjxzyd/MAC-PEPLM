"""Full pretraining model: encoder + untied vocabulary head + gated pooling + training-only descriptor head."""
import math

from torch import nn

from .backbone import MacConfig, MacEncoder
from .pooling import GatedPool, slot_mean


class MacPepLM(nn.Module):
    def __init__(self, config: MacConfig):
        super().__init__()
        d = config.hidden_size
        self.config = config
        self.encoder = MacEncoder(config)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.pool = GatedPool(d)
        self.mtr = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, config.n_descriptors))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for b in self.encoder.blocks:                    # residual outputs start small
            for w in (b.attn.out.weight, b.down.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * config.num_hidden_layers))

    def encode(self, b):
        return self.encoder(b["input_ids"], b["r_idx"], b["l_idx"], b["s_idx"], b["cu_seqlens"])

    def slots(self, hidden, b):
        return slot_mean(hidden, b["slot"], b["n_slots"], b["valid"])

    def pooled(self, slots, b):
        return self.pool(slots, b["slot_owner"], b["n_seq"])

    def embed(self, b):
        """Sequence vectors z_pep for downstream use."""
        return self.pooled(self.slots(self.encode(b), b), b)
