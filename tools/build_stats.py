"""Additive coefficients for natural peptides and the z-score statistics of the 32 descriptors on a balanced mixture."""
import json

import numpy as np

from mac_peplm.chem.descriptors import NAMES, fit_additive, natural_descriptors, transform
from mac_peplm.data.sources import BUILT
from mac_peplm.data.stores import ModStore, NaturalStore

W, error = fit_additive()
print("descriptors masked for natural peptides:", [n for n, e in error.items() if e >= 1e-3 and n != "FractionCSP3"])
nat, rng = NaturalStore(), np.random.default_rng(0)
parts = [np.stack([natural_descriptors(nat[int(i)], W) for i in rng.integers(20000, len(nat), 20000)])]
for name in ("virtual", "real"):
    s = ModStore(name)
    parts.append(np.asarray(s.desc[np.sort(rng.integers(2000, len(s), 10000))], np.float64))
x = transform(np.concatenate(parts))
mean, std = np.nanmean(x, 0), np.maximum(np.nanstd(x, 0), 1e-3)
np.savez(BUILT / "descriptor_stats.npz", W=W, mean=mean, std=std)
json.dump({n: [float(m), float(s)] for n, m, s in zip(NAMES, mean, std)}, (BUILT / "descriptor_stats.json").open("w"), indent=1)
print("statistics written")
