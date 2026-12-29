"""Collect the ESM-2 650M mean-pooled protein vectors computed by the BILN-SMILES-BERT campaign (read only) into one file."""
import hashlib
from pathlib import Path

import torch

from mac_peplm.inference.downstream import ESM_STORE, PPI, ppi_data

root = Path("/scratch/duz/peptide-llm/BILN-SMILES-BERT/runs/sonic_20261020_bsmi3/cache/embeddings/bsmi_seed42")
out, missing = {}, 0
for task in PPI:
    files = {f.stem: f for f in (root / task / "esm2_650m").rglob("*.pt")}
    parts, _ = ppi_data(task)
    for seq in {s for p in parts for s in p[1]}:
        f = files.get(hashlib.md5(seq.encode()).hexdigest())
        if f is None:
            missing += 1
        elif seq not in out:
            out[seq] = torch.load(f, weights_only=True).float().flatten()
if missing or {v.shape for v in out.values()} != {(1280,)}:
    raise SystemExit(f"missing {missing}; shapes { {tuple(v.shape) for v in out.values()} }")
torch.save(out, ESM_STORE)
print(len(out), "proteins")
