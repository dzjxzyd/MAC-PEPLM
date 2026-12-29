"""Does my evaluation code give the older campaigns' score when it is fed their own frozen peptide vectors? usage: ppi_equiv.py ARM TASK [EPOCHS]"""
import hashlib, sys, time
from pathlib import Path
import torch
from mac_peplm.inference import downstream as D
arm, task = sys.argv[1:3]
C = Path("/scratch/duz/peptide-llm")
run, enc = {"helm": ("HELM-CONTROL-BERT/runs/sonic_20261008_helm", "helm_seed42"), "bsmi": ("BILN-SMILES-BERT/runs/sonic_20261020_bsmi3", "bsmi_seed42")}[arm]
folder = next((C / run / "cache/embeddings" / enc / task).glob("*/*/drug"))
torch.set_num_threads(8)
t0 = time.time()
(tr, te), epochs = D.ppi_data(task)
if arm == "bsmi":                                                   # the cache is keyed by the BSMI string, my code by the HELM string
    import pandas as pd
    stem = D.PPI[task][0]; m = {}
    for part in ("train", "test"):
        d = pd.read_csv(D.DOWNSTREAM / f"{stem}_{part}.csv", low_memory=False)
        m.update(zip(d["Peptide_HELM"], d["Peptide_BILN"]))
key = (lambda k: m[k]) if arm == "bsmi" else (lambda k: k)
drug, missing = {}, 0
for k in dict.fromkeys([*tr[0], *te[0]]):
    f = folder / (hashlib.md5(key(k).encode()).hexdigest() + ".pt")
    if f.exists(): drug[k] = torch.load(f, weights_only=True).float()
    else: missing += 1
print(arm, task, "vectors", len(drug), "missing", missing, "%.0f s" % (time.time() - t0), flush=True)
if len(sys.argv) > 3: D.PPI[task] = (D.PPI[task][0], int(sys.argv[3]))
target = torch.load(D.ESM_STORE, weights_only=True)
t1 = time.time()
r, _, _ = D.fit_ppi(task, "head", 42, torch.device("cpu"), drug, target)
print(arm, task, "epochs", D.PPI[task][1], {k: round(float(v), 4) for k, v in r.items()}, "%.0f s" % (time.time() - t1), flush=True)
