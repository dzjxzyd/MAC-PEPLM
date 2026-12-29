"""Does familiarity separate the classes? Smoke model: it saw rows 2000-51999 of real.* only, so positives split into seen / in the corpus but
not seen by this model / nowhere in the corpus. Score 1: fine-tuned fold 0. Score 2: no training at all, mean masked-token loss per peptide."""
import json, sys
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import roc_auc_score
import run_pepbench as R
from mac_peplm.data.dataset import pack, to_device
from mac_peplm.data.stores import ModStore
from mac_peplm.inference.embedder import load_model
from mac_peplm.tokenizer.tokenizer import MacTokenizer
from mac_peplm.data.sources import BUILT
dev = torch.device("cuda"); tok = MacTokenizer(BUILT / "vocab.json")
store = ModStore("real"); every = ["|".join(store[i]) for i in range(len(store))]
smoke, corpus = set(every[2000:52000]), set(every)
model = load_model(Path("/workspace/mac_peplm_vm/runs/vm1/smoke/model.pt"), dev).eval()
mask = tok.id["<mask>"]
def auc(name, y, s, g):
    out = []
    for label, sel in (("all positives", g >= 0), ("seen by this model", g == 2), ("in corpus, not seen by this model", g == 1), ("not in corpus", g == 0)):
        k = (y == 0) | ((y == 1) & sel); n = int(((y == 1) & sel).sum())
        out.append(f"{label} (n={n}) {roc_auc_score(y[k], s[k]):.3f}" if n >= 5 else f"{label} (n={n}) -")
    print(name, "| ROC-AUC of negatives vs:", "; ".join(out), flush=True)
for d in ("nc-antibacterial", "nc-antimicrobial", "nc-hemolytic"):
    table = json.loads((R.CACHE / f"{d}.json").read_text())["slots"]; keys = ["|".join(table[s]) for s in R.peptides(d)]
    y = R.labels(d); g = np.array([2 if k in smoke else 1 if k in corpus else 0 for k in keys])
    f = Path(f"/workspace/pepbench/test/mac/{d}/fold0.npz")
    if f.exists():
        z = np.load(f); auc(f"{d} fine-tuned, test split 0", z["actual"], z["pred"], g[z["index"]])
    pick = np.random.default_rng(0).permutation(len(y))[:900]; score = np.zeros(len(pick)); rng = np.random.default_rng(1)
    for k in range(0, len(pick), 60):
        rows, where = [], []
        for i in pick[k:k + 60]:
            ids = tok.slot_tokens(table[R.peptides(d)[i]] if False else keys[i].split("|")); x, r, l, sc = tok.assemble(ids); x = np.array(x)
            for rep in range(4):                           # four random 20 % maskings
                m = np.zeros(len(x), bool); m[1:-1] = rng.random(len(x) - 2) < 0.2
                if not m.any(): m[1 + rng.integers(len(x) - 2)] = True
                rows.append((np.where(m, mask, x), r, l, sc, np.where(m, x, -100), len(ids))); where.append(np.searchsorted(pick[k:k + 60], i) if False else list(pick[k:k + 60]).index(i))
        b = to_device(pack(rows, tok), dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            h = model.encode(b); keep = b["labels"] >= 0; ce = F.cross_entropy(model.lm_head(h[keep]).float(), b["labels"][keep], reduction="none")
        own = torch.tensor(where, device=dev)[b["seq"][keep]]; n = min(60, len(pick) - k)
        s = torch.zeros(n, device=dev).index_add(0, own, ce) / torch.zeros(n, device=dev).index_add(0, own, torch.ones_like(ce)); score[k:k + n] = -s.cpu().numpy()
    auc(f"{d} no training, pretraining likelihood", y[pick], score, g[pick])
