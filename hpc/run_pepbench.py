"""PepBenchmark (arXiv 2604.10531, PepBenchData-50) with the paper's protocol. Finished runs are skipped, several workers share the list.

Single peptides: fine-tuning for at most 50 epochs, batch 64, AdamW 5e-5 decaying linearly to 0, gradient norm 1, early stopping on the
validation loss (patience 5), best epoch kept, five pairs (run seed, split seed) = (42, 0) ... (46, 4). hybrid_split for the canonical sets,
ecfp_split for the non-canonical ones, as in the paper's main tables. Head: dense, tanh, linear, as in the ESM2 classifier used there.
Peptide-protein: frozen ESM2-150M <cls> vector per protein, trainable peptide encoder, the benchmark's own fusion network, Adam 1e-4,
batch 16, split by protein cluster. Arms: mac (the pretrained model), esm2_8m (control for this script), rf (ECFP6 random forest)."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn import metrics as M

from mac_peplm.data.dataset import pack, to_device
from mac_peplm.data.sources import BUILT, sequence_slots
from mac_peplm.tokenizer.tokenizer import MacTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))
from prepare_pepbench import CACHE, DATA, peptides

REGRESSION = {"antimicrobial_E_coli_mic", "antimicrobial_P_aeruginosa_mic", "antimicrobial_S_aureus_mic", "hemolytic_hc50", "nc-cpp_pampa",
              "PpI_ba", "nc-PpI_ba"}
PAIRS = {"PpI": "protein_mmseqs_cold_split", "PpI_ba": "protein_mmseqs_cold_split", "nc-PpI_ba": "protein_cold_mmseqs2"}
EPOCHS, PATIENCE = 50, 5
ESM_CONTROL, ESM_PROTEIN = "facebook/esm2_t6_8M_UR50D", "facebook/esm2_t30_150M_UR50D"


def datasets():
    return sorted(d.name for d in DATA.iterdir() if d.is_dir())


def labels(dataset):
    return pd.read_csv(DATA / dataset / "label.csv").iloc[:, -1].to_numpy(np.float32)


def split(dataset, fold):
    name = PAIRS.get(dataset) or ("ecfp_split" if dataset.startswith("nc-") else "hybrid_split")
    s = json.loads((DATA / dataset / f"{name}.json").read_text())[f"seed_{fold}"]
    return [np.array(s[k]) for k in ("train", "valid", "test")]


def scores(y, p, regression):
    if regression:
        return {"mae": M.mean_absolute_error(y, p), "rmse": M.mean_squared_error(y, p) ** 0.5, "r2": M.r2_score(y, p),
                "pearson": pearsonr(y, p)[0], "spearman": spearmanr(y, p)[0]}
    return {"roc_auc": M.roc_auc_score(y, p), "pr_auc": M.average_precision_score(y, p), "accuracy": M.accuracy_score(y, p > 0.5),
            "mcc": M.matthews_corrcoef(y, p > 0.5)}


class MacArm:
    """Pretrained MAC-PepLM; peptide vector = two-level pooled z_pep."""

    def __init__(self, checkpoint, device):
        from mac_peplm.inference.embedder import load_model
        self.device, self.tok = device, MacTokenizer(BUILT / "vocab.json")
        self.base = load_model(checkpoint, "cpu")
        del self.base.lm_head, self.base.mtr             # pretraining heads, not part of the encoder
        self.dim = self.base.config.hidden_size

    def encode(self, dataset):
        table = json.loads((CACHE / f"{dataset}.json").read_text())["slots"] if dataset.startswith("nc-") else None
        cache = {}
        for s in dict.fromkeys(peptides(dataset)):
            ids = self.tok.slot_tokens(table[s] if table else sequence_slots(s))
            x, r, l, sc = self.tok.assemble(ids)
            cache[s] = x, r, l, sc, np.full(len(x), -100, np.int64), len(ids)
        return [cache[s] for s in peptides(dataset)]

    def body(self):
        return copy.deepcopy(self.base).to(self.device)

    def vectors(self, body, rows):
        with torch.autocast(self.device.type, torch.bfloat16):
            return body.embed(to_device(pack(rows, self.tok), self.device)).float()


class EsmArm:
    """ESM2-8M as in the paper (<cls> vector, 32-bit): checks that this script reproduces the published numbers."""

    def __init__(self, _, device):
        from transformers import AutoTokenizer, EsmModel
        self.device, self.tok = device, AutoTokenizer.from_pretrained(ESM_CONTROL)
        self.base = EsmModel.from_pretrained(ESM_CONTROL, add_pooling_layer=False)
        self.dim = self.base.config.hidden_size

    def encode(self, dataset):
        return self.tok(peptides(dataset))["input_ids"]

    def body(self):
        return copy.deepcopy(self.base).to(self.device)

    def vectors(self, body, rows):
        n = max(map(len, rows))
        ids = torch.tensor([r + [self.tok.pad_token_id] * (n - len(r)) for r in rows], device=self.device)
        return body(input_ids=ids, attention_mask=(ids != self.tok.pad_token_id).long()).last_hidden_state[:, 0]


class Single(nn.Module):
    def __init__(self, arm, regression):
        super().__init__()
        self.arm, self.body = arm, arm.body()
        self.dense, self.out = nn.Linear(arm.dim, arm.dim), nn.Linear(arm.dim, 1 if regression else 2)
        for m in (self.dense, self.out):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, rows, _):
        return self.out(torch.tanh(self.dense(self.arm.vectors(self.body, rows))))


class Pair(nn.Module):
    """FlexibleEncoder x 2 + concat FusionLayer + classifier of pepbenchmark.model.ppi_model with its defaults (hidden 300, dropout 0.1)."""

    def __init__(self, arm, d_protein):
        super().__init__()
        def block(a, b): return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Dropout(0.1))
        self.arm, self.body = arm, arm.body()
        self.protein, self.peptide, self.fusion = block(d_protein, 300), block(arm.dim, 300), block(600, 300)
        self.out = nn.Sequential(block(300, 150), nn.Linear(150, 1))

    def forward(self, rows, protein):
        return self.out(self.fusion(torch.cat([self.protein(protein), self.peptide(self.arm.vectors(self.body, rows))], -1)))


def protein_vectors(dataset, device):
    """ESM2-150M <cls> per row, truncated as in the benchmark (95th percentile of the lengths + 5). Computed once per data set."""
    f = CACHE / f"{dataset}_protein.pt"
    if not f.exists():
        from transformers import AutoTokenizer, EsmModel
        seqs = [str(s) for s in pd.read_csv(DATA / dataset / "prot_fasta.csv")["feature"]]
        limit = min(int(np.percentile([len(s) for s in seqs], 95)) + 5, 2048)
        tok, model = AutoTokenizer.from_pretrained(ESM_PROTEIN), EsmModel.from_pretrained(ESM_PROTEIN, add_pooling_layer=False).to(device).eval()
        unique = sorted(set(seqs), key=len)
        with torch.no_grad():
            v = [model(**tok(s, truncation=True, max_length=limit, return_tensors="pt").to(device)).last_hidden_state[0, 0].cpu() for s in unique]
        at = {s: i for i, s in enumerate(unique)}
        tmp = f.with_suffix(f".{os.getpid()}")
        torch.save({"vectors": torch.stack(v), "row": torch.tensor([at[s] for s in seqs])}, tmp)
        tmp.replace(f)
    d = torch.load(f, weights_only=True)
    return d["vectors"].to(device), d["row"].to(device)


def neural(arm, dataset, fold, device, lr=None):
    regression, pair = dataset in REGRESSION, dataset in PAIRS
    y, parts, rows = labels(dataset), split(dataset, fold), arm.encode(dataset)
    batch, lr = (16, lr or 1e-4) if pair else (64, lr or 5e-5)
    table, row = protein_vectors(dataset, device) if pair else (None, None)
    torch.manual_seed(42 + fold)
    net = (Pair(arm, table.shape[1]) if pair else Single(arm, regression)).to(device)
    rng = np.random.default_rng(42 + fold)
    target = torch.from_numpy(y).to(device)
    steps = EPOCHS * -(-len(parts[0]) // batch)
    if pair:
        opt, sched = torch.optim.Adam(net.parameters(), lr=lr, fused=True), None
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=True)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))

    def forward(i):
        return net([rows[j] for j in i], table[row[torch.from_numpy(i).to(device)]] if pair else None).float()

    def losses(z, t):
        if regression:
            return (z[:, 0] - t) ** 2
        return F.binary_cross_entropy_with_logits(z[:, 0], t, reduction="none") if pair else F.cross_entropy(z, t.long(), reduction="none")

    @torch.no_grad()
    def predict(part):
        net.eval()
        z = torch.cat([forward(part[k:k + 256]) for k in range(0, len(part), 256)])
        net.train()
        return z

    def validation():
        e = losses(predict(parts[1]), target[torch.from_numpy(parts[1]).to(device)])
        return float(torch.stack([c.mean() for c in e.split(batch)]).mean() if pair else e.mean())   # the interaction code averages over batches
    history, best, keep, wait = [], np.inf, None, 0
    net.train()
    for _ in range(EPOCHS):
        order = rng.permutation(parts[0])
        for k in range(0, len(order), batch):
            i = order[k:k + batch]
            losses(forward(i), target[torch.from_numpy(i).to(device)]).mean().backward()
            if sched:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if sched:
                sched.step()
        history.append(validation())
        if history[-1] < best:
            best, keep, wait = history[-1], {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if keep is None:
        raise RuntimeError(f"validation loss never finite: {history}")
    net.load_state_dict(keep)

    def out(part):
        z = predict(part)
        return (z[:, 0] if regression else z[:, 0].sigmoid() if pair else z.softmax(-1)[:, 1]).cpu().numpy()
    return y, parts, out(parts[1]), out(parts[2]), history


def forest(dataset, fold):
    """The paper's strongest non-canonical baseline on the released files, whose row counts differ slightly from the paper's table."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    y, parts, X = labels(dataset), split(dataset, fold), np.load(DATA / dataset / "ecfp6.npz")["data"]
    regression = dataset in REGRESSION
    m = (RandomForestRegressor if regression else RandomForestClassifier)(n_estimators=100, random_state=42 + fold, n_jobs=2).fit(X[parts[0]], y[parts[0]])
    out = [m.predict(X[p]) if regression else m.predict_proba(X[p])[:, 1] for p in parts[1:]]
    return y, parts, *out, []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("mac", "esm2_8m", "rf"), required=True)
    p.add_argument("--model", type=Path, help="checkpoint for --arm mac")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--lr", type=float, help="only for tests; the default is the paper's value")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = a.datasets or [d for d in datasets() if a.arm == "mac" or d.startswith("nc-") == (a.arm == "rf") and d not in PAIRS]
    arm = None if a.arm == "rf" else {"mac": MacArm, "esm2_8m": EsmArm}[a.arm](a.model, device)
    failed = 0
    for d in sorted(names, key=lambda n: -len(labels(n)) * (3 if n in PAIRS else 1)):      # long ones first, so that workers end together
        for fold in a.folds:
            out = a.out / a.arm / d
            out.mkdir(parents=True, exist_ok=True)
            result, lock = out / f"fold{fold}.json", out / f"fold{fold}.lock"
            if result.exists():
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            start = time.time()
            try:
                y, parts, valid, test, history = forest(d, fold) if a.arm == "rf" else neural(arm, d, fold, device, a.lr)
                regression = d in REGRESSION
                np.savez_compressed(out / f"fold{fold}.npz", index=parts[2], actual=y[parts[2]], pred=test)
                r = {"arm": a.arm, "dataset": d, "fold": fold, "n": [len(q) for q in parts], "valid": scores(y[parts[1]], valid, regression),
                     "test": scores(y[parts[2]], test, regression), "val_loss": history, "seconds": time.time() - start}
                tmp = result.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, default=float))
                tmp.replace(result)
                key = "mae" if regression else "roc_auc"
                print(f"{a.arm} {d} fold {fold}: {key} {r['test'][key]:.4f}, best epoch {int(np.argmin(history)) + 1 if history else '-'} of {len(history)}, "
                      f"{r['seconds']:.0f} s", flush=True)
            except Exception:
                failed += 1
                (out / f"fold{fold}.error").write_text(traceback.format_exc())
                print(f"FAILED {a.arm} {d} fold {fold}\n{traceback.format_exc()}", flush=True)
            finally:
                lock.unlink(missing_ok=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
