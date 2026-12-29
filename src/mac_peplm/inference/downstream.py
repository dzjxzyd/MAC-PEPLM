"""Fine-tuning and probing with the protocol of the earlier peptide-llm campaigns, so that the numbers are comparable.

Same CSV splits, 10 % validation split with seed 42, NIG / Dirichlet evidential heads, 100 epochs (PPI 50-70), batch 32, WSD schedule,
best-validation weights, three seeds. Strategies: full (encoder + MLP head), head (frozen encoder + MLP), linear (frozen + one layer).
Differences: z_pep from the two-level residue pooling, and encoder lr 2e-5 / bf16 as laid down in the MAC-PepLM spec."""
import copy
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from ..data.dataset import encode_batch, to_device
from ..data.sources import DOWNSTREAM, SCRATCH, helm_sequence, sequence_slots
from ..training.evidential import dirichlet_loss, nig_loss
from ..training.metrics import compute_classification_metrics, compute_regression_metrics
from .embedder import smiles_slots

PERMEABILITY = {"permeability_random": ("random", "Permeability"), "permeability_scaffold": ("scaffold", "Permeability"),
                "permeability_pampa_random": ("pampa_random", "PAMPA"), "permeability_pampa_scaffold": ("pampa_scaffold", "PAMPA"),
                "permeability_caco2_random": ("caco2_random", "Caco2"), "permeability_caco2_scaffold": ("caco2_scaffold", "Caco2")}
PPI = {"ppi_random": ("propedia_ppi_random", 50), "ppi_acsm": ("propedia_ppi_acsm", 70),
       "ppi_chembl_random": ("chembl_ppi_random", 50), "ppi_chembl_family": ("chembl_ppi_family", 70)}
LR_ENCODER, LR_HEAD, LR_LINEAR, WEIGHT_DECAY = 2e-5, 1e-4, 1e-3, 0.01


class Head(nn.Module):
    """Residual MLP head of the earlier campaigns (two hidden layers) or a single linear layer."""

    def __init__(self, d_in, d_out, hidden, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(nn.ModuleList([nn.Linear(d_in if i == 0 else h, h), nn.LayerNorm(h)]) for i, h in enumerate(hidden))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden[-1] if hidden else d_in, d_out)

    def forward(self, x):
        for linear, norm in self.layers:
            y = linear(x)
            x = self.dropout(norm(F.gelu(y + x if y.shape == x.shape else y)))
        return self.out(x)


def wsd(step, total, warmup=0.01, decay=0.20):
    w, d = int(total * warmup), int(total * decay)
    if step < w:
        return step / max(1, w)
    if step < total - d:
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * (step - (total - d)) / max(1, d)))


def nig(z):
    eps = torch.finfo(z.dtype).eps
    return z[:, 0], F.softplus(z[:, 1]) + eps, F.softplus(z[:, 2]) + 1 + eps, F.softplus(z[:, 3]) + eps


def permeability_data(task):
    split, target = PERMEABILITY[task]
    out = []
    for part in ("train", "test"):
        d = pd.read_csv(DOWNSTREAM / f"cycpeptmpdb_permeability_{split}_{part}.csv", usecols=["SMILES", target], low_memory=False)
        out += [d["SMILES"].tolist(), d[target].to_numpy(np.float32)]
    train_s, train_y, test_s, test_y = out
    fit, val = train_test_split(np.arange(len(train_y)), test_size=0.1, random_state=42, shuffle=True)
    return train_s, train_y, fit, val, test_s, test_y


PARSED = {}


def slot_table(smiles):
    """SMILES -> slots, each molecule parsed once per process; those outside the 13 elements map to None and are reported by the caller."""
    from ..chem.decomposition import FAILURES
    keys = list(dict.fromkeys(smiles))
    for s in keys:
        if s not in PARSED:
            try:
                PARSED[s] = smiles_slots(s)
            except FAILURES:
                PARSED[s] = None
    return {s: PARSED[s] for s in keys}


def fit_regression(model, tok, task, strategy, seed, device, epochs=100, batch=32, vectors=None):
    """Returns (metrics, test predictions, test targets). vectors: SMILES -> frozen embedding, required unless strategy == full."""
    train_s, train_y, fit, val, test_s, test_y = permeability_data(task)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = model.config.hidden_size
    head = Head(d, 4, [] if strategy == "linear" else [d, d], 0.0 if strategy == "linear" else 0.1).to(device)
    full = strategy == "full"
    if full:
        net = copy.deepcopy(model).train()
        table = slot_table(train_s + test_s)
        parts = [net.encoder, net.pool]
        groups = [{"params": [p for m in parts for p in m.parameters()], "lr": LR_ENCODER}]

        def features(smiles):
            with torch.autocast(device.type, torch.bfloat16):
                return net.embed(to_device(encode_batch(tok, [table[s] for s in smiles]), device)).float()
    else:
        bank = {s: v.to(device) for s, v in vectors.items()}
        groups = []

        def features(smiles):
            return torch.stack([bank[s] for s in smiles])
    groups.append({"params": list(head.parameters()), "lr": LR_LINEAR if strategy == "linear" else LR_HEAD})
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    total = epochs * math.ceil(len(fit) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s, total))
    y = torch.from_numpy(train_y).to(device)

    @torch.no_grad()
    def predict(smiles):
        head.eval()
        if full:
            net.eval()
        order = sorted(range(len(smiles)), key=lambda i: len(smiles[i]))
        out = torch.empty(len(smiles), device=device)
        for k in range(0, len(order), 128):
            i = order[k:k + 128]
            out[i] = head(features([smiles[j] for j in i]))[:, 0]
        head.train()
        if full:
            net.train()
        return out.cpu()
    best, keep = math.inf, None
    val_s = [train_s[i] for i in val]
    for _ in range(epochs):
        order = rng.permutation(fit)
        for k in range(0, len(order), batch):
            i = order[k:k + batch]
            g, nu, al, be = nig(head(features([train_s[j] for j in i])))
            loss = nig_loss(y[torch.from_numpy(i).to(device)], g, nu, al, be, 0.01)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        mse = float(((predict(val_s) - torch.from_numpy(train_y[val])) ** 2).mean())
        if mse < best:
            best, keep = mse, [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, q in zip(params, keep):
            p.copy_(q)
    pred = predict(test_s)
    return {**compute_regression_metrics(pred, torch.from_numpy(test_y)), "val_mse": best}, pred.numpy(), test_y


def ppi_data(task):
    """Peptide keys (one-letter sequence or SMILES), protein sequences and labels of both parts."""
    stem, epochs = PPI[task]
    parts = []
    for part in ("train", "test"):
        d = pd.read_csv(DOWNSTREAM / f"{stem}_{part}.csv", low_memory=False)
        if "canonical_smiles" in d:
            parts.append((d["canonical_smiles"].tolist(), d["target_sequence"].tolist(), d["Label"].to_numpy(np.int64)))
        else:
            parts.append((d["Peptide_HELM"].tolist(), d["Receptor_Sequence"].tolist(), d["Label"].to_numpy(np.int64)))
    return parts, epochs


def ppi_slots(keys):
    helm = {k: helm_sequence(k) for k in dict.fromkeys(keys) if str(k).startswith("PEPTIDE")}
    out = {k: sequence_slots(s) if s else None for k, s in helm.items()}
    out.update(slot_table([k for k in dict.fromkeys(keys) if k not in helm]))
    return out


def fit_ppi(task, strategy, seed, device, drug, target, batch=32):
    """drug / target: key -> frozen vector. Monitors the validation loss like the earlier campaigns."""
    (tr, te), epochs = ppi_data(task)
    torch.manual_seed(seed)

    def bank(which, vectors):
        names = list(dict.fromkeys([*tr[which], *te[which]]))
        index = {n: i for i, n in enumerate(names)}
        return torch.stack([vectors[n] for n in names]).float().to(device), [torch.tensor([index[n] for n in p[which]], device=device) for p in (tr, te)]
    (dv, (d_tr, d_te)), (tv, (t_tr, t_te)) = bank(0, drug), bank(1, target)
    y_tr, y_te = (torch.from_numpy(p[2]).to(device) for p in (tr, te))
    fit, val = train_test_split(np.arange(len(y_tr)), test_size=0.1, random_state=42, shuffle=True, stratify=tr[2])
    fit, val = torch.from_numpy(fit).to(device), torch.from_numpy(val).to(device)
    d = dv.shape[1] + tv.shape[1]
    head = Head(d, 2, [] if strategy == "linear" else [d, d]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_LINEAR if strategy == "linear" else LR_HEAD, weight_decay=WEIGHT_DECAY)
    total = epochs * math.ceil(len(fit) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s, total))

    def alpha(d_i, t_i):
        return F.softplus(head(torch.cat([dv[d_i], tv[t_i]], 1))) + 1

    @torch.no_grad()
    def evaluate(d_i, t_i):
        head.eval()
        out = torch.cat([alpha(a, b) for a, b in zip(d_i.split(4096), t_i.split(4096))])
        head.train()
        return out
    best, keep = math.inf, None
    for _ in range(epochs):
        order = fit[torch.randperm(len(fit), device=device)]
        for i in order.split(batch):
            loss = dirichlet_loss(F.one_hot(y_tr[i], 2).float(), alpha(d_tr[i], t_tr[i]), 0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        v = float(dirichlet_loss(F.one_hot(y_tr[val], 2).float(), evaluate(d_tr[val], t_tr[val]), 0.15))
        if v < best:
            best, keep = v, {k: p.detach().clone() for k, p in head.state_dict().items()}
    head.load_state_dict(keep)
    a = evaluate(d_te, t_te)
    p = a / a.sum(1, keepdim=True)
    return {**compute_classification_metrics(p.log().cpu(), y_te.cpu(), 2), "val_loss": best}, p[:, 1].cpu().numpy(), y_te.cpu().numpy()


ESM_STORE = SCRATCH / "data/esm2_650m_targets.pt"
