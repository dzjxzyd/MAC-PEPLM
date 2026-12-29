"""Milestone 4: smoke-model checks. (1) residue vectors of compressed vs fully atomised input, (2) PAMPA against Morgan + RDKit
baselines, (3) validity of constrained generation."""
import json
import os
import time

import numpy as np
import torch

BASELINE_MARGIN = 0.10                                   # R2; larger deficits count as "much worse"


def alignment(model, tok, device, n=400):
    """Mean cosine between the residue vectors of the one-letter view and of the view with every residue spelled out."""
    from mac_peplm.chem.canonical_monomers import AA_ORDER, AA_SMILES
    from mac_peplm.data.dataset import pack, to_device
    from mac_peplm.data.stores import NaturalStore
    store, rng = NaturalStore(), np.random.default_rng(0)
    seqs = [["", *(AA_SMILES[AA_ORDER[c]] for c in store[i][:60]), "O"] for i in range(n)]      # held-out rows
    out = {}

    def vectors(unzip, dropout):
        parts = []
        for k in range(0, n, 25):
            rows = []
            for s in seqs[k:k + 25]:
                ids = tok.slot_tokens(s, unzip=np.full(len(s), unzip), dropout=dropout, rng=rng)
                x, r, l, sc = tok.assemble(ids)
                rows.append((x, r, l, sc, np.full(len(x), -100, np.int64), len(ids)))
            b = to_device(pack(rows, tok), device)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                parts.append(model.slots(model.encode(b), b).float())
        return torch.cat(parts)
    plain = vectors(False, 0.0)
    inner = torch.ones(len(plain), dtype=torch.bool, device=device)
    at = 0
    for s in seqs:
        inner[at] = inner[at + len(s) - 1] = False       # the caps are identical in both views
        at += len(s)
    for name, dropout in (("motif", 0.0), ("atom", 1.0)):
        out[name] = torch.nn.functional.cosine_similarity(plain, vectors(True, dropout), dim=-1)[inner].mean().item()
    # reference level: residues of the same view paired at random
    p = plain[inner]
    out["random_pairs"] = torch.nn.functional.cosine_similarity(p, p[torch.randperm(len(p), device=device)], dim=-1).mean().item()
    return out


def ridge_predict(X, y, fit, Xt):
    """Linear probe: z-scored features, ridge strength chosen by 5-fold CV on the training rows."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 5, 13), cv=5))
    return m.fit(X[fit], y[fit]).predict(Xt)


def fingerprints(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        d = np.array([f(m) for _, f in Descriptors.descList], np.float64)
        rows.append(np.concatenate([gen.GetCountFingerprintAsNumPy(m), np.clip(np.nan_to_num(d, nan=0, posinf=0, neginf=0), -1e6, 1e6)]))
    return np.stack(rows)


def bootstrap(y, a, b, n=5000):
    """95 % interval of R2(a) - R2(b) under paired resampling of the test molecules."""
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(y), (n, len(y)))
    var = ((y[i] - y[i].mean(1, keepdims=True)) ** 2).sum(1)
    delta = (((y[i] - b[i]) ** 2).sum(1) - ((y[i] - a[i]) ** 2).sum(1)) / var
    return np.percentile(delta, [2.5, 97.5]).tolist()


def pampa(model, tok, device, campaign):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    from mac_peplm.inference.downstream import fit_regression, permeability_data, slot_table
    from mac_peplm.inference.embedder import embed
    out = {}
    for task in ("permeability_pampa_random", "permeability_pampa_scaffold"):
        tr_s, tr_y, _, _, te_s, te_y = permeability_data(task)
        table = slot_table(tr_s + te_s)
        E = {s: v.numpy() for s, v in zip(table, embed(model, tok, list(table.values()), device))}
        every = np.arange(len(tr_y))
        fp = fingerprints(tr_s + te_s)
        X, Xt = fp[:len(tr_s)], fp[len(tr_s):]
        probe = ridge_predict(np.stack([E[s] for s in tr_s]), tr_y, every, np.stack([E[s] for s in te_s]))
        base_linear = ridge_predict(X, tr_y, every, Xt)
        keep = (X > 0).sum(0) >= 5
        base_tree = np.mean([HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0,
                             max_features=0.3, random_state=s).fit(X[:, keep], tr_y).predict(Xt[:, keep]) for s in (0, 1, 2)], 0)
        tuned = [fit_regression(model, tok, task, "full", s, device)[1] for s in (42, 43, 44)]
        full = np.mean(tuned, 0)
        out[task] = {"probe_r2": r2_score(te_y, probe), "baseline_ridge_r2": r2_score(te_y, base_linear), "probe_minus_ridge_ci95": bootstrap(te_y, probe, base_linear),
                     "finetuned_r2_ensemble": r2_score(te_y, full), "finetuned_r2_per_seed": [r2_score(te_y, p) for p in tuned],
                     "baseline_boosting_r2": r2_score(te_y, base_tree), "finetuned_minus_boosting_ci95": bootstrap(te_y, full, base_tree)}
        print(task, json.dumps(out[task], default=float), flush=True)
    return out


def generation(model, tok, device, campaign, n=1000):
    """Half de novo head-to-tail rings, half site redesigns of held-out real peptides."""
    from mac_peplm.data.stores import ModStore
    from mac_peplm.inference.sampler import Sampler
    s = Sampler(model, tok, device, seed=1)
    rng, out = np.random.default_rng(1), []
    start = time.time()
    for k in range(0, n // 2, 50):
        out += [("cyclic", o) for o in s.generate([s.cyclic_canvas(int(rng.integers(5, 13)), open_share=0.5) for _ in range(50)])]
    real, canvases, i = ModStore("real"), [], 0
    while len(canvases) < n // 2:                        # rows 0..1999 are held out from training
        slots = real[i]
        i += 1
        sites = [j for j in range(1, len(slots) - 1) if "%" not in slots[j]]
        if len(slots) >= 7 and len(sites) >= 3:
            canvases.append(s.redesign_canvas(slots, sorted(rng.choice(sites, int(rng.integers(1, 4)), replace=False))))
    for k in range(0, len(canvases), 50):
        out += [("redesign", o) for o in s.generate(canvases[k:k + 50])]
    ok = [o for _, o in out if o]
    ring = [o for kind, o in out if kind == "cyclic"]
    strings = ["".join(o) for o in ok]
    (campaign / "gates/generated.json").write_text(json.dumps([{"kind": k, "slots": o} for k, o in out]))
    return {"valid": len(ok) / len(out), "ring_closed": sum(o is not None for o in ring) / len(ring), "distinct": len(set(strings)) / max(1, len(strings)),
            "blocks_redrawn": s.stats["redrawn"] / s.stats["blocks"], "seconds": time.time() - start}


def m4(a, finish):
    from mac_peplm.data.sources import BUILT
    from mac_peplm.inference.embedder import load_model
    from mac_peplm.tokenizer.tokenizer import MacTokenizer
    device = torch.device("cuda")
    tok = MacTokenizer(BUILT / "vocab.json")
    model = load_model(a.campaign / "smoke/model.pt", device).eval()
    (a.campaign / "gates").mkdir(exist_ok=True)
    cos = alignment(model, tok, device)
    print(json.dumps(cos), flush=True)
    gen = generation(model, tok, device, a.campaign)
    print(json.dumps(gen), flush=True)
    perm = pampa(model, tok, device, a.campaign)
    checks = {"residue cosine, one-letter vs fully atomised": (cos["atom"], "> 0.85", cos["atom"] > 0.85),
              "generated molecules valid": (gen["valid"], ">= 0.99", gen["valid"] >= 0.99),
              "generated rings closed": (gen["ring_closed"], ">= 0.98", gen["ring_closed"] >= 0.98)}
    # Project owner, 2026-12-28: being comparable to the Morgan+RDKit baselines is enough, only "much worse" stops the chain.
    # The spec's stricter wording (significantly better) is still reported, but it no longer blocks.
    for task, r in perm.items():
        for label, ours, base, ci in (("frozen linear probe vs ridge", "probe_r2", "baseline_ridge_r2", "probe_minus_ridge_ci95"),
                                      ("fine-tuning vs boosted trees", "finetuned_r2_ensemble", "baseline_boosting_r2", "finetuned_minus_boosting_ci95")):
            r[ci.replace("ci95", "significantly_better")] = r[ci][0] > 0
            checks[f"{task}: {label} on Morgan+RDKit"] = (
                f"{r[ours]:.3f} vs {r[base]:.3f}", f"R2 at most {BASELINE_MARGIN} below the baseline", r[ours] - r[base] >= -BASELINE_MARGIN)
    finish(a.campaign, "m4", checks, {"alignment": cos, "generation": gen, "permeability": perm, "job": os.environ.get("SLURM_JOB_ID")})
