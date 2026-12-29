"""PepBenchmark, same splits and same test peptides: MAC-PepLM against the models evaluated earlier (their saved predictions, Sonic only).

compare_pepbench.py --mac DIR/results --old PEPBERT-PEPBENCH/results --seen seen.json --out DIR
paired.csv: mean difference per group with a 95 % interval over data set x split pairs grouped by data set (bootstrap over data sets, then splits).
unseen.csv: non-canonical sets, all test peptides and only those that no MAC-PepLM pretraining corpus contained."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--mac", type=Path, required=True)
p.add_argument("--old", type=Path, required=True)
p.add_argument("--seen", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
seen = json.loads(a.seen.read_text())


def value(y, q, regression):
    return mean_absolute_error(y, q) if regression else 100 * roc_auc_score(y, q)


rows, sub = [], []
for f in sorted(a.mac.glob("mac/*/fold*.json")):
    r, z = json.loads(f.read_text()), np.load(f.with_suffix(".npz"))
    d, k, regression = r["dataset"], r["fold"], "mae" in r["test"]
    y, q, new = z["actual"], z["pred"], ~np.array(seen[d], bool)[z["index"]]
    models = {"MAC-PepLM": q}
    for m in sorted(a.old.glob("single/*")):
        g = m / d / f"fold_{k}.test.npz"
        if not g.exists():
            continue
        o = np.load(g)
        assert o["y"].shape == y.shape and np.allclose(o["y"], y, atol=1e-4), g        # same peptides in the same order
        v = o["score"].reshape(len(y), -1)                # class probability, or the predicted value for regression
        models[m.name] = v[:, -1]
    for arm, label in (("esm2_8m", "ESM2-8M (this script)"), ("rf", "RF (this script)")):
        g = a.mac / arm / d / f"fold{k}.npz"
        if g.exists():
            o = np.load(g)
            assert np.array_equal(o["index"], z["index"]) and np.allclose(o["actual"], y)
            models[label] = o["pred"]
    for m, v in models.items():
        rows.append({"dataset": d, "fold": k, "model": m, "score": value(y, v, regression), "regression": regression})
        if d.startswith("nc-"):
            ok = new.sum() >= 20 and (regression or min((y[new] == 0).sum(), (y[new] == 1).sum()) >= 5)
            sub.append({"dataset": d, "fold": k, "model": m, "all": value(y, v, regression), "unseen": value(y[new], v[new], regression) if ok else np.nan,
                        "n_unseen": int(new.sum()), "positives_unseen": np.nan if regression else int((y[new] == 1).sum())})
t = pd.DataFrame(rows)


def group(d, regression):
    if "PpI" in d:
        return "interaction"
    return ("non-canonical " if d.startswith("nc-") else "canonical ") + ("regression (MAE)" if regression else "classification (ROC-AUC, %)")


t["group"] = [group(d, r) for d, r in zip(t.dataset, t.regression)]
rng, out = np.random.default_rng(0), []
for g, x in t[t.group != "interaction"].groupby("group"):
    w = x.pivot_table(index=["dataset", "fold"], columns="model", values="score")
    for m in w.columns.drop("MAC-PepLM"):
        e = (w["MAC-PepLM"] - w[m]).dropna().unstack("fold")
        if e.shape != (x.dataset.nunique(), 5) or e.isna().any().any():
            continue
        v = e.to_numpy(); i = rng.integers(len(v), size=(4000, len(v), 1)) if len(v) > 1 else np.zeros((4000, 1, 1), int)
        b = v[i, rng.integers(5, size=(4000, len(v), 5))].mean((1, 2))
        out.append({"group": g, "sets": len(v), "other": m, "MAC-PepLM": w["MAC-PepLM"].mean(), "other_mean": w[m].mean(), "difference": v.mean(),
                    "low": np.quantile(b, .025), "high": np.quantile(b, .975),
                    "sets_better": int((v.mean(1) > 0).sum() if "ROC" in g else (v.mean(1) < 0).sum())})
paired, unseen = pd.DataFrame(out), pd.DataFrame(sub)
a.out.mkdir(parents=True, exist_ok=True)
paired.to_csv(a.out / "paired.csv", index=False)
unseen.to_csv(a.out / "unseen.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
print(paired.round(3).to_string(index=False))
print(unseen.dropna(subset=["unseen"]).groupby(["dataset", "model"])[["all", "unseen"]].mean().round(3).unstack("dataset").to_string())
print(unseen[unseen.model == "MAC-PepLM"][["dataset", "fold", "n_unseen", "positives_unseen", "all", "unseen"]].round(2).to_string(index=False))
