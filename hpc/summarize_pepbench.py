"""PepBenchmark runs vs. the published table: per_dataset.csv, group_means.csv, summary.md.

summarize_pepbench.py --results DIR --paper paper_scores.csv --out DIR [--extra per_dataset.csv of another own model, columns 'ours:NAME']
ROC-AUC in %, higher is better; MAE, lower is better; mean and std (ddof 0, as in the benchmark) over the five splits."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--results", type=Path, required=True)
p.add_argument("--paper", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--extra", type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
paper = pd.read_csv(a.paper)
metric = paper.groupby("dataset")["metric"].first()
seen = json.loads((Path(os.environ["PEPBENCH_CACHE"]) / "seen.json").read_text())
CONTROL = {"esm2_8m": "ESM2-8M", "rf": "RF"}


def score(d, y, q):
    return mean_absolute_error(y, q) if metric[d] == "mae" else 100 * roc_auc_score(y, q)


runs = []
for f in sorted(a.results.glob("*/*/fold*.json")):
    r, z = json.loads(f.read_text()), np.load(f.with_suffix(".npz"))
    d, y, q = r["dataset"], z["actual"], z["pred"]
    new = ~np.array(seen[d], bool)[z["index"]]           # test peptides that no pretraining corpus contained
    enough = new.sum() >= 20 and (metric[d] == "mae" or min(np.sum(y[new] == 0), np.sum(y[new] == 1)) >= 5)
    runs.append({"arm": r["arm"], "dataset": d, "fold": r["fold"], "score": score(d, y, q), "unseen": score(d, y[new], q[new]) if enough else np.nan,
                 "unseen_share": new.mean(), "epochs": len(r["val_loss"]), "seconds": r["seconds"]})
runs = pd.DataFrame(runs)
runs.to_csv(a.out / "runs.csv", index=False)


def group(d):
    if "PpI" in d:
        return "peptide-protein, " + ("ROC-AUC" if metric[d] == "roc_auc" else "MAE")
    return ("non-canonical" if d.startswith("nc-") else "canonical") + (" classification, ROC-AUC" if metric[d] == "roc_auc" else " regression, MAE")


rows = []
for d in metric.index:
    published = paper[paper.dataset == d].set_index("model")["mean"]
    up = metric[d] == "roc_auc"
    row = {"group": group(d), "dataset": d, "best_published": (published.idxmax if up else published.idxmin)(), "best_score": published.max() if up else published.min()}
    for arm, t in runs[runs.dataset == d].groupby("arm"):
        row |= {arm: t.score.mean(), f"{arm}_std": t.score.std(ddof=0), f"{arm}_folds": len(t), f"{arm}_unseen": t.unseen.mean()}
        if arm in CONTROL and CONTROL[arm] in published:
            row[f"{arm}_published"] = published[CONTROL[arm]]
    if "mac" in row:
        row |= {"rank": 1 + int((published > row["mac"]).sum() if up else (published < row["mac"]).sum()), "of": len(published) + 1,
                "unseen_share": runs[(runs.dataset == d) & (runs.arm == "mac")].unseen_share.mean()}
    rows.append(row)
table = pd.DataFrame(rows).sort_values(["group", "dataset"]).reset_index(drop=True)
own = []
if a.extra:                                              # e.g. PepBERT, kept on Sonic only
    e = pd.read_csv(a.extra).set_index("dataset")
    e.columns = [c.replace("ours: ", "ours:") for c in e.columns]
    own = [c[5:] for c in e.columns if c.startswith("ours:") and not c.endswith(":std") and c[5:] not in CONTROL.values()]
    for n in own:                                        # the cells are numbers or "mean ± std"
        table[n] = table.dataset.map(e[f"ours:{n}"].map(lambda v: float(v.split("±")[0]) if isinstance(v, str) else v))
table.to_csv(a.out / "per_dataset.csv", index=False)
arms = [x for x in ("mac", "esm2_8m", "rf") if x in table]
lines, means = ["# PepBenchmark (PepBenchData-50)", "", f"Finished runs: {runs.groupby('arm').size().to_dict()}", ""], []
for g, t in table.groupby("group"):
    names, up = list(t.dataset), "ROC-AUC" in g
    w = paper[paper.dataset.isin(names)].pivot(index="dataset", columns="model", values="mean")
    m = [(c, "published", w[c].mean()) for c in w if w[c].notna().all()]
    m += [(c, "this script" if c in arms else "own, earlier", t[c].mean()) for c in arms + own if c in t and t[c].notna().all()]
    m = sorted(m, key=lambda x: -x[2] if up else x[2])
    means += [{"group": g, "model": c, "source": s, "mean": v, "datasets": len(t)} for c, s, v in m]
    k = 1 if up else 3
    lines += [f"## {g} ({len(t)} data sets)", "", "Mean over the data sets, best first: " + ", ".join(
        f"**{c} {v:.{k + 1}f}**" if s != "published" else f"{c} {v:.{k + 1}f}" for c, s, v in m), ""]
    if "mac" in t and t.mac.notna().any():
        head = ["data set", "mac", "rank", "best published", "mac, unseen test peptides", "unseen share"] + [f"{x} here / published" for x in arms if x != "mac"] + own
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for _, r in t.iterrows():
            if pd.isna(r.get("mac")):
                continue
            c = [r.dataset, f"{r.mac:.{k}f} ± {r.mac_std:.{k}f}", f"{int(r['rank'])} of {int(r['of'])}", f"{r.best_published} {r.best_score:.{k}f}",
                 "-" if pd.isna(r.mac_unseen) else f"{r.mac_unseen:.{k}f}", f"{r.unseen_share:.0%}"]
            c += ["-" if pd.isna(r.get(x)) else f"{r[x]:.{k}f} / {r.get(x + '_published', np.nan):.{k}f}" for x in arms if x != "mac"]
            c += ["-" if pd.isna(r[x]) else f"{r[x]:.{k}f}" for x in own]
            lines.append("| " + " | ".join(c) + " |")
        lines.append("")
pd.DataFrame(means).to_csv(a.out / "group_means.csv", index=False)
(a.out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
