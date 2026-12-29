"""Collect gates, training summaries and downstream metrics into project/PepScale/results/<campaign>; compare with peptide-llm runs."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from mac_peplm.data.sources import OLD_PROJECT as OLD, RESULTS

p = argparse.ArgumentParser()
p.add_argument("--campaign", type=Path, required=True)
a = p.parse_args()
out = RESULTS / a.campaign.name
out.mkdir(parents=True, exist_ok=True)
rows = []
for f in sorted((a.campaign / "downstream").glob("seed*/*.json")):
    task, strategy = f.stem.split("__")
    rows += [{"arm": "mac_peplm", "seed": int(f.parent.name[4:]), "strategy": strategy, "benchmark": task, "metric": m, "value": v}
             for m, v in json.loads(f.read_text()).items() if not m.startswith("val_")]
expected = 3 * (6 * 3 + 4 * 2)
done = len({(r["seed"], r["strategy"], r["benchmark"]) for r in rows})
lines = [f"# MAC-PepLM `{a.campaign.name}`", "", f"Downstream runs finished: {done}/{expected}.", "", "## Gates", ""]
for g in ("m1", "m2", "m3", "m4"):
    f = a.campaign / f"gates/{g}.json"
    if f.exists():
        r = json.loads(f.read_text())
        shutil.copy2(f, out / f"gate_{g}.json")
        lines += [f"**{g}: {'passed' if r['passed'] else 'NOT passed'}**", ""]
        lines += [f"- {'ok' if c['passed'] else 'MISSED'} | {k}: {c['value']} (required {c['required']})" for k, c in r["checks"].items()] + [""]
waived = a.campaign / "gates/m4_waived.json"
if waived.exists() and not (a.campaign / "gates/m4.json").exists():
    shutil.copy2(waived, out / "gate_m4_waived.json")
    lines += ["**m4: NOT passed, waived by the project owner**", ""] + [f"- {k}: {v}" for k, v in json.loads(waived.read_text()).items() if k != "passed"] + [""]
for s in ("plan.json",):
    if (a.campaign / s).exists():
        shutil.copy2(a.campaign / s, out / s)
for s in ("smoke", "stage1", "stage2a", "stage2b"):
    f = a.campaign / s / "metrics.jsonl"
    if f.exists():
        shutil.copy2(f, out / f"{s}_metrics.jsonl")
if rows:
    new = pd.DataFrame(rows)
    new.to_csv(out / "per_seed_metrics.csv", index=False)
    frames = [new]
    for d in ("results-HELM-CONTROL-BERT", "results-REPR-MULTISEED-BERT", "results-BILN-SMILES-BERT", "results-PEP-DESC-BERT", "results-HELM-DUAL-BERT"):
        f = OLD / d / "per_seed_metrics.csv"
        if f.exists():
            t = pd.read_csv(f)
            if len(t):
                if "arm" not in t:
                    t["arm"] = "dual"
                if "strategy" not in t:
                    t["strategy"] = ["full" if b.startswith("permeability") else "head" for b in t["benchmark"]]
                frames.append(t)
    every = pd.concat(frames)
    pick = every[((every.metric == "r2") & every.benchmark.str.startswith("perm")) | ((every.metric == "roc_auc") & every.benchmark.str.startswith("ppi"))]
    table = pick.groupby(["strategy", "benchmark", "arm"])["value"].agg(["mean", "std", "count"]).reset_index()
    table.to_csv(out / "comparison.csv", index=False)
    lines += ["## Downstream, mean over seeds (R2 for permeability, ROC-AUC for PPI)", "",
              "MAC-PepLM: one pretraining seed, three downstream seeds. The other arms: three pretraining seeds. Same splits.", ""]
    for strategy, t in table.groupby("strategy"):
        w = t.pivot(index="benchmark", columns="arm", values="mean").round(3)
        w = w[["mac_peplm", *[c for c in w.columns if c != "mac_peplm"]]] if "mac_peplm" in w else w
        lines += [f"### {strategy}", "", "| benchmark | " + " | ".join(w.columns) + " |", "|" + "---|" * (len(w.columns) + 1)]
        lines += ["| " + " | ".join([b, *("" if pd.isna(v) else f"{v:.3f}" for v in r)]) + " |" for b, r in zip(w.index, w.values)] + [""]
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
raise SystemExit(0 if done == expected else 1)
