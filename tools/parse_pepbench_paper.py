"""Published PepBenchmark scores -> CSV (dataset, metric, model, mean, std). Usage: parse_pepbench_paper.py LATEX_SOURCE_DIR OUT.csv
Canonical sets: hybrid-split tables. Non-canonical sets: ECFP-split table. Interaction: cold-start table with frozen protein encoder."""
import csv
from pathlib import Path
import re
import sys

NAME = {"E.coli_mic": "antimicrobial_E_coli_mic", "P.aeruginosa_mic": "antimicrobial_P_aeruginosa_mic", "S.aureus_mic": "antimicrobial_S_aureus_mic",
        "nc-cpp": "nc-cpp_pampa", "ppi": "PpI", "ppi_ba": "PpI_ba", "nc_ppi_ba": "nc-PpI_ba"}
FILES = [("experiment/natural_cls_main", "roc_auc"), ("appendix/natural_cls_hydra_all", "roc_auc"), ("experiment/natural_reg_main", "mae"),
         ("appendix/natural_reg_hydra_all", "mae"), ("appendix/non_natural_ecfp", None), ("experiment/ppi_main", None)]
rows = {}
for name, metric in FILES:
    text = "\n".join(l for l in (Path(sys.argv[1]) / f"tables/{name}.tex").read_text().splitlines() if not l.lstrip().startswith("%"))
    for table in re.findall(r"\\toprule(.*?)\\bottomrule", text, flags=re.S):
        models = None
        for line in re.split(r"\\\\", table):
            cells = [re.sub(r"\\(cmidrule\(lr\)\{[^}]*\}|midrule|hline)", "", c).strip().replace(r"\_", "_") for c in line.split("&")]
            if models is None:
                found = [c for c in cells if c and "multirow" not in c]
                models = found if "RF" in cells or "ESM2-8M" in cells or "ECFP4" in cells else None
                continue
            pairs = [None if re.fullmatch(r"\$?-\$?", c) else re.search(r"(\d+\.\d+)_\{\\pm\s*(\d+\.\d+)\}", c) for c in cells[-len(models):]]
            if not any(pairs):
                continue
            label = next(c for c in cells if c and "multirow" not in c and c not in ("cls", "reg", "AUC ROC", "MAE")).replace(" ", "_")
            kind = metric or ("mae" if label in ("nc-cpp", "ppi_ba", "nc_ppi_ba") else "roc_auc")
            for m, p in zip(models, pairs):
                if p:
                    rows[NAME.get(label, label), m] = kind, float(p[1]), float(p[2])
with open(sys.argv[2], "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["dataset", "metric", "model", "mean", "std"])
    w.writerows([d, k, m, a, b] for (d, m), (k, a, b) in sorted(rows.items()))
names = sorted({d for d, _ in rows})
print(len(rows), "scores,", len(names), "datasets:", {d: sum(x == d for x, _ in rows) for d in names})
