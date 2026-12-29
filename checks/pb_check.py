"""Can MAC-SMILES write every PepBenchData-50 peptide? One process per share of the work."""
import sys, json, time, collections
from pathlib import Path
import pandas as pd
from mac_peplm.chem.canonical_monomers import AA_ORDER
from mac_peplm.chem.decomposition import FAILURES
from mac_peplm.inference.embedder import smiles_slots
D = Path("/workspace/pepbench/data/PepBenchData-50")
part = sys.argv[1]
if part == "natural":
    for d in sorted(D.iterdir()):
        f = d / "pep_fasta.csv" if (d / "pep_fasta.csv").exists() else d / "fasta.csv"
        if d.name.startswith("nc-"): continue
        s = pd.read_csv(f)["feature"].astype(str); bad = s[[bool(set(x) - set(AA_ORDER)) for x in s]]
        L = s.str.len(); y = pd.read_csv(d / "label.csv").iloc[:, -1]
        print("%-32s n=%d len %d-%d mean %.0f, duplicates %d, letters outside the 20: %d %s" % (d.name, len(s), L.min(), L.max(), L.mean(), s.duplicated().sum(), len(bad), bad.head(2).tolist()))
else:
    d = D / part; f = d / "pep_smiles.csv" if (d / "pep_smiles.csv").exists() else d / "smiles.csv"
    s = pd.read_csv(f)["feature"].astype(str); t = time.time(); bad, n = collections.Counter(), []; example = {}
    for x in dict.fromkeys(s):
        try: n.append(len(smiles_slots(x)) - 2)
        except FAILURES as e: bad[type(e).__name__ + ": " + str(e)[:60]] += 1; example.setdefault(str(e)[:60], x[:150])
    print("%-18s rows %d unique %d | residues min %d median %d max %d | failures %d %s | %.0f s" % (part, len(s), s.nunique(), min(n), sorted(n)[len(n) // 2], max(n), sum(bad.values()), dict(bad.most_common(4)), time.time() - t), list(example.items())[:2])
