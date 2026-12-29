"""Decompose every distinct SMILES of a CSV column in parallel; report success rate and failure reasons."""
import argparse
import collections
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mac_peplm.chem.decomposition import FAILURES, decompose  # noqa: E402


def one(smi):
    t = time.time()
    try:
        d = decompose(smi)
        return smi, d.slots, d.cyclic, d.bridges, "", time.time() - t
    except FAILURES as e:
        return smi, None, None, None, str(e), time.time() - t
    except Exception as e:                               # a bug, not a chemistry limit: reported separately
        return smi, None, None, None, f"BUG {type(e).__name__}: {e}", time.time() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--column", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    smiles = pd.read_csv(a.csv, usecols=[a.column], low_memory=False)[a.column].dropna().drop_duplicates().tolist()[::a.stride][:a.limit]
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    t = time.time()
    with mp.Pool(n) as pool:
        rows = pool.map(one, smiles, chunksize=16) if n > 1 else [one(s) for s in smiles]
    ok = [r for r in rows if r[1]]
    why = collections.Counter(r[4].split(":")[0] for r in rows if not r[1])
    print(f"{a.csv.split('/')[-1]}: {len(ok)}/{len(rows)} = {100 * len(ok) / len(rows):.2f}%  cyclic {sum(r[2] for r in ok)}  "
          f"seconds {time.time() - t:.0f}  slowest {max(r[5] for r in rows):.1f}s  failures {dict(why)}")
    seen = collections.Counter()
    for r in rows:
        k = r[4].split(":")[0]
        if not r[1] and seen[k] < 6:
            seen[k] += 1
            print("  FAIL", k, "|", r[0][:230], "|", r[4].partition(":")[2][:260])
    if a.out:
        a.out.write_text("".join(json.dumps({"smiles": r[0], "slots": r[1], "cyclic": r[2], "bridges": r[3], "error": r[4]}) + "\n" for r in rows))


if __name__ == "__main__":
    main()
