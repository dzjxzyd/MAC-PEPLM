"""Copy of the real-peptide corpus without the molecules of PepBenchmark's non-canonical data sets.

Reason: up to 76 % of the positives but none of the (generated) negatives of nc-antibacterial, nc-antimicrobial and nc-hemolytic occur in real.*,
so a model pretrained on them could tell the classes apart by familiarity. Usage: exclude_pepbench.py OUT_DIR [DATASET ...]
(default: all nc- sets; the original corpus is never touched)."""
import json
from pathlib import Path
import sys

import numpy as np

from mac_peplm.data.sources import BUILT
from prepare_pepbench import CACHE

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
assert out.resolve() != BUILT.resolve()
drop = set()
names = sys.argv[2:] or sorted(f.stem for f in CACHE.glob("nc-*.json"))
for f in (CACHE / f"{n}.json" for n in names):
    c = json.loads(f.read_text())
    drop |= {"|".join(v).encode() for s, v in c["slots"].items() if s not in c["lost"]}
text, off = np.fromfile(BUILT / "real.bin", np.uint8).tobytes(), np.load(BUILT / "real.off.npy")
rows = [text[a:b] for a, b in zip(off[:-1].tolist(), off[1:].tolist())]
keep = np.array([r not in drop for r in rows])
kept = [r for r, k in zip(rows, keep) if k]
np.frombuffer(b"".join(kept), np.uint8).tofile(out / "real.bin")
np.save(out / "real.off.npy", np.concatenate([[0], np.cumsum([len(r) for r in kept])]).astype(np.int64))
np.save(out / "real.desc.npy", np.load(BUILT / "real.desc.npy")[keep])
report = {"datasets": names, "rows_before": len(rows), "removed": int((~keep).sum()), "rows_after": len(kept), "benchmark_molecules": len(drop)}
(out / "exclusion.json").write_text(json.dumps(report))
print(report)
