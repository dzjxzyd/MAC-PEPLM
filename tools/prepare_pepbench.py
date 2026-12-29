"""PepBenchData-50 -> MAC-SMILES slots, plus a flag per row: was this peptide in the pretraining corpora?

prepare_pepbench.py slots DATASET   one non-canonical dataset -> cache/DATASET.json (canonical ones need no cache, they are plain sequences)
prepare_pepbench.py seen            compare every dataset with natural.*, real.* and virtual.* -> cache/seen.json
Paths: PEPBENCH_DATA (folder with one directory per dataset) and PEPBENCH_CACHE."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from mac_peplm.chem.canonical_monomers import AA_ORDER
from mac_peplm.chem.decomposition import FAILURES
from mac_peplm.data.sources import BUILT, slots_sequence
from mac_peplm.data.stores import NaturalStore
from mac_peplm.inference.embedder import smiles_slots

DATA = Path(os.environ.get("PEPBENCH_DATA", "/workspace/pepbench/data/PepBenchData-50"))
CACHE = Path(os.environ.get("PEPBENCH_CACHE", "/workspace/pepbench/cache"))


def peptides(dataset):
    """Raw peptide column: one-letter sequences for the canonical datasets, SMILES for the nc- ones."""
    kind = "smiles" if dataset.startswith("nc-") else "fasta"
    f = DATA / dataset / f"pep_{kind}.csv"
    return [str(s).strip() for s in pd.read_csv(f if f.exists() else DATA / dataset / f"{kind}.csv")["feature"]]


def write_slots(dataset):
    table, lost = {}, {}
    for s in dict.fromkeys(peptides(dataset)):
        try:
            table[s] = smiles_slots(s)
        except FAILURES as e:                            # kept in the data set: written as one glycine, reported in the summary
            table[s], lost[s] = ["", "NCC(=O)", "O"], f"{type(e).__name__}: {str(e)[:80]}"
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{dataset}.json").write_text(json.dumps({"slots": table, "lost": lost}))
    print(f"{dataset}: {len(table)} molecules, {len(lost)} not writable")


def corpus_lines(name):
    text, off = np.fromfile(BUILT / f"{name}.bin", np.uint8).tobytes(), np.load(BUILT / f"{name}.off.npy").tolist()
    return (text[a:b] for a, b in zip(off[:-1], off[1:]))


def write_seen():
    names = sorted(d.name for d in DATA.iterdir() if d.is_dir())
    letter = {a: i for i, a in enumerate(AA_ORDER)}
    want_seq, want_mol, rows = set(), set(), {}
    for d in names:
        if d.startswith("nc-"):
            c = json.loads((CACHE / f"{d}.json").read_text())
            rows[d] = [None if s in c["lost"] else ("|".join(c["slots"][s]).encode(), slots_sequence(c["slots"][s])) for s in peptides(d)]
            want_mol |= {r[0] for r in rows[d] if r}
            want_seq |= {bytes(letter[a] for a in r[1]) for r in rows[d] if r and r[1]}
        else:
            rows[d] = [bytes(letter[a] for a in s) for s in peptides(d)]
            want_seq |= set(rows[d])
    store = NaturalStore()
    codes, off = np.asarray(store.codes).tobytes(), np.asarray(store.off)
    short = np.flatnonzero(np.diff(off) <= max(map(len, want_seq)))
    a, b = off[short].tolist(), off[short + 1].tolist()
    natural = {s for s in (codes[i:j] for i, j in zip(a, b)) if s in want_seq}
    mols = {n: {s for s in corpus_lines(n) if s in want_mol} for n in ("real", "virtual")}
    out = {}
    for d in names:
        if d.startswith("nc-"):
            flag = lambda r: [n for n in mols if r[0] in mols[n]] + (["natural"] if r[1] and bytes(letter[x] for x in r[1]) in natural else []) if r else []
        else:
            flag = lambda r: ["natural"] if r in natural else []
        f = [flag(r) for r in rows[d]]
        out[d] = [int(bool(x)) for x in f]
        y = pd.read_csv(DATA / d / "label.csv").iloc[:, -1].to_numpy()
        seen, by = np.array(out[d], bool), {n: sum(n in x for x in f) for n in ("natural", "real", "virtual")}
        note = f"positives {seen[y == 1].mean():.0%}, negatives {seen[y == 0].mean():.0%}" if set(np.unique(y)) <= {0, 1} else ""
        print(f"{d:32s} rows {len(y):6d}  in pretraining {seen.mean():6.1%}  {note}  {({k: v for k, v in by.items() if v})}")
    (CACHE / "seen.json").write_text(json.dumps(out))


if __name__ == "__main__":
    write_seen() if sys.argv[1] == "seen" else write_slots(sys.argv[2])
