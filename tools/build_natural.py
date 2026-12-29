"""Stage 1 corpus: UniRef50 5..128 aa + PeptideAtlas (human 2026-01) + Propedia peptides + DBAASP free linear peptides.

Writes built/natural.{bin,off.npy,src.npy} (residue indices in AA_ORDER) and built/natural_report.json. Sequences identical to a
downstream PPI/ChEMBL test peptide are removed. PeptideAtlas is capped because it is highly redundant tryptic fragments."""
import collections
import gzip
import json

import numpy as np
import pandas as pd

from mac_peplm.chem.canonical_monomers import AA_ORDER
from mac_peplm.data.sources import AA_SET, BUILT, OLD, RAW, helm_sequence, test_sequences_raw

TARGET, ATLAS_CAP, VALID = 15_000_000, 1_500_000, 20_000
SOURCES = ("uniref50", "peptideatlas", "propedia", "dbaasp")


def fasta(handle):
    seq = []
    for line in handle:
        if line[0] == ">":
            if seq:
                yield "".join(seq)
            seq = []
        elif seq is not None:
            seq.append(line.strip())
    if seq:
        yield "".join(seq)


def main():
    stats = collections.Counter()
    test = test_sequences_raw()
    for f in sorted((OLD / "downstream").glob("chembl*_test.csv")):
        test |= {s for s in map(helm_sequence, pd.read_csv(f, usecols=["helm_notation"])["helm_notation"].unique()) if s}
    seen, seqs, src = set(), [], []

    def add(s, k):
        stats[SOURCES[k], "read"] += 1
        if not 5 <= len(s) <= 128 or not set(s) <= AA_SET:
            return
        h = hash(s)
        if h in seen:
            return
        seen.add(h)
        if s in test:
            stats[SOURCES[k], "test peptide removed"] += 1
            return
        seqs.append(s)
        src.append(k)
        stats[SOURCES[k], "eligible"] += 1
    # small curated sources first so that they win de-duplication
    for s in pd.read_csv(OLD / "mlm/propedia_deduplicated.csv", usecols=["Peptide_Sequence"])["Peptide_Sequence"].dropna().unique():
        add(str(s), 2)
    for r in json.loads((RAW / "dbaasp.json").read_text()):
        if r["complexity"] == "monomer" and r["sequence"] and not r["nTerminus"] and not r["cTerminus"]:
            add(r["sequence"], 3)
    curated = len(seqs)
    with open(RAW / "peptideatlas_human_202601.fasta") as h:
        for s in fasta(h):
            add(s, 1)
    atlas = len(seqs)
    with gzip.open(RAW / "uniref50.fasta.gz", "rt") as h:
        for s in fasta(h):
            add(s, 0)
    rng = np.random.default_rng(42)
    keep_atlas = np.arange(curated, atlas)
    if len(keep_atlas) > ATLAS_CAP:
        keep_atlas = rng.choice(keep_atlas, ATLAS_CAP, replace=False)
    rest = np.arange(atlas, len(seqs))
    room = TARGET + VALID - curated - len(keep_atlas)
    if len(rest) > room:
        rest = rng.choice(rest, room, replace=False)
    index = rng.permutation(np.concatenate([np.arange(curated), keep_atlas, rest]))
    code = np.full(256, 255, np.uint8)
    for i, a in enumerate(AA_ORDER):
        code[ord(a)] = i
    lengths = np.fromiter((len(seqs[i]) for i in index), np.int64, len(index))
    off = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.empty(off[-1], np.uint8)
    for k, i in enumerate(index):
        flat[off[k]:off[k + 1]] = code[np.frombuffer(seqs[i].encode(), np.uint8)]
    assert flat.max() < 20
    flat.tofile(BUILT / "natural.bin")
    np.save(BUILT / "natural.off.npy", off)
    np.save(BUILT / "natural.src.npy", np.asarray(src, np.uint8)[index])
    kept = np.bincount(np.asarray(src)[index], minlength=4)
    report = {"sequences": len(index), "validation": f"first {VALID} rows", "residues": int(off[-1]), "mean_length": float(lengths.mean()),
              "kept": dict(zip(SOURCES, kept.tolist())), "stats": {" | ".join(k): v for k, v in stats.items()}}
    (BUILT / "natural_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
