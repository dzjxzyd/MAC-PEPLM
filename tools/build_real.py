"""Real modified / cyclic peptides from ChEMBL 37, SureChEMBL, CycPeptMPDB, CREMP, DBAASP -> decomposed, de-duplicated JSONL.

Usage: build_real.py part SOURCE INDEX COUNT   (array job, writes built/real_parts/SOURCE_INDEX.jsonl)
       build_real.py merge                     (writes built/real.jsonl and built/real_report.json)"""
import collections
import gzip
import json
import multiprocessing as mp
import os
import sys

import pandas as pd
from rdkit import Chem

from mac_peplm.chem.canonical_monomers import AA_SMILES
from mac_peplm.chem.decomposition import FAILURES, decompose
from mac_peplm.chem.synth_augment import D_AA
from mac_peplm.data.sources import BUILT, OLD, RAW, slots_sequence, standard_key, test_sequences_raw, test_smiles_raw

UNIT = "[$([NX3;!$(N=*)]),$([OX2])]"
PEPTIDE = Chem.MolFromSmarts(f"[NX3][CX4][CX3](=O){UNIT}[CX4][CX3](=O){UNIT}[CX4][CX3](=O)")
SPECIAL = {"cycpeptmpdb": (OLD / "mlm/cycpeptmpdb_deduplicated.csv", "SMILES"), "cremp": (OLD / "mlm/cremp_deduplicated.csv", "smiles")}


def cheap(s):
    return len(s) <= 1400 and s.count("=O") >= 3 and s.count("N") >= 3


def rows(source, index, count):
    if source == "chembl":
        with gzip.open(RAW / "chembl_37_chemreps.txt.gz", "rt") as h:
            next(h)
            for i, line in enumerate(h):
                if i % count == index:
                    yield line.split("\t", 2)[1]
    elif source == "surechembl":
        import pyarrow.parquet as pq
        f = pq.ParquetFile(RAW / "surechembl_compounds.parquet")
        col = next(c for c in f.schema_arrow.names if "smiles" in c.lower())
        for g in range(index, f.num_row_groups, count):
            for batch in f.iter_batches(batch_size=65536, row_groups=[g], columns=[col]):
                yield from (s for s in batch.column(0).to_pylist() if s)
    elif source == "dbaasp":
        # Lower case = D residue. The list does not flag backbone cyclisation or disulfide pairing, so only C-terminally
        # amidated entries (cannot be head-to-tail cyclic) with at most one Cys are used.
        table = {**AA_SMILES, **{a.lower(): v for a, v in D_AA.items()}, "g": AA_SMILES["G"]}
        caps = {None: "", "ACT": "CC(=O)"}
        for r in json.loads((RAW / "dbaasp.json").read_text()):
            seq, n, c = r["sequence"] or "", r["nTerminus"], r["cTerminus"]
            if r["complexity"] == "monomer" and 3 <= len(seq) <= 60 and set(seq) <= set(table) and seq.upper().count("C") < 2 \
                    and n in caps and c == "AMD":
                yield caps[n] + "".join(table[a] for a in seq) + "N"
    else:
        path, col = SPECIAL[source]
        for i, s in enumerate(pd.read_csv(path, usecols=[col], low_memory=False)[col].dropna().drop_duplicates()):
            if i % count == index:
                yield s


def one(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None or not mol.HasSubstructMatch(PEPTIDE):
        return None
    try:
        d = decompose(smi, min_residues=3)
    except FAILURES as e:
        return "fail:" + str(e).split(":")[0]
    if mol.GetNumHeavyAtoms() > 600:
        return "fail:over 600 heavy atoms"
    return {"key": d.smiles, "slots": d.slots, "cyclic": d.cyclic, "bridges": d.bridges}


def part(source, index, count):
    out = BUILT / "real_parts"
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()

    def feed():
        for s in rows(source, index, count):
            stats["read"] += 1
            if cheap(s):
                stats["prefiltered"] += 1
                yield s
    tmp = out / f"{source}_{index}.tmp"
    with mp.Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool, tmp.open("w") as h:
        for r in pool.imap_unordered(one, feed(), chunksize=64):
            if r is None:
                stats["not a peptide"] += 1
            elif isinstance(r, str):
                stats[r] += 1
            else:
                stats["ok"] += 1
                h.write(json.dumps({**r, "source": source}) + "\n")
    tmp.rename(out / f"{source}_{index}.jsonl")
    (out / f"{source}_{index}.stats.json").write_text(json.dumps(stats))
    print(source, index, dict(stats))


def merge(order=("cycpeptmpdb", "chembl", "dbaasp", "cremp", "surechembl")):
    with mp.Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        test = {k for k in pool.imap_unordered(standard_key, test_smiles_raw(), chunksize=32) if k}
    test_seq = test_sequences_raw()
    seen, kept, report = set(), collections.Counter(), collections.defaultdict(collections.Counter)
    excluded = []
    with (BUILT / "real.tmp").open("w") as h:
        for source in order:
            files = sorted((BUILT / "real_parts").glob(f"{source}_*.jsonl"))
            if not files:
                raise SystemExit(f"no parts for {source}")
            for f in files:
                for k, v in json.loads(f.with_suffix("").with_suffix(".stats.json").read_text()).items():
                    report[source][k] += v
                for line in f.open():
                    r = json.loads(line)
                    if r["key"] in seen:
                        report[source]["duplicate"] += 1
                        continue
                    seen.add(r["key"])
                    seq = slots_sequence(r["slots"])
                    if r["key"] in test or (seq and seq in test_seq):
                        report[source]["downstream test molecule removed"] += 1
                        excluded.append(r["key"])
                        continue
                    r["natural"] = seq is not None
                    kept[source, r["natural"]] += 1
                    h.write(json.dumps(r) + "\n")
    (BUILT / "real.tmp").rename(BUILT / "real.jsonl")
    (BUILT / "downstream_test_keys.txt").write_text("\n".join(sorted(test)) + "\n")
    summary = {"kept": {f"{s}{' natural linear' if n else ''}": c for (s, n), c in sorted(kept.items())},
               "downstream_test_molecules": len(test), "sources": report}
    (BUILT / "real_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(*[tuple(a.split(",")) for a in sys.argv[2:3]])
    else:
        part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
