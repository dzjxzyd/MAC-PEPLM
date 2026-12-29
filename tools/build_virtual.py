"""Virtual library. part INDEX COUNT TOTAL (array) writes built/virtual_parts; merge packs virtual.* and real.* stores."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from rdkit import Chem

from mac_peplm.chem.canonical_monomers import AA_ORDER
from mac_peplm.chem.decomposition import FAILURES, decompose
from mac_peplm.chem.descriptors import descriptors
from mac_peplm.chem.synth_augment import Synthesiser, random_length
from mac_peplm.data.sources import BUILT
from mac_peplm.data.stores import NaturalStore, write_mod_store

CHUNK = 2000
G = {}


def init():
    mono = [(s, c) for s, c in json.loads((BUILT / "monomers.json").read_text()) if len(s) <= 90]
    G["mono"], G["w"] = [m for m, _ in mono], np.sqrt([c for _, c in mono])
    G["natural"] = NaturalStore()
    G["test"] = set((BUILT / "downstream_test_keys.txt").read_text().split())


def chunk(seed):
    """One deterministic chunk of accepted molecules: (keys, slots, descriptors, attempts)."""
    rng = np.random.default_rng([7, seed])
    syn, nat = Synthesiser(G["mono"], G["w"], rng), G["natural"]
    keys, slots, desc, tried = [], [], [], 0
    while len(keys) < CHUNK:
        tried += 1
        n = random_length(rng)
        if rng.random() < .75:
            s = nat[int(rng.integers(20000, len(nat)))]
            if len(s) > n:
                k = int(rng.integers(0, len(s) - n + 1))
                s = s[k:k + n]
        else:
            s = rng.integers(0, 20, n)
        raw = syn.make([AA_ORDER[c] for c in s])
        if raw is None:
            continue
        try:
            d = decompose("".join(raw), min_residues=3)
        except FAILURES:
            continue
        if d.smiles in G["test"] or len(d.smiles) > 1500:
            continue
        keys.append(d.smiles)
        slots.append(d.slots)
        desc.append(descriptors(Chem.MolFromSmiles(d.smiles)))
    return keys, slots, np.asarray(desc, np.float32), tried


def real_row(line):
    r = json.loads(line)
    return r["slots"], descriptors(Chem.MolFromSmiles(r["key"])), r["source"], r["cyclic"], r["bridges"]


def main():
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    out = BUILT / "virtual_parts"
    out.mkdir(exist_ok=True)
    if sys.argv[1] == "part":
        index, count, total = map(int, sys.argv[2:5])
        seeds = [s for s in range(total // CHUNK) if s % count == index]
        tried = 0
        with mp.Pool(cpus, init) as pool:
            for s, (k, sl, d, t) in zip(seeds, pool.imap(chunk, seeds)):
                np.save(out / f"{s}.npy", d)
                (out / f"{s}.json").write_text(json.dumps([k, sl]))
                tried += t
        print(f"part {index}: {len(seeds) * CHUNK} accepted of {tried} ({100 * len(seeds) * CHUNK / max(tried, 1):.1f}%)")
        return
    total = int(sys.argv[2])
    seen, slots, desc = set(), [], []
    for s in range(total // CHUNK):
        k, sl = json.loads((out / f"{s}.json").read_text())
        d = np.load(out / f"{s}.npy")
        keep = [i for i, key in enumerate(k) if hash(key) not in seen and not seen.add(hash(key))]
        slots += [sl[i] for i in keep]
        desc.append(d[keep])
    write_mod_store("virtual", slots, np.concatenate(desc))
    print("virtual", len(slots))
    with mp.Pool(cpus) as pool:
        rows = pool.map(real_row, (BUILT / "real.jsonl").open(), chunksize=256)
    order = np.random.default_rng(42).permutation(len(rows))                       # the first rows are the validation set
    rows = [rows[i] for i in order]
    write_mod_store("real", [r[0] for r in rows], [r[1] for r in rows])
    (BUILT / "real.meta.json").write_text(json.dumps([r[2:] for r in rows]))
    print("real", len(rows))


if __name__ == "__main__":
    main()
