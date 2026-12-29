"""Monomer statistics of the real library (downstream test molecules already removed) -> 512-token vocabulary."""
import collections
import json
import re

from mac_peplm.chem.canonical_monomers import STRING_TO_AA
from mac_peplm.data.sources import BUILT
from mac_peplm.tokenizer.vocab import save_vocab, train_bpe

counts, residues = collections.Counter(), collections.Counter()
for line in (BUILT / "real.jsonl").open():
    slots = json.loads(line)["slots"]
    for i, s in enumerate(slots):
        s = re.sub(r"%9[1-9]", "%91", s)
        inner = 0 < i < len(slots) - 1
        if s in STRING_TO_AA or s in ("", "O", "N", "CC(=O)"):
            continue
        counts[s] += 1
        if inner and "%" not in s:
            residues[s] += 1
motifs, merges = train_bpe(counts)
save_vocab(BUILT / "vocab.json", motifs, merges)
json.dump(residues.most_common(), (BUILT / "monomers.json").open("w"))
print(len(counts), "distinct non-natural slots;", len(residues), "residues without bridges;", len(merges), "merges")
print("first motifs", motifs[:60])
