"""512-token vocabulary in four tiers (spec 3) and the BPE that fills the 380 data-driven motifs."""
from collections import Counter, defaultdict
import json
import math
import re

from ..chem.canonical_monomers import AA_ORDER

SIZE = 512
BRIDGES = [f"%{k}" for k in range(91, 100)]
TIER0 = ["<pad>", "<bos>", "<eos>", "<mask>", "<sep>", "<noop>", "<m>", "</m>", *BRIDGES]
CAP_TOKENS = ["<N_H>", "<N_Ac>", "<C_OH>", "<C_NH2>", "<C_NONE>"]
TIER1 = [f"<{a}>" for a in AA_ORDER] + CAP_TOKENS
BRACKETS = ["[C@@H]", "[C@H]", "[C@@]", "[C@]", "[N+]", "[O-]", "[nH]", "[n+]", "[NH+]", "[NH2+]", "[NH3+]", "[S-]"]
ELEMENTS = ["B", "b", "C", "c", "N", "n", "O", "o", "F", "Si", "P", "p", "S", "s", "Cl", "Se", "se", "Br", "I"]
TIER2 = [*BRACKETS, *ELEMENTS, "(", ")", "=", "#", "/", "\\", "[", "]", "@", "+", "-", "H",
         "1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "[S@]", "[S@@]", "."]
# Spec 3.1 lists ")C(=O)%" as the 15th backbone template, but % marks are always split off first, so it could never be
# produced. Its place goes to the bare exit carbonyl, which ring backbones (Pro: ...1C(=O)) and beta residues need.
TEMPLATES = ["N[C@@H](", "N[C@H](", ")C(=O)", "N(C)[C@@H](", "N(C)[C@H](", "[C@@H](", "[C@H](", "O[C@@H](", "O[C@H](",
             "NC(C)(C)C(=O)", "NCC(=O)", ")CC(=O)", "N[C@@](C)(", "N[C@](C)(", "C(=O)"]
SIDECHAINS = ["C(C)C", "CC(C)C", "[C@@H](C)CC", "CCC", "Cc1ccccc1", "Cc1ccc(O)cc1", "Cc1c[nH]c2ccccc12", "CO", "[C@H](O)C", "CS",
              "CCSC", "CC(=O)N", "CCC(=O)N", "CC(=O)O", "CCC(=O)O", "CCCCN", "CCCNC(=N)N", "Cc1c[nH]cn1", "CCCC"]
SEEDS = TEMPLATES + SIDECHAINS
# Half-open backbone templates are never merged with their neighbours, which guarantees "left backbone + side chain + right backbone".
BOUNDARY = {t for t in TEMPLATES if t[0] == ")" or t[-1] == "("}
N_MOTIFS = 380
assert (len(TIER0), len(TIER1), len(TIER2), len(SEEDS)) == (17, 25, 56, 34)
assert len(TIER0) + len(TIER1) + len(TIER2) + len(SEEDS) + N_MOTIFS == SIZE

_ATOM = re.compile("|".join(re.escape(b) for b in sorted([*BRACKETS, "[S@]", "[S@@]"], key=len, reverse=True)) + r"|Cl|Br|Si|Se|se|.")
_BRIDGE = re.compile(r"(%9[1-9])")


def base_symbols(text):
    """Smallest units; every character of an allowed SMILES is in tier 2, so this never fails on the 13-element set."""
    return _ATOM.findall(text)


def split_bridges(text):
    return [s for s in _BRIDGE.split(text) if s]


_SEED_BASE = sorted(((tuple(base_symbols(s)), s) for s in SEEDS), key=lambda x: -len(x[0]))
_SEED_BY_FIRST = defaultdict(list)
for _b, _s in _SEED_BASE:
    _SEED_BY_FIRST[_b[0]].append((_b, _s))


def apply_seeds(symbols, keep=None):
    """Greedy longest-first replacement by the 34 hand-set motifs; keep() decides whether an individual match is used."""
    out, i, n = [], 0, len(symbols)
    symbols = tuple(symbols)
    while i < n:
        for base, text in _SEED_BY_FIRST.get(symbols[i], ()):
            if symbols[i:i + len(base)] == base and (keep is None or keep()):
                out.append(text)
                i += len(base)
                break
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_bpe(counts, n_motifs=N_MOTIFS):
    """counts: monomer/cap string -> occurrences. Returns (motifs, merges); weight 1 + ln(count)."""
    seqs, weights = [], []
    for text, c in sorted(counts.items()):
        for seg in split_bridges(text):
            if not _BRIDGE.fullmatch(seg):
                seqs.append(apply_seeds(base_symbols(seg)))
                weights.append(1 + math.log(c))
    known = {*TIER2, *SEEDS}
    pairs, where = Counter(), defaultdict(set)

    def neighbours(s):
        return [p for p in zip(s, s[1:]) if p[0] not in BOUNDARY and p[1] not in BOUNDARY]
    for i, s in enumerate(seqs):
        for p in neighbours(s):
            pairs[p] += weights[i]
            where[p].add(i)
    motifs, merges = [], []
    while len(motifs) < n_motifs:
        if not pairs:
            raise ValueError("corpus too small for the requested vocabulary")
        best = max(pairs, key=lambda p: (pairs[p], p))
        text = best[0] + best[1]
        merges.append(best)
        if text not in known:
            known.add(text)
            motifs.append(text)
        for i in list(where[best]):
            s, w = seqs[i], weights[i]
            for p in neighbours(s):
                pairs[p] -= w
                where[p].discard(i)
            seqs[i] = s = merge_pair(s, best, text)
            for p in neighbours(s):
                pairs[p] += w
                where[p].add(i)
        for p in [p for p in pairs if not where[p]]:
            del pairs[p], where[p]
    return motifs, merges


def merge_pair(s, pair, text, keep=None):
    out, i = [], 0
    while i < len(s):
        if i + 1 < len(s) and s[i] == pair[0] and s[i + 1] == pair[1] and (keep is None or keep()):
            out.append(text)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def save_vocab(path, motifs, merges):
    tokens = [*TIER0, *TIER1, *TIER2, *SEEDS, *motifs]
    if len(tokens) != SIZE or len(set(tokens)) != SIZE:
        raise ValueError(f"vocabulary has {len(tokens)} tokens, {len(set(tokens))} distinct; {SIZE} required")
    with open(path, "w") as h:
        json.dump({"tokens": tokens, "merges": merges}, h, indent=0, ensure_ascii=False)
