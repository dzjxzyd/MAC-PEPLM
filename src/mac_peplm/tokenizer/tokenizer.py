"""MAC-SMILES tokenizer: slots -> (input_ids, r_idx, l_idx, s_idx) and the "".join decoder (spec 3.2, 4.2)."""
import json

import numpy as np

from ..chem.canonical_monomers import AA_ORDER, AA_SMILES, C_CAPS, N_CAPS, STRING_TO_AA
from .vocab import SIZE, TIER0, TIER1, TIER2, _BRIDGE, apply_seeds, base_symbols, merge_pair, split_bridges

S_RESIDUE, S_BLOCK, S_CAP, S_UNKNOWN = 0, 1, 2, 3
CHAIN_GAP = 64


class MacTokenizer:
    def __init__(self, path):
        data = json.load(open(path))
        self.tokens = data["tokens"]
        self.rank = {tuple(p): i for i, p in enumerate(data["merges"])}
        self.id = {t: i for i, t in enumerate(self.tokens)}
        if len(self.tokens) != SIZE or len(self.id) != SIZE:
            raise ValueError("vocabulary must hold 512 distinct tokens")
        self.pad, self.bos, self.eos, self.mask, self.sep, self.noop, self.open, self.close = range(8)
        self.bridge_ids = [self.id[f"%{k}"] for k in range(91, 100)]
        self.aa_id = {a: self.id[f"<{a}>"] for a in AA_ORDER}
        self.first_aa = self.aa_id["G"]
        self.n_cap = {v: self.id[k] for k, v in N_CAPS.items()}
        self.c_cap = {v: self.id[k] for k, v in C_CAPS.items()}
        n0, n1 = len(TIER0), len(TIER1)
        self.tier = np.array([0] * n0 + [1] * n1 + [2] * len(TIER2) + [3] * (SIZE - n0 - n1 - len(TIER2)))
        self.chem_start = n0 + n1
        silent = {t: "" for t in TIER0[:8]}
        silent.update(N_CAPS)
        silent.update(C_CAPS)
        silent.update({f"<{a}>": s for a, s in AA_SMILES.items()})
        self.text = [silent.get(t, t) for t in self.tokens]
        self._cache = {}

    # -- chemistry strings ------------------------------------------------------------------------------------------
    def encode_chem(self, text, dropout=0.0, rng=None):
        """Token ids of one chemistry string; dropout > 0 skips each seed match / merge with that probability."""
        if not dropout:
            hit = self._cache.get(text)
            if hit is None:
                hit = self._encode_chem(text, None)
                if len(self._cache) < 400000:
                    self._cache[text] = hit
            return hit
        return self._encode_chem(text, lambda: rng.random() >= dropout)

    def _encode_chem(self, text, keep):
        out = []
        for seg in split_bridges(text):
            if _BRIDGE.fullmatch(seg):
                out.append(self.id[seg])
                continue
            s = apply_seeds(base_symbols(seg), keep)
            while len(s) > 1:
                ranked = sorted({p for p in zip(s, s[1:]) if p in self.rank}, key=self.rank.__getitem__)
                for pair in ranked:
                    merged = merge_pair(s, pair, pair[0] + pair[1], keep)
                    if len(merged) < len(s):
                        s = merged
                        break
                else:
                    break
            out.extend(self.id[t] for t in s)
        return out

    # -- slots ------------------------------------------------------------------------------------------------------
    def macro(self, slot, position, last):
        """Single-token id of a slot or None when it needs an <m> block."""
        if position == 0:
            return self.n_cap.get(slot)
        if position == last:
            return self.c_cap.get(slot)
        aa = STRING_TO_AA.get(slot)
        return None if aa is None else self.aa_id[aa]

    def slot_tokens(self, slots, unzip=None, dropout=0.0, rng=None):
        """List of token-id lists, one per slot. unzip: bool per slot, natural residues to expand."""
        out, last = [], len(slots) - 1
        for i, s in enumerate(slots):
            m = self.macro(s, i, last)
            if m is not None and not (unzip is not None and unzip[i] and 0 < i < last):
                out.append([m])
            else:
                out.append([self.open, *self.encode_chem(s, dropout, rng), self.close])
        return out

    def assemble(self, slot_ids, start=0, bos=True, eos=True):
        """Flat (input_ids, r_idx, l_idx, s_idx) arrays; r: 0 <bos>, 1 N cap, 2..L+1 residues, L+2 C cap, L+3 <eos>."""
        ids, r, l, s = ([self.bos], [start], [0], [S_UNKNOWN]) if bos else ([], [], [], [])
        last = len(slot_ids) - 1
        for i, t in enumerate(slot_ids):
            ids.extend(t)
            r.extend([start + i + 1] * len(t))
            l.extend(range(len(t)))
            s.extend([S_CAP if i in (0, last) else S_BLOCK if len(t) > 1 else S_RESIDUE] * len(t))
        if eos:
            ids.append(self.eos)
            r.append(start + last + 2)
            l.append(0)
            s.append(S_UNKNOWN)
        return tuple(np.asarray(x, dtype=np.int32) for x in (ids, r, l, s))

    def encode(self, slots, **kw):
        return self.assemble(self.slot_tokens(slots, **kw))

    def encode_complex(self, chains, **kw):
        """Several chains joined by <sep>; the residue index jumps by an extra 64 between chains."""
        parts, start = [], 0
        for k, slots in enumerate(chains):
            part = self.assemble(self.slot_tokens(slots, **kw), start=start, bos=k == 0, eos=k == len(chains) - 1)
            parts.append(part)
            start = int(part[1][-1])
            if k < len(chains) - 1:
                sep = start + 1
                parts.append(tuple(np.asarray([v], dtype=np.int32) for v in (self.sep, sep, 0, S_UNKNOWN)))
                start = sep + CHAIN_GAP
        return tuple(np.concatenate(x) for x in zip(*parts))

    def decode(self, ids):
        """SMILES per chain (split at <sep>)."""
        chains, cur = [], []
        for i in ids:
            if i == self.sep:
                chains.append("".join(cur))
                cur = []
            else:
                cur.append(self.text[int(i)])
        return [*chains, "".join(cur)]

    def decode_slots(self, ids, r_idx):
        """Chemistry string of every slot, from the r index."""
        out = {}
        for i, r in zip(ids, r_idx):
            if int(i) not in (self.bos, self.eos):
                out[int(r)] = out.get(int(r), "") + self.text[int(i)]
        return [out[k] for k in sorted(out)]
