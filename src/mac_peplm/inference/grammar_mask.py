"""Light grammar for <m> blocks and whole sequences (spec 7.1 step 3).

Blocks: chemistry tokens only, parentheses never negative and closed at the end, every local ring digit used an even number of
times, brackets closed. Sequence: every %9k appears exactly twice; the C cap is <C_NONE> when the exit carbonyl closes a ring."""
import re

import numpy as np
from rdkit import Chem

from ..tokenizer.vocab import _BRIDGE

class TokenGrammar:
    """Per-token effects on the block state: net/minimum parenthesis depth, ring-digit parity, bracket opening."""

    def __init__(self, tok):
        self.tok = tok
        n = len(tok.tokens)
        self.net, self.low = np.zeros(n, int), np.zeros(n, int)
        self.rings = np.zeros((n, 10), bool)
        self.bracket = np.zeros(n, int)                  # +1 leaves a bracket open, -1 closes one opened before
        self.chem = np.zeros(n, bool)
        self.chem[tok.chem_start:] = True
        for i in range(tok.chem_start, n):
            d, inside = 0, False
            for ch in re.sub(r"\[[^\]]*\]", "", tok.tokens[i]):
                if ch == "[":
                    inside = True
                elif ch == "]":
                    self.bracket[i] -= 1
                elif ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                    self.low[i] = min(self.low[i], d)
                elif ch.isdigit():
                    self.rings[i, int(ch)] ^= True
            self.bracket[i] += inside
            self.net[i] = d
        # Only the twelve locked bracket atoms are sampled; raw bracket characters exist for encoding rare atoms.
        self.chem &= self.bracket == 0
        self.chem[[tok.id[c] for c in ".[]@+H0"]] = False
        self.residues = np.zeros(n, bool)
        self.residues[list(tok.aa_id.values())] = True
        self.bridge = np.zeros(n, bool)
        self.bridge[tok.bridge_ids] = True

    def allowed(self, prefix, remaining):
        """Mask over the vocabulary for the next token of a block, given its prefix and the free positions left after it."""
        depth = int(self.net[prefix].sum()) if len(prefix) else 0
        open_rings = np.logical_xor.reduce(self.rings[prefix], axis=0) if len(prefix) else np.zeros(10, bool)
        ok = self.chem & (depth + self.low >= 0)
        after_depth = depth + self.net
        after_rings = (open_rings[None] ^ self.rings).sum(1)
        need = after_depth + after_rings                          # each open item needs at most one more token
        ok &= need <= remaining
        ok[self.tok.noop] = depth == 0 and not open_rings.any() and len(prefix) > 0
        if len(prefix) and prefix[-1] == self.tok.noop:                       # <noop> only as a tail
            ok[:] = False
            ok[self.tok.noop] = True
        return ok

    def complete(self, ids):
        ids = np.asarray([i for i in ids if i != self.tok.noop], int)
        depth = np.cumsum(self.net[ids]) if len(ids) else np.zeros(1, int)
        return len(ids) > 0 and depth[-1] == 0 and (depth >= 0).all() and not np.logical_xor.reduce(self.rings[ids], axis=0).any() \
            and self.bracket[ids].sum() == 0


def _cap_marks(text):
    """Drop the bridge marks (and a bond symbol in front of them) so that a single slot can be parsed on its own."""
    return re.sub(r"[=/\\#]?%9[1-9]", "", text)


def slot_ok(text, residue=True):
    """One residue must start with a chain heteroatom, end with an exit carbonyl and be a sane molecule when capped."""
    if residue:
        if not re.match(r"[NOS](?![a-z])", text) or not re.search(r"C\(=O\)(?:%9[1-9])*$", text):
            return False
        depth = 0
        core = re.sub(r"\[[^\]]*\]", "X", re.sub(r"(?:%9[1-9])+$", "", text))[:-5]
        for ch in core:
            depth += (ch == "(") - (ch == ")")
        if depth:                                        # the exit carbonyl must sit on the main chain, not in a branch
            return False
        text = "C" + _cap_marks(text) + "N"
    else:
        text = _cap_marks(text) + ("C" if text else "")
    mol = Chem.MolFromSmiles(text)
    return mol is not None and "." not in text


def sequence_ok(slots):
    """Global rules: every bridge mark exactly twice, ring closure at the C terminus means an empty C cap."""
    marks = [m for s in slots for m in _BRIDGE.findall(s)]
    if any(marks.count(m) != 2 for m in marks):
        return False
    return not (re.search(r"C\(=O\)(?:%9[1-9])+$", slots[-2]) and slots[-1])

