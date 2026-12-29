"""Iterative denoising for de novo design and site redesign with constrained decoding (spec 7.1).

The first steps reveal the most confident tokens on a cosine schedule. The final pass walks through the unfinished slots from left
to right under the block grammar; a block that is not a sane residue is masked and drawn again (at most `retries` times)."""
import math

import numpy as np
from rdkit import Chem
import torch

from ..data.dataset import pack, to_device
from ..tokenizer.tokenizer import S_UNKNOWN
from .grammar_mask import TokenGrammar, sequence_ok, slot_ok


class Sampler:
    def __init__(self, model, tok, device, seed=0):
        self.model, self.tok, self.device = model.eval(), tok, device
        self.grammar = TokenGrammar(tok)
        self.rng = np.random.default_rng(seed)
        self.stats = {"blocks": 0, "redrawn": 0}

    # -- canvases ---------------------------------------------------------------------------------------------------
    def block(self, k=8, prefix="", suffix=""):
        """<m> prefix <mask>*k suffix </m>"""
        t = self.tok
        return [t.open, *t.encode_chem(prefix), *[t.mask] * k, *t.encode_chem(suffix), t.close]

    def cyclic_canvas(self, n, k=8, open_share=1.0):
        """Head-to-tail ring: <N_H>, <m>N%91 ...</m>, middle positions, <m>... )C(=O)%91</m>, <C_NONE>."""
        t = self.tok
        middle = [self.block(k) if self.rng.random() < open_share else [t.mask] for _ in range(n - 2)]
        return [[t.id["<N_H>"]], self.block(k, "N%91"), *middle, self.block(k - 1, "", ")C(=O)%91"), [t.id["<C_NONE>"]]]

    def redesign_canvas(self, slots, sites, k=8):
        """Keep a peptide and open residue positions `sites` (1-based) for any natural or non-natural residue."""
        ids = self.tok.slot_tokens(slots)
        for s in sites:
            ids[s] = self.block(k)
        return ids

    # -- network ----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _logits(self, canvases):
        rows = []
        for slots in canvases:
            x, r, l, s = self.tok.assemble(slots)
            at = 1
            for i, t in enumerate(slots):
                inner = t if len(t) == 1 else t[1:-1]
                if all(v == self.tok.mask for v in inner):
                    s[at:at + len(t)] = S_UNKNOWN
                at += len(t)
            rows.append((x, r, l, s, np.zeros(len(x), np.int64), len(slots)))
        b = to_device(pack(rows, self.tok), self.device)
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            h = self.model.encode(b)
            out = self.model.lm_head(h)
        out = out.float().cpu().numpy()
        cu = b["cu_seqlens"].cpu().numpy()
        return [out[cu[i]:cu[i + 1]] for i in range(len(rows))]

    def _draw(self, logits, ok, temperature):
        z = np.where(ok, logits, -np.inf) / max(temperature, 1e-4)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        i = int(self.rng.choice(len(p), p=p))
        return i, p[i]

    def _region(self, slots, i):
        """Vocabulary allowed at a masked position of slot i before any grammar is applied."""
        g, t = self.grammar, self.tok
        if len(slots[i]) == 1:
            ok = np.zeros(len(t.tokens), bool)
            caps = t.n_cap if i == 0 else t.c_cap if i == len(slots) - 1 else None
            if caps is None:
                return g.residues
            ok[list(caps.values())] = True
            return ok
        ok = g.chem.copy()
        ok[t.noop] = True
        return ok

    # -- decoding ---------------------------------------------------------------------------------------------------
    def generate(self, canvases, steps=16, reveal=0.5, temperature=0.8, retries=12):
        """Fill every <mask>; returns lists of slot strings (None where no valid molecule was found)."""
        t = self.tok
        work = [[list(s) for s in c] for c in canvases]
        holes = [[(i, k) for i, s in enumerate(c) for k, v in enumerate(s) if v == t.mask] for c in work]
        original = [[list(s) for s in c] for c in canvases]
        # Phase 1: confidence-guided unmasking of a share of the holes.
        for step in range(steps):
            logits = self._logits(work)
            for c, h, z in zip(work, holes, logits):
                left = [(i, k) for i, k in h if c[i][k] == t.mask]
                target = round(len(h) * (1 - reveal * (1 - math.cos(math.pi / 2 * (step + 1) / steps))))
                n = len(left) - target
                if n <= 0:
                    continue
                start = np.cumsum([1, *map(len, c)])
                drawn = []
                for i, k in left:
                    v, p = self._draw(z[start[i] + k], self._region(c, i), temperature)
                    drawn.append((p, i, k, v))
                for p, i, k, v in sorted(drawn, reverse=True)[:n]:
                    c[i][k] = v
        # Phase 2: left-to-right completion of every opened slot under the grammar.
        n_slots = max(map(len, work))
        for i in range(n_slots):
            todo = [j for j, c in enumerate(work) if i < len(c) and any(a == i for a, _ in holes[j])]
            if todo:
                self._finish_slot(work, original, todo, i, temperature, retries)
        out = []
        for c in work:
            slots = None
            if all(s is not None for s in c):
                slots = ["".join(t.text[v] for v in s) for s in c]
                mol = Chem.MolFromSmiles("".join(slots)) if sequence_ok(slots) else None
                slots = slots if mol is not None and "." not in "".join(slots) else None
            out.append(slots)
        return out

    def _finish_slot(self, work, original, todo, i, temperature, retries):
        t, g = self.tok, self.grammar
        for attempt in range(retries + 1):
            if not todo:
                return
            if attempt:                                  # redraw the whole slot from its canvas
                for j in todo:
                    work[j][i] = list(original[j][i])
                self.stats["redrawn"] += len(todo)
            self.stats["blocks"] += len(todo)
            dead = set()
            for k in range(max(len(work[j][i]) for j in todo)):
                live = [j for j in todo if j not in dead and k < len(work[j][i]) and original[j][i][k] == t.mask]
                if not live:
                    continue
                logits = self._logits([work[j] for j in live])
                for j, z in zip(live, logits):
                    c = work[j]
                    s, at = c[i], 1 + sum(map(len, c[:i])) + k
                    if len(s) == 1:
                        if s[0] == t.mask:
                            s[0], _ = self._draw(z[at], self._region(c, i), temperature)
                        continue
                    # Fixed tokens to the right (e.g. ")C(=O)" "%91") take part in the balance.
                    right = [v for v, o in zip(s[k + 1:-1], original[j][i][k + 1:-1]) if o != t.mask]
                    left = sum(o == t.mask for o in original[j][i][k + 1:-1])
                    ok = self._allowed(s[1:k], left, right) & self._region(c, i)
                    ok &= ~g.bridge                      # new bridges are placed by the canvas, never sampled
                    if s[k] != t.mask and ok[s[k]] and attempt == 0:
                        continue                         # the phase-1 token fits the grammar
                    if not ok.any():
                        dead.add(j)
                        continue
                    s[k], _ = self._draw(z[at], ok, temperature)
            todo = [j for j in todo if j in dead or not self._slot_valid(work[j], i)]
        # Slots still invalid here stay as they are; generate() then reports the molecule as invalid.

    def _allowed(self, prefix, free, right):
        g, t = self.grammar, self.tok
        if not right:
            return g.allowed(np.asarray(prefix, int), free)
        # Balance against the fixed right part: it must close exactly what the prefix leaves open.
        rp = np.asarray(right, int)
        need_depth = -int(g.net[rp].sum())
        need_rings = np.logical_xor.reduce(g.rings[rp], axis=0)
        p = np.asarray(prefix, int)
        depth = int(g.net[p].sum()) if len(p) else 0
        rings = np.logical_xor.reduce(g.rings[p], axis=0) if len(p) else np.zeros(10, bool)
        ok = g.chem & (depth + g.low >= 0)
        after = np.abs(depth + g.net - need_depth) + ((rings[None] ^ g.rings) ^ need_rings[None]).sum(1)
        ok &= after <= free
        done = depth == need_depth and (rings == need_rings).all() and len(p) > 0
        ok[t.noop] = done
        if len(p) and p[-1] == t.noop:
            ok[:] = False
            ok[t.noop] = True
        return ok

    def _slot_valid(self, c, i):
        t = self.tok
        s = c[i]
        if t.mask in s:
            return False
        if len(s) == 1:
            return True
        if not self.grammar.complete([v for v in s[1:-1] if not self.grammar.bridge[v]]):
            return False
        return slot_ok("".join(t.text[v] for v in s), residue=0 < i < len(c) - 1)
