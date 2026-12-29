"""Chemistry-aware span masking (branch A) and slot/block masking on a <noop> canvas for MDLM (branch B); spec 5.2."""
import numpy as np

from ..tokenizer.tokenizer import S_UNKNOWN
from ..tokenizer.vocab import TEMPLATES

T_MIN = 0.15


class Masker:
    def __init__(self, tok, p_span=0.15, p_whole=0.3, mdlm_modes=(0.5, 0.25, 0.25)):
        """mdlm_modes: probability that an <m> block is masked as a whole slot / by chemistry blocks / token by token.
        The token-level share is an addition to the spec: the sampler reveals single tokens, so training must see such states."""
        self.tok, self.p_span, self.p_whole = tok, p_span, p_whole
        self.modes = np.cumsum(mdlm_modes)
        self.template = {tok.id[t] for t in TEMPLATES}
        self.bridges = set(tok.bridge_ids)
        self.pools = {}
        aa = [tok.aa_id[a] for a in tok.aa_id]
        for i in aa:
            self.pools[i] = np.array(aa)
        for caps in (tok.n_cap, tok.c_cap):
            for i in caps.values():
                self.pools[i] = np.array(sorted(caps.values()))
        for i in tok.bridge_ids:
            self.pools[i] = np.array(tok.bridge_ids)
        for tier in (2, 3):
            ids = np.flatnonzero(tok.tier == tier)
            for i in ids:
                self.pools[int(i)] = ids

    def blocks(self, ids, start):
        """Chemistry units inside one <m> block: bridge marks, backbone templates, and the closed runs between them."""
        units, run = [], []
        for k in range(1, len(ids) - 1):
            i = ids[k]
            if i in self.bridges or i in self.template or i == self.tok.noop:
                if run:
                    units.append(run)
                    run = []
                units.append([start + k])
            else:
                run.append(start + k)
        if run:
            units.append(run)
        return units

    def _units(self, slot_ids, rng, whole, token):
        units, marks, at = [], {}, 1                     # position 0 is <bos>
        for t in slot_ids:
            if len(t) == 1:
                units.append([at])
            else:
                u = rng.random()
                if u < whole:
                    units.append(list(range(at + 1, at + len(t) - 1)))
                elif u < token:
                    units.extend([k] for k in range(at + 1, at + len(t) - 1))
                else:
                    units.extend(self.blocks(t, at))
                for k in range(1, len(t) - 1):
                    if t[k] in self.bridges:
                        marks.setdefault(t[k], []).append(at + k)
            at += len(t)
        return [u for u in units if u], {p: v for v in marks.values() if len(v) == 2 for p in v}

    def _take(self, units, partner, budget, rng):
        """Random units until the budget is met; a chosen bridge mark takes its partner along with probability 1/2."""
        chosen, seen = [], set()
        for j in rng.permutation(len(units)):
            if len(seen) >= budget:
                break
            u = [p for p in units[j] if p not in seen]
            if len(units[j]) == 1 and units[j][0] in partner and rng.random() < 0.5:
                u += [p for p in partner[units[j][0]] if p not in seen and p not in u]
            if u:
                chosen.append(u)
                seen.update(u)
        return chosen

    def span(self, ids, slot_ids, rng):
        """80 % <mask>, 10 % random token of the same tier, 10 % unchanged. Returns (input, labels)."""
        units, partner = self._units(slot_ids, rng, self.p_whole, 0.0)
        budget = max(1, round(self.p_span * sum(map(len, units))))
        out, labels = ids.copy(), np.full(len(ids), -100, np.int64)
        for u in self._take(units, partner, budget, rng):
            labels[u] = ids[u]
            r = rng.random()
            if r < 0.8:
                out[u] = self.tok.mask
            elif r < 0.9:
                for p in u:
                    pool = self.pools.get(int(ids[p]))
                    if pool is not None:
                        out[p] = pool[rng.integers(len(pool))]
        return out, labels

    def diffusion(self, ids, r_idx, s_idx, slot_ids, t, rng):
        """Mask a fraction t; slots whose content is completely masked get the unknown scale state. Returns (input, labels, s)."""
        units, partner = self._units(slot_ids, rng, self.modes[0], self.modes[0] + self.modes[2])
        n = sum(map(len, units))
        budget = min(n, max(1, int(np.floor(t * n + rng.random()))))
        out, labels, s = ids.copy(), np.full(len(ids), -100, np.int64), s_idx.copy()
        for u in self._take(units, partner, budget, rng):
            labels[u] = ids[u]
            out[u] = self.tok.mask
        at = 1
        for t_ids in slot_ids:
            a, b = (at, at + 1) if len(t_ids) == 1 else (at + 1, at + len(t_ids) - 1)
            if b > a and (out[a:b] == self.tok.mask).all():
                s[at:at + len(t_ids)] = S_UNKNOWN
            at += len(t_ids)
        return out, labels, s


def stratified_t(n, rng):
    """t_b = 0.15 + 0.85 * frac(u + b / n)."""
    return T_MIN + (1 - T_MIN) * ((rng.random() + np.arange(n) / n) % 1.0)
