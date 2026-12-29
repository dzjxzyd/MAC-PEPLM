"""Rule-based virtual modified / macrocyclic peptides (spec 6, stage 2a). Emits slot lists; every product is re-decomposed by the
caller, so spelling and stereochemistry follow the same writer as real molecules."""
from .canonical_monomers import AA_SMILES

D_AA = {a: s.replace("@@", "\0").replace("@", "@@").replace("\0", "@") for a, s in AA_SMILES.items() if a != "G"}
N_METHYL = {a: s.replace("N", "N(C)", 1) for a, s in AA_SMILES.items() if a != "P"}
N_METHYL_D = {a: s.replace("N", "N(C)", 1) for a, s in D_AA.items() if a != "P"}
PEPTOID = [f"N({r})CC(=O)" for r in ("CCc1ccccc1", "Cc1ccccc1", "CC(C)C", "CCCCN", "CCC(=O)O", "CC(=O)O", "CCO", "CCOC", "[C@@H](C)c1ccccc1",
           "[C@H](C)c1ccccc1", "Cc1ccc(OC)cc1", "CCc1c[nH]c2ccccc12", "CCCNC(=N)N", "C1CCCCC1", "CC1CCCCC1", "Cc1ccc(Cl)cc1", "CCC", "CCCC")]
SPECIAL = ["NC(C)(C)C(=O)", "N[C@@H](CCCC)C(=O)", "N[C@@H](CCC)C(=O)", "N[C@@H](CCCN)C(=O)", "N[C@@H](CCN)C(=O)", "N[C@@H](CCCNC(=O)N)C(=O)",
           "N[C@@H](COP(=O)(O)O)C(=O)", "N[C@@H]([C@H](OP(=O)(O)O)C)C(=O)", "N[C@@H](Cc1ccc(OP(=O)(O)O)cc1)C(=O)", "N[C@@H](CCCCNC(=O)C)C(=O)",
           "N[C@@H](CCCCNC)C(=O)", "N[C@@H](CCCCN(C)C)C(=O)", "N[C@@H](CCCC[N+](C)(C)C)C(=O)", "N[C@@H](Cc1ccc2ccccc2c1)C(=O)",
           "N[C@@H](Cc1cccc2ccccc12)C(=O)", "N[C@@H](CC1CCCCC1)C(=O)", "N[C@@H](C1CCCCC1)C(=O)", "N[C@@H](C(C)(C)C)C(=O)", "N[C@@H](Cc1ccc(F)cc1)C(=O)",
           "N[C@@H](Cc1ccc(Cl)cc1)C(=O)", "N[C@@H](Cc1ccc(OC)cc1)C(=O)", "N[C@@H](Cc1cccnc1)C(=O)", "N[C@@H](c1ccccc1)C(=O)", "NCCC(=O)", "NCCCC(=O)",
           "N[C@@H](Cc1ccc(-c2ccccc2)cc1)C(=O)", "N1C[C@H](O)C[C@H]1C(=O)", "N1CC[C@H]1C(=O)", "N1CCCC[C@H]1C(=O)", "N1Cc2ccccc2C[C@H]1C(=O)",
           "NC1(CCCC1)C(=O)", "NC1(CCCCC1)C(=O)", "N[C@@](C)(Cc1ccccc1)C(=O)", "O[C@@H](C)C(=O)", "O[C@@H](C(C)C)C(=O)", "O[C@@H](CC(C)C)C(=O)",
           "O[C@@H](Cc1ccccc1)C(=O)", "OCC(=O)", "N[C@@H](CC(C)C)CC(=O)", "N[C@@H](Cc1ccccc1)CC(=O)", "N[C@@H](CS(=O)(=O)O)C(=O)"]
ACYL = ["C" * n + "C(=O)" for n in (5, 7, 9, 11, 13, 15, 17)] + [f"OC(=O){'C' * n}C(=O)" for n in (14, 16, 18)]
PEG = ["C(=O)COCCOCCN", "C(=O)COCCOCCNC(=O)COCCOCCN", "C(=O)CCOCCOCCN", "C(=O)CC[C@@H](C(=O)O)N"]
N_CAPS = ["CC(=O)", "CC(=O)", "CC(=O)", "C(=O)", "CCC(=O)", "c1ccccc1C(=O)", "CC(C)(C)OC(=O)", "CC(C)CC(=O)", "NCC(C)(C)C(=O)", *ACYL]
C_CAPS = ["N", "N", "N", "NC", "NCC", "OC", "N1CCCC1", "NCc1ccccc1"]


def lipidated_lysine(rng):
    """Lys (N-epsilon) - optional gammaGlu/PEG spacer - fatty acid or diacid."""
    spacer = "" if rng.random() < 0.5 else PEG[rng.integers(len(PEG))]
    tail = [a for a in ACYL if len(a) > 12][rng.integers(6)]
    return f"N[C@@H](CCCCN{spacer}{_reverse_acyl(tail)})C(=O)"


def _reverse_acyl(acyl):
    """CC..C(=O) written from the carbonyl outwards."""
    if acyl.startswith("OC(=O)"):
        return "C(=O)" + acyl[len("OC(=O)"):-len("C(=O)")] + "C(=O)O"
    return "C(=O)" + acyl[:-len("C(=O)")]


CYS = ["N[C@@H](CS%{m})C(=O)"] * 5 + ["N[C@H](CS%{m})C(=O)", "N[C@@H](CCS%{m})C(=O)", "N[C@@H](C(C)(C)S%{m})C(=O)"]
AMINE = ["N[C@@H](CCCCN%{m})C(=O)"] * 3 + ["N[C@@H](CCCN%{m})C(=O)", "N[C@@H](CCN%{m})C(=O)", "N[C@H](CCCCN%{m})C(=O)"]
ACID = ["N[C@@H](CC(=O)%{m})C(=O)", "N[C@@H](CCC(=O)%{m})C(=O)"]


class Synthesiser:
    TOPOLOGY = (("linear", .33), ("disulfide", .17), ("head_to_tail", .20), ("lactam", .10), ("staple", .08), ("thioether", .07), ("bicyclic", .05))

    def __init__(self, monomers, weights, rng):
        """monomers: residue strings without bridge marks taken from real molecules, sampled with the given weights."""
        self.monomers, self.rng = monomers, rng
        self.p = weights / weights.sum()
        self.pool = iter(())

    def _library(self):
        try:
            return self.monomers[next(self.pool)]
        except StopIteration:
            self.pool = iter(self.rng.choice(len(self.monomers), 4096, p=self.p))
            return self._library()

    def modify(self, aa):
        r = self.rng.random()
        pick = self.rng.integers
        if r < .25 and aa in D_AA:
            return D_AA[aa]
        if r < .42 and aa in N_METHYL:
            return N_METHYL_D[aa] if aa in N_METHYL_D and self.rng.random() < .2 else N_METHYL[aa]
        if r < .50:
            return PEPTOID[pick(len(PEPTOID))]
        if r < .65:
            return SPECIAL[pick(len(SPECIAL))]
        if r < .69 and aa == "K":
            return lipidated_lysine(self.rng)
        return self._library()

    def make(self, seq):
        rng = self.rng
        n = len(seq)
        kind = rng.choice([k for k, _ in self.TOPOLOGY], p=[w for _, w in self.TOPOLOGY])
        core = [AA_SMILES[a] for a in seq]
        share = rng.beta(1.3, 4)
        count = max(1 if kind == "linear" else 0, int(rng.binomial(n, share)))
        for i in rng.permutation(n)[:count]:
            core[i] = self.modify(seq[i])
        if share > .55 and rng.random() < .15:                                    # a share of all-peptoid / all-D chains
            core = [PEPTOID[rng.integers(len(PEPTOID))] for _ in core] if rng.random() < .5 else [D_AA.get(a, AA_SMILES[a]) for a in seq]
        n_cap = N_CAPS[rng.integers(len(N_CAPS))] if rng.random() < .45 else ""
        c_cap = C_CAPS[rng.integers(len(C_CAPS))] if rng.random() < .5 else "O"

        def pick(options, mark):
            return options[rng.integers(len(options))].replace("{m}", str(mark))

        def pair(low, high=None):
            gap = int(rng.integers(low, min(high or n - 1, n - 1) + 1))
            i = int(rng.integers(0, n - gap))
            return i, i + gap
        if kind in ("disulfide", "bicyclic"):
            i, j = pair(3 if n > 4 else 2)
            core[i], core[j] = pick(CYS, 91), pick(CYS, 91)
            if kind == "bicyclic":
                free = [k for k in range(n) if k not in (i, j)]
                a, b = sorted(rng.choice(free, 2, replace=False))
                if b - a < 2:
                    return None
                core[a], core[b] = (pick(CYS, 92), pick(CYS, 92)) if rng.random() < .6 else (pick(AMINE, 92), pick(ACID, 92))
        elif kind == "lactam":
            i, j = pair(3, 8)
            a, b = pick(AMINE, 91), pick(ACID, 91)
            core[i], core[j] = (a, b) if rng.random() < .5 else (b, a)
        elif kind == "staple":
            if n < 6:
                return None
            gap = 7 if n >= 9 and rng.random() < .35 else 4
            i = int(rng.integers(0, n - gap))
            trans = "\\" if rng.random() < .5 else "/"
            left, right = ("N[C@](C)(CCCCCC/C=%91)C(=O)", 3) if gap == 7 else ("N[C@@](C)(CCC/C=%91)C(=O)", 3)
            core[i], core[i + gap] = left, f"N[C@@](C)({'C' * right}{trans}C%91)C(=O)"
        elif kind == "thioether":
            j = int(rng.integers(min(3, n - 1), n))
            n_cap, core[j] = "C%91C(=O)", pick(CYS, 91)
        elif kind == "head_to_tail":
            core[0] = core[0][0] + "%91" + core[0][1:]
            core[-1] += "%91"
            n_cap = c_cap = ""
        return [n_cap, *core, c_cap]


def random_length(rng, low=5, high=32):
    return int(min(high, max(low, round(rng.lognormal(2.45, .42)))))
