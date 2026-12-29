"""32 whole-molecule RDKit descriptors for the auxiliary regression head (spec 5.3).

Modified peptides are computed with RDKit. For natural linear peptides most descriptors are exact sums over residues and chain
ends, so they are evaluated from residue counts with coefficients fitted on RDKit values; descriptors for which that sum is not
exact are masked (NaN) for natural peptides instead of being approximated."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, GraphDescriptors, MolSurf, rdMolDescriptors as rd

from .canonical_monomers import AA_ORDER, AA_SMILES

MAX_GRAPH_ATOMS = 250                                    # BalabanJ / BertzCT cost grows fast with size; masked above this


def _macro(mol):
    big = [len(r) for r in Chem.GetSymmSSSR(mol) if len(r) >= 9]
    return max(big, default=0), len(big)


FUNCTIONS = {
    "MolWt": Descriptors.MolWt, "HeavyAtomCount": lambda m: m.GetNumHeavyAtoms(), "NumValenceElectrons": Descriptors.NumValenceElectrons,
    "MolLogP": Crippen.MolLogP, "MolMR": Crippen.MolMR, "TPSA": rd.CalcTPSA, "LabuteASA": MolSurf.LabuteASA,
    "NumHDonors": rd.CalcNumHBD, "NumHAcceptors": rd.CalcNumHBA, "NHOHCount": rd.CalcNumLipinskiHBD, "NOCount": rd.CalcNumLipinskiHBA,
    "NumHeteroatoms": rd.CalcNumHeteroatoms, "NumRotatableBonds": rd.CalcNumRotatableBonds, "NumAmideBonds": rd.CalcNumAmideBonds,
    "CSP3Count": lambda m: sum(a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3 for a in m.GetAtoms()),
    "CarbonCount": lambda m: sum(a.GetAtomicNum() == 6 for a in m.GetAtoms()),
    "FractionCSP3": rd.CalcFractionCSP3, "RingCount": rd.CalcNumRings, "NumAromaticRings": rd.CalcNumAromaticRings,
    "NumAliphaticRings": rd.CalcNumAliphaticRings, "NumSaturatedRings": rd.CalcNumSaturatedRings,
    "NumAromaticHeterocycles": rd.CalcNumAromaticHeterocycles, "NumAliphaticHeterocycles": rd.CalcNumAliphaticHeterocycles,
    "NumStereocentres": lambda m: len(Chem.FindMolChiralCenters(m, useLegacyImplementation=True)),
    "HallKierAlpha": rd.CalcHallKierAlpha, "Chi0v": rd.CalcChi0v, "Chi1v": rd.CalcChi1v,
    "FormalCharge": Chem.GetFormalCharge, "MacrocycleSize": lambda m: _macro(m)[0], "MacrocycleCount": lambda m: _macro(m)[1],
    "BalabanJ": GraphDescriptors.BalabanJ, "BertzCT": GraphDescriptors.BertzCT,
}
NAMES = tuple(FUNCTIONS)
SLOW = {"BalabanJ", "BertzCT"}
SIGNED = {"MolLogP", "FractionCSP3", "HallKierAlpha", "FormalCharge", "BalabanJ"}      # no log1p for these
assert len(NAMES) == 32


def descriptors(mol):
    big = mol.GetNumHeavyAtoms() > MAX_GRAPH_ATOMS
    return np.array([np.nan if big and n in SLOW else f(mol) for n, f in FUNCTIONS.items()], np.float64)


def transform(x):
    """Extensive non-negative descriptors go to log1p so that 5-mers and 128-mers share one scale."""
    x = np.array(x, np.float64)
    for j, n in enumerate(NAMES):
        if n not in SIGNED:
            x[..., j] = np.log1p(np.maximum(x[..., j], 0))
        elif n == "MolLogP":
            x[..., j] = np.arcsinh(x[..., j])
    return x


def features(codes):
    """Residue counts, first residue, last residue, constant."""
    f = np.zeros(61)
    f[:20] = np.bincount(codes, minlength=20)
    f[20 + codes[0]] = f[40 + codes[-1]] = f[60] = 1
    return f


def fit_additive(n_fit=700, n_check=300, seed=0, tolerance=1e-3):
    """Coefficient matrix (61, 32); columns that are not exactly additive are NaN. Returns (matrix, report)."""
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(0, 20, rng.integers(3, 14)) for _ in range(n_fit + n_check)]
    mols = [Chem.MolFromSmiles("".join(AA_SMILES[AA_ORDER[c]] for c in s) + "O") for s in seqs]
    F, Y = np.stack([features(s) for s in seqs]), np.stack([descriptors(m) for m in mols])
    W = np.linalg.lstsq(F[:n_fit], Y[:n_fit], rcond=None)[0]
    error = np.abs(F[n_fit:] @ W - Y[n_fit:]).max(0)
    exact = error < tolerance
    W[:, ~exact] = np.nan
    return W, {n: float(e) for n, e in zip(NAMES, error)}


def natural_descriptors(codes, W):
    y = features(codes) @ W
    c3, c = y[NAMES.index("CSP3Count")], y[NAMES.index("CarbonCount")]
    y[NAMES.index("FractionCSP3")] = c3 / c
    y[NAMES.index("FormalCharge")] = y[NAMES.index("MacrocycleSize")] = y[NAMES.index("MacrocycleCount")] = 0
    return y
