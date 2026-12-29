"""Paths, downstream test-set exclusion and small sequence helpers shared by the build scripts."""
import os
from pathlib import Path
import re

import pandas as pd

from ..chem.canonical_monomers import AA_ORDER, AA_SMILES, STRING_TO_AA
from ..chem.decomposition import FAILURES
from ..chem.standardize import canonical, standardize

# Defaults are the Sonic paths; hpc/run_local.sh points them to an unpacked bundle on any other machine.
SCRATCH = Path(os.environ.get("MAC_SCRATCH", "/scratch/duz/PepScale"))
OLD_PROJECT = Path(os.environ.get("MAC_OLD", "/home/people/duz/project/peptide-llm"))
RESULTS = Path(os.environ.get("MAC_RESULTS", "/home/people/duz/project/PepScale/results"))
RAW, BUILT = SCRATCH / "data/raw", Path(os.environ.get("MAC_BUILT", SCRATCH / "data/built"))
OLD = OLD_PROJECT / "BILN-SMILES-BERT/data_bsmi"
DOWNSTREAM = OLD / "downstream"
AA_SET = set(AA_ORDER)


def helm_sequence(helm):
    """One-letter sequence of an unmodified linear HELM string, else None."""
    m = re.fullmatch(r"PEPTIDE1\{([A-Z](?:\.[A-Z])*)\}\$\$\$\$(?:V2\.0)?", str(helm))
    seq = m.group(1).replace(".", "") if m else None
    return seq if seq and set(seq) <= AA_SET else None


def slots_sequence(slots):
    """One-letter sequence of a slot list with free ends, else None."""
    if slots[0] or slots[-1] != "O":
        return None
    aa = [STRING_TO_AA.get(s) for s in slots[1:-1]]
    return None if None in aa else "".join(aa)


def sequence_slots(seq, n_cap="", c_cap="O"):
    return [n_cap, *(AA_SMILES[a] for a in seq), c_cap]


def test_smiles_raw():
    """Whole-molecule SMILES of every downstream test row that has one."""
    out = set()
    for f in sorted(DOWNSTREAM.glob("*_test.csv")):
        cols = pd.read_csv(f, nrows=0).columns
        col = "SMILES" if "SMILES" in cols else "canonical_smiles" if "canonical_smiles" in cols else None
        if col:
            out |= set(pd.read_csv(f, usecols=[col], low_memory=False)[col].dropna())
    return sorted(out)


def test_sequences_raw():
    out = set()
    for f in sorted(DOWNSTREAM.glob("propedia*_test.csv")):
        out |= {s for s in map(helm_sequence, pd.read_csv(f, usecols=["Peptide_HELM"])["Peptide_HELM"].unique()) if s}
    return out


def standard_key(smiles):
    """Canonical SMILES after standardisation, the identity used for de-duplication; None if it cannot be standardised."""
    try:
        return canonical(standardize(smiles))
    except FAILURES:
        return None
