"""Salt stripping, neutralisation, isotope removal, element filter and two side-chain tautomer conventions."""
import re

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}
_LARGEST = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGE = rdMolStandardize.Uncharger(canonicalOrder=True)
_ARG = Chem.MolFromSmarts("[CX4][NX2;H0]=[CX3]([NX3;H2])[NX3;H2]")             # ...CN=C(N)N   -> ...CNC(=N)N
_HIS = Chem.MolFromSmarts("[CX4;H2]c1[cH]n[cH][nH]1")                          # ...Cc1cnc[nH]1 -> ...Cc1c[nH]cn1


class StandardizeError(ValueError):
    pass


def _tautomers(mol):
    arg, his = mol.GetSubstructMatches(_ARG), mol.GetSubstructMatches(_HIS)
    if not arg and not his:
        return mol
    rw = Chem.RWMol(mol)
    done = set()
    for _, n, c, n1, _n2 in arg:
        if c in done:
            continue
        done.add(c)
        rw.GetBondBetweenAtoms(n, c).SetBondType(Chem.BondType.SINGLE)
        rw.GetBondBetweenAtoms(n, c).SetStereo(Chem.BondStereo.STEREONONE)
        rw.GetBondBetweenAtoms(c, n1).SetBondType(Chem.BondType.DOUBLE)
        for i in (n, n1):
            rw.GetAtomWithIdx(i).SetNoImplicit(False)
            rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
    for _, _c, _cd, ne, _ce, nd in his:
        rw.GetAtomWithIdx(nd).SetNumExplicitHs(0)
        rw.GetAtomWithIdx(nd).SetNoImplicit(False)
        rw.GetAtomWithIdx(ne).SetNumExplicitHs(1)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def canonical(mol):
    """Fixed point of RDKit canonical isomeric SMILES (one extra parse removes perception artefacts)."""
    smi = Chem.MolToSmiles(mol)
    again = Chem.MolFromSmiles(smi)
    if again is None:
        raise StandardizeError("canonical SMILES does not re-parse")
    return Chem.MolToSmiles(again)


def standardize(smiles):
    """Return the standardised molecule, re-parsed from its canonical SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise StandardizeError("unparsable SMILES")
    if "." in smiles:
        mol = _LARGEST.choose(mol)
    if re.search(r"\[\d+", smiles):
        for a in mol.GetAtoms():
            a.SetIsotope(0)
        mol = Chem.RemoveHs(mol)
    if "+" in smiles or "-]" in smiles or re.search(r"-\d*\]", smiles):
        mol = _UNCHARGE.uncharge(mol)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
        if a.GetSymbol() not in ELEMENTS:
            raise StandardizeError(f"element {a.GetSymbol()}")
        if a.GetNumRadicalElectrons():
            raise StandardizeError("radical")
    out = Chem.MolFromSmiles(canonical(_tautomers(mol)))
    if out is None:
        raise StandardizeError("standardised molecule does not re-parse")
    return out
