"""Exact MAC-SMILES strings of the 20 natural L-residues and the 5 standard end caps (spec 2.2)."""
from rdkit import Chem

AA_ORDER = "GAVLIPFYWSTCMNQDEKRH"          # order of the macro tokens <G>..<H>
AA_SMILES = {
    "G": "NCC(=O)", "A": "N[C@@H](C)C(=O)", "V": "N[C@@H](C(C)C)C(=O)", "L": "N[C@@H](CC(C)C)C(=O)",
    "I": "N[C@@H]([C@@H](C)CC)C(=O)", "P": "N1CCC[C@H]1C(=O)", "F": "N[C@@H](Cc1ccccc1)C(=O)",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)", "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)", "S": "N[C@@H](CO)C(=O)",
    "T": "N[C@@H]([C@H](O)C)C(=O)", "C": "N[C@@H](CS)C(=O)", "M": "N[C@@H](CCSC)C(=O)",
    "N": "N[C@@H](CC(=O)N)C(=O)", "Q": "N[C@@H](CCC(=O)N)C(=O)", "D": "N[C@@H](CC(=O)O)C(=O)",
    "E": "N[C@@H](CCC(=O)O)C(=O)", "K": "N[C@@H](CCCCN)C(=O)", "R": "N[C@@H](CCCNC(=N)N)C(=O)",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)",
}
N_CAPS = {"<N_H>": "", "<N_Ac>": "CC(=O)"}
C_CAPS = {"<C_OH>": "O", "<C_NH2>": "N", "<C_NONE>": ""}
STRING_TO_AA = {v: k for k, v in AA_SMILES.items()}
CIP = {**{a: ["S"] for a in AA_ORDER}, "G": [], "C": ["R"], "I": ["S", "S"], "T": ["S", "R"]}


def verify_table():
    """CIP labels and identity with RDKit's own residue templates; raises on any mismatch."""
    for aa, smi in AA_SMILES.items():
        mol = Chem.MolFromSmiles(smi + "O")
        if Chem.MolToSmiles(mol) != Chem.MolToSmiles(Chem.MolFromSequence(aa)):
            raise AssertionError(f"{aa}: differs from the RDKit residue template")
        labels = [c for _, c in Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)]
        if labels != CIP[aa]:
            raise AssertionError(f"{aa}: CIP {labels} != {CIP[aa]}")


verify_table()
