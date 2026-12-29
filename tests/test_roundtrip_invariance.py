"""Golden invariant on the eight hard topologies of milestone 1 plus special end groups."""
import re

import pytest
from rdkit import Chem

from mac_peplm.chem.canonical_monomers import AA_ORDER, AA_SMILES, verify_table
from mac_peplm.chem.decomposition import decompose
from mac_peplm.chem.standardize import canonical, standardize
from mac_peplm.chem.synth_augment import D_AA

CYCLOSPORIN = ("CC[C@H]1C(=O)N(CC(=O)N([C@H](C(=O)N[C@H](C(=O)N([C@H](C(=O)N[C@H](C(=O)N[C@@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H](C(=O)N([C@H]"
               "(C(=O)N1)[C@@H]([C@H](C)C/C=C/C)O)C)C(C)C)C)CC(C)C)C)CC(C)C)C)C)C)CC(C)C)C)C(C)C)CC(C)C)C)C")
SEMAGLUTIDE = "".join(["", AA_SMILES["H"], "NC(C)(C)C(=O)", *(AA_SMILES[a] for a in "EGTFTSDVSSYLEGQAA"),
                       "N[C@@H](CCCCNC(=O)COCCOCCNC(=O)COCCOCCNC(=O)CC[C@@H](C(=O)O)NC(=O)CCCCCCCCCCCCCCCCC(=O)O)C(=O)",
                       *(AA_SMILES[a] for a in "EFIAWLVRGRG"), "O"])
CASES = {
    "natural": ("".join(AA_SMILES[a] for a in AA_ORDER) + "O", 20, 0),
    "retro_inverso": ("CC(=O)" + "".join(D_AA[a] for a in "TVLKFWYPRI") + "N", 10, 0),
    "cyclosporin": (CYCLOSPORIN, 11, 1),
    "peptoid": ("CC(=O)N(CCc1ccccc1)CC(=O)N(CC(C)C)CC(=O)N([C@@H](C)c1ccccc1)CC(=O)N(CCCCN)CC(=O)N", 4, 0),
    "bicyclic_disulfide": ("N[C@@H](CS%91)C(=O)N[C@@H](CS%92)C(=O)NCC(=O)N[C@@H](C)C(=O)N[C@@H](CS%91)C(=O)N[C@@H](CO)C(=O)N[C@@H](CS%92)C(=O)N", 7, 2),
    "rcm_staple_cis": ("CC(=O)N[C@@]1(C)CCC/C=C\\CCC[C@@](C)(C(=O)N)NC(=O)[C@H](C)NC(=O)CNC(=O)[C@H](C)NC1=O", 5, 1),
    "rcm_staple_trans": ("CC(=O)N[C@@]1(C)CCC/C=C/CCC[C@@](C)(C(=O)N)NC(=O)[C@H](C)NC(=O)CNC(=O)[C@H](C)NC1=O", 5, 1),
    "head_to_tail": ("C[C@@H]1NC(=O)[C@H](C)NC(=O)[C@H](CC(C)C)N(C)C(=O)[C@@H]2CCCN2C1=O", 4, 1),
    "semaglutide": (SEMAGLUTIDE, 31, 0),
    "lariat_ester": ("C[C@H]1OC(=O)[C@H](CC(C)C)NC(=O)CNC(=O)[C@@H]1NC(=O)[C@H](C)NC(=O)CCCCCCC", 4, 1),
    "thioether": ("O=C1CSC[C@@H](C(N)=O)NC(=O)CNC(=O)[C@H](Cc2ccc(O)cc2)N1", 3, 1),
    "vinyl_sulfone_end": ("CC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CCSC)C(=O)/C=C/S(=O)(=O)c1ccccc1", 3, 0),
}


def test_table():
    verify_table()


@pytest.mark.parametrize("name", CASES)
def test_round_trip(name):
    smiles, residues, bridges = CASES[name]
    d = decompose(smiles)                                # asserts the canonical isomeric SMILES internally
    assert canonical(Chem.MolFromSmiles("".join(d.slots))) == canonical(standardize(smiles))
    assert len(d.slots) - 2 == residues and d.bridges == bridges
    for s in d.slots[1:-1]:
        assert re.match(r"[NOS]", s) and re.search(r"C\(=O\)(%9[1-9])*$", s), s


def test_mirror_images_differ():
    l, r = decompose("C[C@H](N)C(=O)N[C@@H](C)C(=O)NCC(=O)O"), decompose("C[C@@H](N)C(=O)N[C@@H](C)C(=O)NCC(=O)O")
    assert l.slots[1] != r.slots[1] and l.slots[2] == r.slots[2]


def test_semaglutide_backbone_keeps_the_lipid_in_one_slot():
    d = decompose(SEMAGLUTIDE)
    assert len(d.slots[20]) > 80 and d.slots[1] == AA_SMILES["H"] and d.slots[-1] == "O"


def test_ring_start_is_independent_of_input_order():
    smi = CASES["head_to_tail"][0]
    mol = Chem.MolFromSmiles(smi)
    assert len({tuple(decompose(Chem.MolToSmiles(mol, rootedAtAtom=i, canonical=False)).slots) for i in range(mol.GetNumAtoms())}) == 1
