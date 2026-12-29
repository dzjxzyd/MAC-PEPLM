import numpy as np
import pytest
from rdkit import Chem

from mac_peplm.chem.canonical_monomers import AA_ORDER, AA_SMILES
from mac_peplm.chem.decomposition import decompose
from mac_peplm.tokenizer.dynamic_unzip import augment, canvas, closure_mark, cyclic_shift
from mac_peplm.tokenizer.vocab import TIER2, base_symbols
from test_roundtrip_invariance import CASES


def can(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def test_size_and_ranges(tok):
    assert len(set(tok.tokens)) == 512
    assert tok.tokens[:8] == ["<pad>", "<bos>", "<eos>", "<mask>", "<sep>", "<noop>", "<m>", "</m>"]
    assert tok.id["%91"] == 8 and tok.id["%99"] == 16 and tok.id["<G>"] == 17 and tok.id["<H>"] == 36 and tok.id["<C_NONE>"] == 41
    assert tok.id["[C@@H]"] == 42 and tok.id["."] == 97 and tok.id["N[C@@H]("] == 98


def test_closure_over_the_element_set():
    known = set(TIER2)
    for s in ("[SeH]", "[Se]", "[Si](C)(C)C", "B(O)O", "[13C]", "c1cc[se]c1", "[P@@](=O)(O)", "[nH+]", "[N-]=[N+]=N", "[BH3-]", "C#CBr", "[C-2]", "FC(Cl)I"):
        assert set(base_symbols(s)) <= known, s


@pytest.mark.parametrize("name", CASES)
def test_encode_decode(tok, name):
    d = decompose(CASES[name][0])
    rng = np.random.default_rng(0)
    for k in range(20):
        slots = augment(d.slots, rng)
        unzip = rng.random(len(slots)) < 0.5
        ids = tok.slot_tokens(slots, unzip=unzip, dropout=0.2 if k else 0.0, rng=rng)
        x, r, l, s = tok.assemble(canvas(ids, tok, rng))
        text, = tok.decode(x)
        assert can(text) == d.smiles
        assert tok.decode_slots(x, r) == slots
        assert (np.diff(r) >= 0).all() and r[-1] == len(slots) + 1


def test_templates_give_three_parts(tok):
    for a in AA_ORDER:
        if a not in "GP":
            t = [tok.tokens[i] for i in tok.encode_chem(AA_SMILES[a].replace("@@", "@", 1))]
            assert t[0] == "N[C@H](" and t[-1] == ")C(=O)", (a, t)


def test_budget_of_a_30mer_with_three_modifications(tok):
    core = [AA_SMILES[a] for a in "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"]
    core[0] = "N%91[C@@H](C)C(=O)"
    core[12], core[-1] = "N(C)[C@@H](Cc1ccccc1)C(=O)", "N[C@@H](CC(C)C)C(=O)%91"
    x, *_ = tok.encode(["", *core, ""])
    assert len(x) <= 50, len(x)


def test_every_ring_opening_is_equivalent(tok):
    d = decompose(CASES["head_to_tail"][0])
    assert closure_mark(d.slots) == "%91"
    assert {can("".join(cyclic_shift(d.slots, k))) for k in range(4)} == {d.smiles}


def test_complex_gap(tok):
    pep, prot = decompose("NCC(=O)NCC(=O)NCC(=O)O").slots, ["", *(AA_SMILES[a] for a in "ACDEF"), "O"]
    x, r, l, s = tok.encode_complex([pep, prot])
    at = int(np.flatnonzero(x == tok.sep)[0])
    assert r[at + 1] - r[at] == 65 and len(tok.decode(x)) == 2
