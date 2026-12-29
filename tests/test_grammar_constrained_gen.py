import numpy as np
import torch

from mac_peplm.chem.decomposition import decompose
from mac_peplm.inference.grammar_mask import TokenGrammar, sequence_ok, slot_ok
from mac_peplm.inference.sampler import Sampler
from mac_peplm.model.backbone import MacConfig
from mac_peplm.model.heads import MacPepLM
from test_roundtrip_invariance import CASES


def test_real_residues_pass_the_grammar(tok):
    g = TokenGrammar(tok)
    for smi, *_ in CASES.values():
        d = decompose(smi)
        assert sequence_ok(d.slots)
        for s in d.slots[1:-1]:
            assert slot_ok(s), s
            ids = [i for i in tok.encode_chem(s) if not g.bridge[i]]
            assert g.complete(ids), s


def test_bad_strings_are_rejected():
    for s in ("N[C@@H](CC(=O)", "CC(=O)", "N[C@@H](C)C", "N(CC(=O))", "NCC(=O)C(", "N[C@@H](c1cccc1)C(=O)", "N[C@@H](C(C)(C)(C)C)C(=O)"):
        assert not slot_ok(s), s
    assert not sequence_ok(["", "N%91CC(=O)", "NCC(=O)", ""]) and not sequence_ok(["", "N%91CC(=O)", "NCC(=O)%91", "O"])


def test_untrained_model_still_obeys_the_grammar(tok):
    """Random weights: whatever is returned must be a valid molecule with a closed ring."""
    torch.manual_seed(0)
    model = MacPepLM(MacConfig(num_hidden_layers=1, attention="sdpa"))
    s = Sampler(model, tok, torch.device("cpu"))
    out = s.generate([s.cyclic_canvas(5, open_share=0.3) for _ in range(4)], steps=4, retries=3)
    base = decompose(CASES["natural"][0]).slots
    out += s.generate([s.redesign_canvas(base, [4, 9]) for _ in range(4)], steps=4, retries=3)
    for slots in out:
        assert slots is None or sequence_ok(slots)
    for slots in out[4:]:
        assert slots is None or [a for i, a in enumerate(slots) if i not in (4, 9)] == [a for i, a in enumerate(base) if i not in (4, 9)]


def test_noop_tail(tok):
    g = TokenGrammar(tok)
    p = tok.encode_chem("NCC(=O)")
    assert g.allowed(np.array(p), 3)[tok.noop]
    after = g.allowed(np.array([*p, tok.noop]), 2)
    assert after.sum() == 1 and after[tok.noop]
