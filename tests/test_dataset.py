import numpy as np
import pytest
import torch
from rdkit import Chem

from mac_peplm.data.dataset import Pretraining
from mac_peplm.training.losses import A, B, VIEW_A, VIEW_B

MIX = {"natural": .6, "virtual": .2, "real": .2}


@pytest.fixture(scope="module")
def data():
    return Pretraining(1, 0, MIX, .2, .1, 60)


def test_batches_do_not_depend_on_history(data):
    data[0], data[7]
    a, b = data[3], Pretraining(1, 0, MIX, .2, .1, 60)[3]
    assert all(torch.equal(a[k], b[k]) if k != "desc" else torch.equal(a[k].nan_to_num(9), b[k].nan_to_num(9)) for k in a if torch.is_tensor(a[k]))


def test_labels_restore_valid_molecules(data):
    """Putting the labels back must give the original molecule: nothing is lost or leaked by masking."""
    tok, b = data.tok, data[1]
    full = torch.where(b["labels"] >= 0, b["labels"], b["input_ids"])
    cu = b["cu_seqlens"]
    for j in range(b["n_seq"]):
        text, = tok.decode(full[cu[j]:cu[j + 1]].tolist())
        assert Chem.MolFromSmiles(text) is not None, text
    assert (full != tok.mask).all()


def test_masking_rates(data):
    n = {A: [0, 0], B: [0, 0]}
    for k in range(8):
        b = data[k]
        br = b["branch"][b["seq"]]
        body = ~torch.isin(b["input_ids"], torch.tensor([data.tok.bos, data.tok.eos, data.tok.open, data.tok.close]))
        for x in n:
            n[x][0] += int(((b["labels"] >= 0) & (br == x)).sum())
            n[x][1] += int((body & (br == x)).sum())
        assert ((b["labels"] >= 0) & (br >= VIEW_A)).sum() == 0
        t = b["t"][b["branch"] == B]
        assert t.min() >= .15 and t.max() <= 1 and abs(t.mean() - .575) < .03
    assert .13 < n[A][0] / n[A][1] < .19 and .5 < n[B][0] / n[B][1] < .65


def test_fully_masked_slots_have_the_unknown_scale(data):
    for k in range(4):
        b, tok = data[k], data.tok
        single = (b["input_ids"] == tok.mask) & (b["l_idx"] == 0) & (b["branch"][b["seq"]] == B)
        assert (b["s_idx"][single] == 3).all()


def test_view_pairs_share_slots(data):
    b = data[2]
    assert len(b["align_a"]) == len(b["align_b"]) > 0
    a, v = b["slot_owner"][b["align_a"]], b["slot_owner"][b["align_b"]]
    assert (b["branch"][a] == VIEW_A).all() and (b["branch"][v] == VIEW_B).all() and (v == a + 1).all()


def test_downstream_test_molecules_are_absent():
    import json
    from mac_peplm.data.sources import BUILT, test_sequences_raw
    from mac_peplm.data.stores import ModStore
    test = set((BUILT / "downstream_test_keys.txt").read_text().split())
    assert len(test) > 4000
    keys = {json.loads(x)["key"] for x in (BUILT / "real.jsonl").open()}
    assert not keys & test and len(ModStore("real")) == len(keys)
    assert len(test_sequences_raw()) > 1000 and np.isfinite(ModStore("real").desc[:100, :5]).all()
