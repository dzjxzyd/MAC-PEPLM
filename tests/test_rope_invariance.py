import numpy as np
import torch

from mac_peplm.chem.canonical_monomers import AA_SMILES
from mac_peplm.data.dataset import encode_batch, pack
from mac_peplm.model.backbone import MacConfig, MacEncoder, padded_attention
from mac_peplm.model.pooling import GatedPool, slot_mean
from mac_peplm.model.rope_2d import rope_2d, rotate

SEQ = "GAAVLIPFYFWSTCMNLDEK"


def scores(tok, unzip, dtype=torch.float32):
    torch.manual_seed(0)
    enc = MacEncoder(MacConfig(num_hidden_layers=1, attention="sdpa")).to(dtype)
    rng = np.random.default_rng(1)
    slots = ["", *(AA_SMILES[a] for a in SEQ), "O"]
    flags = np.zeros(len(slots), bool)
    flags[10] = unzip
    ids = tok.slot_tokens(slots, unzip=flags, dropout=1.0 if unzip else 0.0, rng=rng)
    x, r, l, s = (torch.from_numpy(v.astype(np.int64)) for v in tok.assemble(ids))
    h = enc.blocks[0].norm1(enc.norm_in(enc.tokens(x) + enc.scales(s)))
    q, k, _ = enc.blocks[0].attn.qkv(h).view(len(x), 3, 12, 64).unbind(1)
    rope = rope_2d(r, l)
    q, k = rotate(q, *rope), rotate(k, *rope)
    i, j = int((r == 4).nonzero()[0]), int((r == 18).nonzero()[0])          # residues 3 (Ala) and 17 (Leu)
    assert x[i] == tok.aa_id["A"] and x[j] == tok.aa_id["L"]
    return (q[i] * k[j]).sum(-1), len(x)


def test_scores_do_not_change_when_a_residue_between_is_expanded(tok):
    a, n = scores(tok, False)
    b, m = scores(tok, True)
    assert m >= n + 15
    assert (a - b).abs().max() < 1e-6


def test_packed_equals_single(tok):
    torch.manual_seed(0)
    enc = MacEncoder(MacConfig(num_hidden_layers=2, attention="sdpa")).eval()
    lists = [["", *(AA_SMILES[a] for a in s), "O"] for s in ("ACDEFGH", "KLM", "NPQRSTVWY")]
    b = encode_batch(tok, lists)
    call = lambda b: enc(b["input_ids"], b["r_idx"], b["l_idx"], b["s_idx"], b["cu_seqlens"])
    whole = call(b)
    for i, s in enumerate(lists):
        one = call(encode_batch(tok, [s]))
        assert torch.allclose(whole[b["cu_seqlens"][i]:b["cu_seqlens"][i + 1]], one, atol=1e-5)


def test_pooling_weights_slots_equally():
    hidden, slot = torch.randn(6, 8), torch.tensor([0, 1, 1, 1, 2, 2])
    valid = torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.bool)
    m = slot_mean(hidden, slot, 3, valid)
    assert torch.allclose(m[1], hidden[1:4].mean(0)) and torch.allclose(m[2], hidden[4])
    pool = GatedPool(8)
    z = pool(m, torch.tensor([0, 0, 1]), 2)
    w = torch.softmax(pool.score(torch.tanh(pool.proj(m[:2]))).squeeze(-1), 0)
    assert torch.allclose(z[0], (w[:, None] * m[:2]).sum(0), atol=1e-6) and torch.allclose(z[1], m[2], atol=1e-6)


def test_padding_is_ignored():
    q = torch.randn(7, 2, 8)
    cu = torch.tensor([0, 5, 7], dtype=torch.int32)
    out = padded_attention(q, q, q, cu, 5)
    assert torch.allclose(out[5:], padded_attention(q[5:], q[5:], q[5:], torch.tensor([0, 2]), 2), atol=1e-6)


def test_pack_offsets(tok):
    b = encode_batch(tok, [["", AA_SMILES["A"], "O"], ["", AA_SMILES["K"], AA_SMILES["R"], "N"]])
    assert b["n_slots"] == 7 and b["slot"][b["valid"]].tolist() == list(range(7)) and b["slot_owner"].tolist() == [0] * 3 + [1] * 4
    assert pack is not None
