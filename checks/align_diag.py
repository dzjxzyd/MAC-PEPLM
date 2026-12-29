"""Is the slot space collapsed? Matched vs random cosine, raw and centred, plus retrieval, for several unzip strengths."""
import json, sys
import numpy as np, torch
import torch.nn.functional as F
from mac_peplm.chem.canonical_monomers import AA_ORDER, AA_SMILES
from mac_peplm.data.dataset import pack, to_device
from mac_peplm.data.sources import BUILT
from mac_peplm.data.stores import NaturalStore
from mac_peplm.inference.embedder import load_model
from mac_peplm.tokenizer.tokenizer import MacTokenizer
device = torch.device("cuda")
tok = MacTokenizer(BUILT / "vocab.json")
model = load_model(__import__("pathlib").Path(sys.argv[1]), device).eval()
store = NaturalStore()
n = 400
seqs = [["", *(AA_SMILES[AA_ORDER[c]] for c in store[i][:60]), "O"] for i in range(n)]
aa = np.concatenate([[-1, *store[i][:60], -1] for i in range(n)]).astype(int)
owner = np.concatenate([[i] * (len(s)) for i, s in enumerate(seqs)])
inner = torch.tensor(aa >= 0, device=device)
def vectors(p1, dropout, seed=0):
    rng = np.random.default_rng(seed); parts = []; un = []
    for k in range(0, n, 25):
        rows = []
        for s in seqs[k:k + 25]:
            u = rng.random(len(s)) < p1
            ids = tok.slot_tokens(s, unzip=u, dropout=dropout, rng=rng)
            x, r, l, sc = tok.assemble(ids)
            rows.append((x, r, l, sc, np.full(len(x), -100, np.int64), len(ids))); un.append(u)
        b = to_device(pack(rows, tok), device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            parts.append(model.slots(model.encode(b), b).float())
    return torch.cat(parts), torch.tensor(np.concatenate(un), device=device)
plain, _ = vectors(0, 0)
P = plain[inner]; own = torch.tensor(owner, device=device)[inner]; A = torch.tensor(aa, device=device)[inner]
mu = P.mean(0)
perm = torch.randperm(len(P), device=device)
C = P - mu
ev = torch.linalg.eigvalsh((C.T @ C / len(C)).double()).flip(0)
print("plain: |mean|^2 / E|v|^2 = %.4f; participation ratio %.1f of %d; top-5 variance share %s" % (
    mu.pow(2).sum() / P.pow(2).sum(1).mean(), ev.sum() ** 2 / ev.pow(2).sum(), len(ev), [round(x, 3) for x in (ev[:5] / ev.sum()).tolist()]))
m2 = mu.pow(2) / mu.pow(2).sum(); top = m2.topk(5)
print("largest coordinates of the mean vector:", [(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)])
same = own[:, None] == own[None]
for name, p1, d in (("motif", 1, 0), ("train view B", .5, .15), ("all, 0.15", 1, .15), ("all, 0.3", 1, .3), ("all, 0.5", 1, .5), ("all, 0.8", 1, .8), ("atom", 1, 1)):
    v, u = vectors(p1, d); Q = v[inner]; u = u[inner]
    raw = F.cosine_similarity(P, Q, dim=-1)[u].mean()
    cen = F.cosine_similarity(C, Q - mu, dim=-1)[u].mean()
    own_c = F.cosine_similarity(C, Q - Q[u].mean(0), dim=-1)[u].mean()
    rnd = F.cosine_similarity(C, (Q - Q[u].mean(0))[perm], dim=-1)[u].mean()
    S = F.normalize(C, dim=-1) @ F.normalize(Q - Q[u].mean(0), dim=-1).T
    S = S.masked_fill(~same, -9)
    hit = (S.argmax(0) == torch.arange(len(P), device=device))[u].float().mean()
    haa = (A[S.argmax(0)] == A)[u].float().mean()
    print("%-13s raw %.4f | centred on plain mean %.3f | each view centred %.3f (random pairs %.3f) | same residue found within sequence %.3f, same amino acid %.3f"
          % (name, raw, cen, own_c, rnd, hit, haa), flush=True)
