"""Where does the gated pooling look on the interaction peptides, and how alike are the resulting vectors?"""
import torch, numpy as np
from pathlib import Path
from mac_peplm.data.sources import BUILT
from mac_peplm.data.dataset import encode_batch, to_device
from mac_peplm.inference.downstream import ppi_data, ppi_slots
from mac_peplm.inference.embedder import load_model
from mac_peplm.tokenizer.tokenizer import MacTokenizer
device = torch.device("cuda")
tok, model = MacTokenizer(BUILT / "vocab.json"), load_model(Path("/workspace/mac_peplm_vm/runs/vm1/stage2b/model.pt"), device).eval()
(tr, te), _ = ppi_data("ppi_acsm")
keys = list(dict.fromkeys(tr[0]))[:400]
table = {k: v for k, v in ppi_slots(keys).items() if v is not None}
lists = list(table.values()); seen = {}
def hook(m, a, out): seen["score"], seen["slots"], seen["owner"] = m.score(torch.tanh(m.proj(a[0]))).squeeze(-1).float(), a[0].float(), a[1]
h = model.pool.register_forward_hook(hook) if hasattr(model, "pool") else None
W, G, M = [], [], []
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for k in range(0, len(lists), 100):
        b = to_device(encode_batch(tok, lists[k:k + 100]), device)
        z = model.embed(b); o = seen["owner"]
        for i in range(int(o.max()) + 1):
            s = seen["score"][o == i]; w = s.softmax(0); W.append(w.cpu().numpy()); M.append(seen["slots"][o == i].mean(0).cpu())
        G.append(z.float().cpu())
G, M = torch.cat(G), torch.stack(M)
n = np.array([len(w) for w in W]); eff = np.array([1 / (w ** 2).sum() for w in W])
print("slots per peptide", n.mean().round(1), "| effective number of slots the gate uses", eff.mean().round(2), "| largest weight", np.mean([w.max() for w in W]).round(3), "| weight on first / last slot", np.mean([w[0] for w in W]).round(3), np.mean([w[-1] for w in W]).round(3), "| relative position of the largest", np.mean([w.argmax() / max(1, len(w) - 1) for w in W]).round(2))
for name, V in (("gated z_pep", G), ("plain mean of slots", M)):
    c = V - V.mean(0); e = torch.linalg.eigvalsh((c.T @ c / len(c)).double()).clamp(min=0); u = c / c.norm(dim=1, keepdim=True); s = u @ u.T; s.fill_diagonal_(-1)
    print(f"{name:20s} norm {V.norm(dim=1).mean():.2f} | effective dims {float(e.sum()**2/(e**2).sum()):.1f} | centred cosine to the nearest other peptide {s.max(1).values.mean():.3f}")
