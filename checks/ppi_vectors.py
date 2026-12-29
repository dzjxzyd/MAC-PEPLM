"""Scale and spread of the frozen z_pep on the interaction peptides, against the stored protein vectors."""
import torch
from pathlib import Path
from mac_peplm.data.sources import BUILT
from mac_peplm.inference.downstream import ESM_STORE, ppi_data, ppi_slots
from mac_peplm.inference.embedder import embed, load_model
from mac_peplm.tokenizer.tokenizer import MacTokenizer
device = torch.device("cuda")
tok, model = MacTokenizer(BUILT / "vocab.json"), load_model(Path("/workspace/mac_peplm_vm/runs/vm1/stage2b/model.pt"), device).eval()
esm = torch.load(ESM_STORE, weights_only=True)
def stat(name, v):
    c = v - v.mean(0)
    e = torch.linalg.eigvalsh((c.T @ c / len(c)).double()).clamp(min=0)
    print(f"{name:34s} n {len(v)} dim {v.shape[1]} | mean norm {v.norm(dim=1).mean():8.3f} | norm of the shared mean {v.mean(0).norm():8.3f} | spread around it {c.norm(dim=1).mean():8.3f} | per-dimension std {c.std(0).mean():.4f} | effective dims {float(e.sum()**2/(e**2).sum()):.1f}", flush=True)
for task in ("ppi_acsm", "ppi_chembl_family"):
    (tr, te), _ = ppi_data(task)
    keys = list(dict.fromkeys(tr[0]))[:300]
    table = {k: v for k, v in ppi_slots(keys).items() if v is not None}
    z = embed(model, tok, list(table.values()), device).float()
    stat(f"MAC {task} peptides", z)
    stat(f"{task} proteins (my ESM store)", torch.stack([esm[t] for t in list(dict.fromkeys(tr[1]))[:120]]).float())
