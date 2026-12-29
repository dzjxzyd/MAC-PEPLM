"""Peptide SMILES / HELM-free slots -> frozen embeddings; loader shared by fine-tuning."""
import torch

from ..chem.decomposition import decompose
from ..data.dataset import encode_batch, to_device
from ..model.backbone import MacConfig
from ..model.heads import MacPepLM


def load_model(path, device, attention=None):
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(state["model_config"])
    if attention:
        cfg["attention"] = attention
    model = MacPepLM(MacConfig(**cfg)).to(device)
    model.load_state_dict(state["model"])
    return model


def smiles_slots(smiles):
    return decompose(smiles, min_residues=1).slots


@torch.no_grad()
def embed(model, tok, slot_lists, device, tokens=24000):
    """(N, 768) vectors z_pep, computed in length-sorted packs."""
    model.eval()
    order = sorted(range(len(slot_lists)), key=lambda i: sum(map(len, slot_lists[i])))
    out, batch, size = [None] * len(order), [], 0

    def flush():
        b = to_device(encode_batch(tok, [slot_lists[i] for i in batch]), device)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            z = model.embed(b)
        for i, v in zip(batch, z.float().cpu()):
            out[i] = v
    for i in order:
        n = sum(len(t) for t in tok.slot_tokens(slot_lists[i])) + 2
        if batch and size + n > tokens:
            flush()
            batch, size = [], 0
        batch.append(i)
        size += n
    flush()
    return torch.stack(out)
