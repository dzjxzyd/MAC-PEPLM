"""One downstream seed: all permeability strategies plus PPI head/linear probes, on the final model. Skips finished tasks."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from mac_peplm.data.sources import BUILT
from mac_peplm.inference.downstream import ESM_STORE, PERMEABILITY, PPI, fit_ppi, fit_regression, permeability_data, ppi_data, ppi_slots, slot_table
from mac_peplm.inference.embedder import embed, load_model
from mac_peplm.tokenizer.tokenizer import MacTokenizer

p = argparse.ArgumentParser()
p.add_argument("--campaign", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--seed", required=True, help="a number, or 'array' for the Slurm array index")
a = p.parse_args()
a.seed = int(os.environ["SLURM_ARRAY_TASK_ID"] if a.seed == "array" else a.seed)
out = a.campaign / "downstream" / f"seed{a.seed}"
out.mkdir(parents=True, exist_ok=True)
lock = (out / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)        # one process per seed; a second one waits here and then skips what is finished
device = torch.device("cuda")
tok, model = MacTokenizer(BUILT / "vocab.json"), load_model(a.model, device).eval()


def store(task, strategy, metrics, pred, actual):
    np.savez(out / f"{task}__{strategy}.npz", pred=pred, actual=actual)
    (out / f"{task}__{strategy}.json").write_text(json.dumps({k: float(v) for k, v in metrics.items()}))
    print(task, strategy, {k: round(float(v), 4) for k, v in metrics.items()}, flush=True)


def vectors(table):
    keys = [k for k, v in table.items() if v is not None]
    z = dict(zip(keys, embed(model, tok, [table[k] for k in keys], device)))
    mean = torch.stack(list(z.values())).mean(0)
    lost = [k for k, v in table.items() if v is None]
    if lost:                                             # e.g. two aluminium chelates in ChEMBL: keep the row, use the mean vector
        print(f"{len(lost)} molecules cannot be written as MAC-SMILES and get the mean vector: {lost[:3]}", flush=True)
    return {**z, **{k: mean for k in lost}}


for task in PERMEABILITY:
    data = permeability_data(task)
    frozen = None
    for strategy in ("head", "linear", "full"):
        if (out / f"{task}__{strategy}.json").exists():
            continue
        if strategy != "full" and frozen is None:
            frozen = vectors(slot_table(data[0] + data[4]))
        store(task, strategy, *fit_regression(model, tok, task, strategy, a.seed, device, vectors=frozen))
target = torch.load(ESM_STORE, weights_only=True)
for task in PPI:
    if all((out / f"{task}__{s}.json").exists() for s in ("head", "linear")):
        continue
    (tr, te), _ = ppi_data(task)
    drug = vectors(ppi_slots(tr[0] + te[0]))
    for strategy in ("head", "linear"):
        store(task, strategy, *fit_ppi(task, strategy, a.seed, device, drug, target))
(out / "COMPLETED").write_text("ok")
