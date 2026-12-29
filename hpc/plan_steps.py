"""Fill steps and samples_per_batch into the stage configs of a campaign.

Stage 1 is one pass over the natural corpus; stages 2a and 2b get 30/55 and 15/55 of its tokens (spec 6). The smoke run makes
SMOKE_PASSES passes over its 600k sequences. Tokens per sample are measured on real batches of every stage."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from mac_peplm.data.dataset import N_VALID_NATURAL, Pretraining

TOKENS_PER_BATCH, SMOKE_PASSES = 32000, 6     # about 31 GB of activations on a 48 GB card
p = argparse.ArgumentParser()
p.add_argument("--campaign", type=Path, required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
stages = {"stage1": "pretrain_stage1", "stage2a": "pretrain_stage2a_synth", "stage2b": "pretrain_stage2b_medchem", "smoke": "smoke"}
plan, configs = {}, {}
for name, file in stages.items():
    c = yaml.safe_load((root / "configs" / f"{file}.yaml").read_text())
    data = Pretraining(c["stage"], c["seed"], c["mix"], c["p1"], c["p2"], 400, limit=c.get("limit"))
    per = float(np.mean([len(data[k]["input_ids"]) for k in range(8)])) / 400
    c["samples_per_batch"] = int(TOKENS_PER_BATCH / per) // 2 * 2
    configs[name], plan[name] = c, {"tokens_per_sample": per, "samples_per_batch": c["samples_per_batch"]}
    if name == "stage1":
        natural = len(data.natural) - N_VALID_NATURAL
per_step = {n: c["samples_per_batch"] * c["accumulate"] for n, c in configs.items()}
configs["stage1"]["steps"] = natural // per_step["stage1"]
tokens1 = configs["stage1"]["steps"] * per_step["stage1"] * plan["stage1"]["tokens_per_sample"]
for n, share in (("stage2a", 30 / 55), ("stage2b", 15 / 55)):
    configs[n]["steps"] = int(tokens1 * share / (per_step[n] * plan[n]["tokens_per_sample"]))
configs["smoke"]["steps"] = SMOKE_PASSES * sum(configs["smoke"]["limit"].values()) // per_step["smoke"]
out = a.campaign / "configs"
out.mkdir(parents=True, exist_ok=True)
for n, c in configs.items():
    plan[n].update(steps=c["steps"], tokens=c["steps"] * per_step[n] * plan[n]["tokens_per_sample"], samples=c["steps"] * per_step[n])
    (out / f"{n}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
(a.campaign / "plan.json").write_text(json.dumps(plan, indent=2))
print(json.dumps(plan, indent=2))
