"""Pretraining loop: bf16, packed batches, AdamW, cosine/linear stage schedules, exact resume, optional DDP.

Usage: python -m mac_peplm.training.trainer --config configs/pretrain_stage1.yaml --out RUN_DIR [--init CHECKPOINT]"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
import yaml

from ..data.dataset import Pretraining, to_device
from ..model.backbone import MacConfig
from ..model.heads import MacPepLM
from .losses import pretraining_loss


class LossModel(torch.nn.Module):
    """Whole loss inside forward so that DDP sees a single call per step."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return pretraining_loss(self.model, batch)


def small_card(device):
    """40 GB cards recompute activations instead of using smaller batches."""
    return device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 44e9


def learning_rate(step, c):
    if step < c["warmup"]:
        return c["lr"] * (step + 1) / c["warmup"]
    x = min(1.0, (step - c["warmup"]) / max(1, c["steps"] - c["warmup"]))
    if c["schedule"] == "linear":
        return c["lr"] + (c["lr_end"] - c["lr"]) * x
    return c["lr_end"] + (c["lr"] - c["lr_end"]) * 0.5 * (1 + math.cos(math.pi * x))


def optimizer_for(model, c):
    """No weight decay on norms, embeddings and biases."""
    decay, plain = [], []
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    for p in model.parameters():
        (plain if p.ndim < 2 or id(p) in embeddings else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": c["weight_decay"]}, {"params": plain, "weight_decay": 0.0}],
                             lr=c["lr"], betas=(0.9, 0.95), fused=next(model.parameters()).is_cuda)


def loader(data, start, stop, workers, rank=0, world=1):
    return torch.utils.data.DataLoader(data, batch_size=None, sampler=range(start * world + rank, stop * world, world), num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), prefetch_factor=4 if workers else None, timeout=300 if workers else 0)


@torch.no_grad()
def evaluate(model, data, n, device):
    model.eval()
    total = {}
    for b in loader(data, 0, n, 4):
        with torch.autocast(device.type, torch.bfloat16):
            _, log = pretraining_loss(model, to_device(b, device))
        for k, v in log.items():
            total[k] = total.get(k, 0) + v.item() / n
    model.train()
    return total


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="model.pt of the previous stage")
    p.add_argument("--max-hours", type=float, default=0)
    a = p.parse_args()
    c = yaml.safe_load(a.config.read_text())
    started = time.time()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(c["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "COMPLETED").exists():
        print("already complete")
        return
    config = MacConfig(**c.get("model", {}))
    config.checkpointing = small_card(device)
    model = MacPepLM(config).to(device)
    common = dict(seed=c["seed"], stage=c["stage"], mix=c["mix"], p1=c["p1"], p2=c["p2"], vocab=c.get("vocab"))
    data = Pretraining(**common, samples=c["samples_per_batch"], limit=c.get("limit"), max_tokens=c["max_tokens"])
    valid = {name: Pretraining(**{**common, "mix": {name: 1}}, samples=c["samples_per_batch"], valid=True, max_tokens=c["max_tokens"])
             for name, w in c["mix"].items() if w}
    optimizer = optimizer_for(model, c)
    step, last = 0, a.out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed at step {step}", flush=True)
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=True)["model"])
        print(f"initialised from {a.init}", flush=True)
    net = LossModel(model)
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index or int(os.environ["LOCAL_RANK"])])
    accumulate = c["accumulate"]
    log_file = (a.out / "metrics.jsonl").open("a") if rank == 0 else None

    def record(kind, values):
        if rank == 0:
            log_file.write(json.dumps({"kind": kind, "step": step, "hours": (time.time() - started) / 3600, **values}) + "\n")
            log_file.flush()
            print(kind, step, " ".join(f"{k}={v:.4g}" for k, v in values.items()), flush=True)

    def checkpoint():
        if rank == 0:
            save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": c})
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGUSR1, lambda *_: stop.append(1))
    if rank == 0:
        print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f}M parameters; {c['steps']} steps x {accumulate} x "
              f"{c['samples_per_batch']} samples x {world} GPU", flush=True)
    batches = iter(loader(data, step * accumulate, c["steps"] * accumulate, c["workers"], rank, world))
    seen, clock, running, bad, logged = 0, time.time(), {}, 0, step
    model.train()
    while step < c["steps"]:
        for g in optimizer.param_groups:
            g["lr"] = learning_rate(step, c)
        for i in range(accumulate):
            b = to_device(next(batches), device)
            seen += len(b["input_ids"])
            with torch.autocast(device.type, torch.bfloat16):
                loss, log = net(b)
            (loss / accumulate).backward()
            for k, v in log.items():
                running[k] = running.get(k, 0) + v
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        if torch.isfinite(norm):
            optimizer.step()
            bad = 0
        else:                                            # skip the update; ten in a row means the run is broken
            bad += 1
            record("nonfinite_gradient", {"count": bad})
            if bad >= 10:
                raise RuntimeError("ten consecutive non-finite gradients")
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % c["log_every"] == 0:
            span = (step - logged) * accumulate
            values = {k: (v / span).item() for k, v in running.items()}
            values.update(grad=float(norm), lr=optimizer.param_groups[0]["lr"], tokens_per_s=seen / (time.time() - clock))
            if device.type == "cuda":
                values["gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
            record("train", values)
            seen, clock, running, logged = 0, time.time(), {}, step
        if step % c["eval_every"] == 0 or step == c["steps"]:
            for name, d in valid.items():
                record(f"valid_{name}", evaluate(model, d, c["eval_batches"], device))
            clock = time.time()
        if step % c["save_every"] == 0:
            checkpoint()
        if stop or (a.max_hours and time.time() - started > a.max_hours * 3600):
            checkpoint()
            print("stopped for requeue", flush=True)
            raise SystemExit(75)
    if rank == 0:
        checkpoint()
        save(a.out / "model.pt", {"model": model.state_dict(), "config": c, "model_config": vars(config), "step": step})
        (a.out / "COMPLETED").write_text(str(step))
        last.unlink()                                    # optimiser state is only needed to resume this stage


if __name__ == "__main__":
    main()
