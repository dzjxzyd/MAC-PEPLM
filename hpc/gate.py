"""Milestone gates (spec 8). Each writes gates/<name>.json in the campaign and exits non-zero when a red line is missed, so that
Slurm's afterok dependencies keep every later step from starting.

gate.py m1 | m2 | m3 | m4 --campaign DIR"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CPUS = int(os.environ.get("MAC_CPUS") or os.environ.get("SLURM_CPUS_PER_TASK", 1))


def finish(campaign, name, checks, details):
    """checks: label -> (value, requirement text, passed)."""
    ok = all(c[2] for c in checks.values())
    out = campaign / "gates"
    out.mkdir(parents=True, exist_ok=True)
    report = {"gate": name, "passed": ok, "checks": {k: {"value": v, "required": q, "passed": bool(p)} for k, (v, q, p) in checks.items()}, **details}
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    from mac_peplm.data.sources import RESULTS
    results = RESULTS / campaign.name
    results.mkdir(parents=True, exist_ok=True)
    (results / f"gate_{name}.json").write_text(json.dumps(report, indent=2, default=float))
    raise SystemExit(0 if ok else 1)


def run_tests(*files):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *[str(ROOT / "tests" / f) for f in files]], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:])
    return r.returncode == 0, (r.stdout.strip().splitlines() or ["no output"])[-1]


def _split(smi):
    from rdkit import Chem
    from mac_peplm.chem.decomposition import FAILURES, decompose
    from mac_peplm.chem.standardize import canonical, standardize
    try:
        slots = decompose(smi).slots
    except FAILURES as e:
        return None, str(e)
    # Independent re-check with fresh parses, not the assertion inside decompose().
    return canonical(Chem.MolFromSmiles("".join(slots))) == canonical(standardize(smi)), ""


def cycpept_smiles():
    import pandas as pd
    from mac_peplm.data.sources import OLD
    return pd.read_csv(OLD / "mlm/cycpeptmpdb_deduplicated.csv", usecols=["SMILES"], low_memory=False)["SMILES"].dropna().drop_duplicates().tolist()


def m1(a):
    ok, line = run_tests("test_roundtrip_invariance.py")
    smiles = cycpept_smiles()
    with mp.Pool(CPUS) as pool:
        r = pool.map(_split, smiles, chunksize=32)
    done = [x for x, _ in r if x is not None]
    share, same = 100 * len(done) / len(r), 100 * sum(done) / len(done)
    finish(a.campaign, "m1", {
        "unit tests, 8 hard topologies": (line, "all pass", ok),
        "CycPeptMPDB split rate %": (share, ">= 98", share >= 98),
        "stereo-exact round trip of split molecules %": (same, "= 100.00", all(done))}, {"molecules": len(r), "failures": [e for x, e in r if x is None][:20]})


def _tokens(job):
    line, seed = job
    from rdkit import Chem
    from mac_peplm.data.sources import BUILT
    from mac_peplm.tokenizer.dynamic_unzip import augment
    from mac_peplm.tokenizer.tokenizer import MacTokenizer
    tok = _tokens.__dict__.setdefault("tok", None) or _tokens.__dict__.update(tok=MacTokenizer(BUILT / "vocab.json")) or _tokens.tok
    slots, key, repeats = line
    rng, bad, unk = np.random.default_rng(seed), 0, 0
    seen = {}
    for k in range(repeats):
        s = augment(slots, rng)
        try:
            ids = tok.slot_tokens(s, unzip=rng.random(len(s)) < 0.5, dropout=0.2 if k else 0.0, rng=rng)
        except KeyError:
            unk += 1
            continue
        text, = tok.decode(tok.assemble(ids)[0])
        if text not in seen:                             # the same string needs only one RDKit parse
            m = Chem.MolFromSmiles(text)
            seen[text] = m is not None and Chem.MolToSmiles(m) == key
        bad += not seen[text]
    return repeats, bad, unk


def m2(a):
    from mac_peplm.data.sources import BUILT
    ok, line = run_tests("test_tokenizer_zero_unk.py")
    size = len(json.loads((BUILT / "vocab.json").read_text())["tokens"])
    jobs = []
    for source in ("cycpeptmpdb", "chembl"):             # complete sets, downstream test molecules included
        for f in sorted((BUILT / "real_parts").glob(f"{source}_*.jsonl")):
            for x in f.open():
                r = json.loads(x)
                jobs.append(((r["slots"], r["key"], 100), len(jobs)))
    with mp.Pool(CPUS) as pool:
        r = np.array(pool.map(_tokens, jobs, chunksize=64))
    n, bad, unk = r.sum(0)
    finish(a.campaign, "m2", {
        "tokenizer tests (incl. 30-mer <= 50 tokens)": (line, "all pass", ok),
        "vocabulary size": (size, "= 512", size == 512),
        "encodings with an unknown token": (int(unk), "= 0", unk == 0),
        "decoded molecules that differ": (int(bad), "= 0", bad == 0)}, {"molecules": len(jobs), "encodings": int(n)})


def m3(a):
    import torch
    from mac_peplm.data.dataset import Pretraining, to_device
    from mac_peplm.model.backbone import MacConfig
    from mac_peplm.model.heads import MacPepLM
    from mac_peplm.training.losses import pretraining_loss
    from mac_peplm.training.trainer import optimizer_for, small_card
    ok, line = run_tests("test_rope_invariance.py", "test_grammar_constrained_gen.py")
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name()
    torch.manual_seed(0)
    flash = MacPepLM(MacConfig(checkpointing=small_card(dev))).to(dev)
    sdpa = MacPepLM(MacConfig(attention="sdpa")).to(dev).eval()
    sdpa.load_state_dict(flash.state_dict())
    mix = {"natural": .7, "virtual": .15, "real": .15}
    b = to_device(Pretraining(9, 0, mix, .2, .1, 24)[0], dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        x, y = flash.encode(b).float(), sdpa.encode(b).float()
    gap = ((x - y).norm(dim=-1) / y.norm(dim=-1)).max().item()
    del sdpa

    def gradients(model):
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = pretraining_loss(model, b)
        loss.backward()
        g = {k: p.grad.clone() for k, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return g
    eager = MacPepLM(MacConfig(compiled=False)).to(dev)
    eager.load_state_dict(flash.state_dict())
    g0, g1 = gradients(eager), gradients(flash)
    grad_gap = max(((g1[k] - g0[k]).norm() / g0[k].norm().clamp(min=1e-12)).item() for k in g0)
    del eager, g0, g1
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # Throughput and memory with exactly the batches of the smoke run (the longest of 40 is included on purpose).
    c = yaml.safe_load((a.campaign / "configs/smoke.yaml").read_text())
    data = Pretraining(c["stage"], c["seed"], c["mix"], c["p1"], c["p2"], c["samples_per_batch"], limit=c["limit"], max_tokens=c["max_tokens"])
    pool = sorted((data[k] for k in range(40)), key=lambda b: -len(b["input_ids"]))
    opt = optimizer_for(flash, {"weight_decay": .01, "lr": 1e-4})
    batches = [to_device(b, dev) for b in pool[:4]]
    losses, finite, tokens, start = [], True, 0, None
    for step in range(60):
        if step == 10:
            torch.cuda.synchronize()
            start = time.time()
        b = batches[step % 4]
        with torch.autocast("cuda", torch.bfloat16):
            loss, log = pretraining_loss(flash, b)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(flash.parameters(), 1.0)
        finite &= bool(torch.isfinite(g)) and bool(torch.isfinite(loss))
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        tokens += len(b["input_ids"]) if step >= 10 else 0
    torch.cuda.synchronize()
    speed, mem = tokens / (time.time() - start), torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    finish(a.campaign, "m3", {
        "RoPE invariance (< 1e-6) and grammar tests": (line, "all pass", ok),
        "flash vs padded attention, max relative gap": (gap, "< 0.05 (bf16)", gap < 0.05),
        "compiled vs eager gradients, max relative gap": (grad_gap, "< 0.02 (bf16)", grad_gap < 0.02),
        "finite loss and gradients, 60 steps": (finite, "true", finite),
        "loss falls on repeated batches": (f"{np.mean(losses[:4]):.2f} -> {np.mean(losses[-4:]):.2f}", "lower", np.mean(losses[-4:]) < np.mean(losses[:4])),
        "peak memory / GPU memory": (mem / total, "< 0.92", mem / total < 0.92)},
        {"gpu": name, "tokens_per_second": speed, "peak_gib": mem, "tokens_per_batch": float(np.mean([len(b["input_ids"]) for b in batches])),
         "parameters_m": sum(p.numel() for p in flash.parameters()) / 1e6})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=("m1", "m2", "m3", "m4"))
    p.add_argument("--campaign", type=Path, required=True)
    a = p.parse_args()
    if a.gate == "m4":
        from gate_m4 import m4
        m4(a, finish)
    else:
        globals()[a.gate](a)


if __name__ == "__main__":
    main()
