"""Freeze the code and submit the gated MAC-PepLM chain.

m1 -> m2 (+ data build, flash-attn build) -> plan -> m3 -> smoke -> m4 -> stage1 -> stage2a -> stage2b -> downstream (3 seeds) -> finalize
Every arrow is afterok: a missed red line cancels everything behind it (spec 8).

--after JOB       wait for the data build (packing job) before planning
--from-stage1     continue an existing campaign at stage 1 although m4 failed; only after a decision by the project owner"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/scratch/duz/PepScale")
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--campaign", required=True, help="name below /scratch/duz/PepScale/runs")
p.add_argument("--after", default="", help="job id(s) of the data build, colon separated")
p.add_argument("--email", default="")
p.add_argument("--from-stage1", action="store_true")
p.add_argument("--submit", action="store_true")
a = p.parse_args()
root = SCRATCH / "runs" / a.campaign
source, logs, jobs_file = root / "source", root / "logs", root / "jobs.json"
jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else {}
if a.submit:
    logs.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        for d in ("src", "tests", "hpc", "tools", "configs"):
            shutil.copytree(ROOT / d, source / d, ignore=shutil.ignore_patterns("__pycache__"))


def job(name, args, after=(), gpu=False, cpus=4, hours=4, extra=(), mail="FAIL"):
    if name in jobs:
        return jobs[name]
    cmd = ["sbatch", "--parsable", "--account=shared_acc", "--qos=normal", "--mem=0", "--nodes=1", "--ntasks=1", f"--cpus-per-task={cpus}",
           f"--time={hours}:00:00", f"--job-name=mac_{name}", f"--output={logs}/{name}_%A_%a.out", "--open-mode=append", "--kill-on-invalid-dep=yes",
           f"--export=ALL,MAC_ROOT={source},MAC_BUILT={SCRATCH}/data/built"]
    cmd += ["--partition=gpu", "--gres=gpu:1", "--constraint=l40s|a100|h100", "--exclude=sonicgpu8", "--requeue", "--signal=B:USR1@300"] if gpu else ["--partition=shared"]
    if a.email:
        cmd += [f"--mail-user={a.email}", f"--mail-type={mail}"]
    after = [x for x in after if x]
    if after:
        cmd.append("--dependency=afterok:" + ":".join(after))
    cmd += [*extra, str(source / ("hpc/gpu.sh" if gpu else "hpc/cpu.sh")), *map(str, args)]
    print(" ".join(cmd[1:]))
    if not a.submit:
        return f"<{name}>"
    jobs[name] = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    jobs_file.write_text(json.dumps(jobs, indent=2))
    return jobs[name]


def train(name, init, after, hours):
    args = ["-m", "mac_peplm.training.trainer", "--config", root / f"configs/{name}.yaml", "--out", root / name]
    return job(name, args + (["--init", root / init / "model.pt"] if init else []), after, gpu=True, cpus=10, hours=hours)


c = ["--campaign", root]
if a.from_stage1:
    for k in ("stage1", "stage2a", "stage2b", "downstream", "finalize"):
        jobs.pop(k, None)
    m4 = ""
else:
    m1 = job("m1", ["hpc/gate.py", "m1", *c], cpus=12, hours=1)
    m2 = job("m2", ["hpc/gate.py", "m2", *c], [m1], cpus=16, hours=2)
    plan = job("plan", ["hpc/plan_steps.py", *c], [m2, *a.after.split(":")], cpus=2, hours=1)
    m3 = job("m3", ["hpc/gate.py", "m3", *c], [plan], gpu=True, cpus=8, hours=1)
    smoke = train("smoke", None, [m3], 24)
    m4 = job("m4", ["hpc/gate.py", "m4", *c], [smoke], gpu=True, cpus=8, hours=12)
s1 = train("stage1", None, [m4], 72)
s2a = train("stage2a", "stage1", [s1], 48)
s2b = train("stage2b", "stage2a", [s2a], 48)
down = job("downstream", ["hpc/run_downstream.py", *c, "--model", root / "stage2b/model.pt", "--seed", "array"], [s2b], gpu=True, cpus=8, hours=24, extra=["--array=42-44"])
job("finalize", ["hpc/finalize.py", *c], [down], cpus=1, hours=1, mail="END,FAIL")
