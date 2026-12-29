#!/usr/bin/env bash
# The gated MAC-PepLM chain on one machine, without Slurm. Running it again continues where it stopped.
#
#   PYTHON=/path/to/env/bin/python hpc/run_local.sh NAME [STEP ...]
#
# Without STEP all steps run in order: m1 m2 plan m3 smoke m4 stage1 stage2a stage2b downstream finalize.
# A missed red line ends the script with exit code 1 and nothing behind it starts. Expects the bundle layout
# HOME/{code,data,old,pylibs}; run directory HOME/runs/NAME, results HOME/results/NAME.
set -euo pipefail
name="${1:?usage: run_local.sh NAME [STEP ...]}"; shift
steps=("$@"); [ $# -gt 0 ] || steps=(m1 m2 plan m3 smoke m4 stage1 stage2a stage2b downstream finalize)
code="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; home="$(dirname "$code")"
py="${PYTHON:-python}"; run="$home/runs/$name"; mkdir -p "$run/logs"
export MAC_SCRATCH="$home" MAC_BUILT="$home/data/built" MAC_OLD="$home/old" MAC_RESULTS="$home/results" MAC_CPUS="${MAC_CPUS:-$(nproc)}"
export PYTHONPATH="$code/src:$code/hpc:$home/pylibs" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU images often point these at the libraries and tools of another torch/CUDA.
unset LD_LIBRARY_PATH TRITON_PTXAS_PATH TRITON_NVDISASM_PATH TRITON_CUOBJDUMP_PATH
export TMPDIR="${MAC_TMP:-/tmp/mac_$(id -u)}"; mkdir -p "$TMPDIR"      # keep it short: DataLoader sockets allow 107 bytes
exec 9>"$run/lock"; flock -n 9 || { echo "another run_local.sh is already working on $name"; exit 3; }
cd "$code"

passed() { [ -f "$run/gates/$1.json" ] && "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$run/gates/$1.json"; }
say() { echo "[$(date '+%F %T')] $*" | tee -a "$run/chain.log"; }
go() {  # go STEP command...: run with a log file, stop the chain on failure
  local step="$1" status=0; shift
  say "$step: start"
  "$py" "$@" >> "$run/logs/$step.log" 2>&1 || status=$?
  if [ $status -eq 75 ]; then say "$step: checkpoint saved after a stop signal; run the same command again to continue"; exit 75; fi
  if [ $status -ne 0 ]; then say "$step: FAILED (exit $status), see $run/logs/$step.log"; exit 1; fi
  say "$step: done"
}
train() { [ -f "$run/$1/COMPLETED" ] && { say "$1: already complete"; return; }
  go "$1" -m mac_peplm.training.trainer --config "$run/configs/$1.yaml" --out "$run/$1" ${2:+--init "$run/$2/model.pt"}; }

for step in "${steps[@]}"; do
  case $step in
    m1|m2|m3|m4) if passed "$step"; then say "$step: already passed"; else go "$step" hpc/gate.py "$step" --campaign "$run"; fi ;;
    plan) if [ -f "$run/plan.json" ]; then say "plan: already there"; else go plan hpc/plan_steps.py --campaign "$run"; fi ;;
    smoke|stage1) train "$step" ;;
    stage2a) train stage2a stage1 ;;
    stage2b) train stage2b stage2a ;;
    downstream) for s in 42 43 44; do go "downstream_$s" hpc/run_downstream.py --campaign "$run" --model "$run/stage2b/model.pt" --seed "$s"; done ;;
    finalize) go finalize hpc/finalize.py --campaign "$run" ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
