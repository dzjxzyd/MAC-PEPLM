#!/usr/bin/env bash
# Runs downstream seeds next to the first one, which run_local.sh works on itself; saves hours because one fine-tuning run fills only
# part of a GPU. Waits for stage 2b. When run_local.sh reaches a seed that is still running here, run_downstream.py waits for the seed's
# lock and then skips the finished tasks; if a run here fails, run_local.sh does that seed as usual.
#
#   PYTHON=/path/to/env/bin/python hpc/downstream_parallel.sh NAME [SEED ...]        (default: 43 44)
set -euo pipefail
name="${1:?usage: downstream_parallel.sh NAME [SEED ...]}"; shift
seeds=("$@"); [ $# -gt 0 ] || seeds=(43 44)
code="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; home="$(dirname "$code")"; run="$home/runs/$name"
# same environment as run_local.sh
export MAC_SCRATCH="$home" MAC_BUILT="$home/data/built" MAC_OLD="$home/old" MAC_RESULTS="$home/results" MAC_CPUS="${MAC_CPUS:-$(nproc)}"
export PYTHONPATH="$code/src:$code/hpc:$home/pylibs" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset LD_LIBRARY_PATH TRITON_PTXAS_PATH TRITON_NVDISASM_PATH TRITON_CUOBJDUMP_PATH
export TMPDIR="${MAC_TMP:-/tmp/mac_$(id -u)}"; mkdir -p "$TMPDIR"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$run/chain.log"; }
cd "$code"
until [ -f "$run/stage2b/COMPLETED" ]; do sleep 20; done
pids=()
for s in "${seeds[@]}"; do
  say "downstream_$s: start (parallel)"
  "${PYTHON:-python}" hpc/run_downstream.py --campaign "$run" --model "$run/stage2b/model.pt" --seed "$s" >> "$run/logs/downstream_$s.log" 2>&1 & pids+=($!)
done
for i in "${!seeds[@]}"; do wait "${pids[$i]}" && say "downstream_${seeds[$i]}: done (parallel)" || say "downstream_${seeds[$i]}: FAILED in parallel, run_local.sh will repeat it"; done
