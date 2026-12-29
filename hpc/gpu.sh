#!/usr/bin/env bash
# GPU wrapper. $MAC_ROOT is the frozen code snapshot of the campaign.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/scratch/duz/PepScale/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"      # short: DataLoader sockets allow 107 bytes
export PYTHONPATH="$MAC_ROOT/src:$MAC_ROOT/hpc:/scratch/duz/PepScale/pylibs"
cd "$MAC_ROOT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY=/home/people/duz/.conda/envs/peptide-llm/bin/python
$PY -c "import torch, flash_attn; assert torch.cuda.is_available(); print('flash-attn', flash_attn.__version__, 'torch', torch.__version__)"
set +e
$PY "$@" &
child=$!
trap 'kill -USR1 $child' USR1                         # Slurm warns 5 min before the time limit: save and requeue
while :; do                                           # a trapped signal interrupts wait; keep waiting for the real exit code
  wait $child; code=$?
  if [ $code -le 128 ]; then break; fi
  if ! kill -0 $child 2>/dev/null; then wait $child; code=$?; break; fi
done
if [ $code -eq 75 ]; then scontrol requeue "$SLURM_JOB_ID"; sleep 60; exit 1; fi
exit $code
