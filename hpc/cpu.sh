#!/usr/bin/env bash
# CPU wrapper: one math thread per process, short TMPDIR, conda env peptide-llm plus the overlay with pyarrow/flash_attn.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/scratch/duz/PepScale/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"
export PYTHONPATH="${MAC_ROOT:-/home/people/duz/project/PepScale}/src:/scratch/duz/PepScale/pylibs"
cd "${MAC_ROOT:-/home/people/duz/project/PepScale}"
exec /home/people/duz/.conda/envs/peptide-llm/bin/python "$@"
