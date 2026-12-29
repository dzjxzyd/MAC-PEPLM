#!/usr/bin/env bash
# run.sh SCRIPT ARGS... : same clean environment as run_local.sh
h=/workspace/mac_peplm_vm
cd $h/code
exec env -i HOME=/root PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MAC_SCRATCH=$h MAC_BUILT=$h/data/built MAC_OLD=$h/old MAC_RESULTS=$h/results MAC_CPUS=4 \
 PYTHONPATH=$h/code/src:$h/code/hpc:$h/pylibs PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TMPDIR=/tmp/mac /workspace/env/bin/python "$@"
