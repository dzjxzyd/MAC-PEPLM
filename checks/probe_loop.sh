#!/usr/bin/env bash
# After every new checkpoint of stage 2a / 2b: frozen PAMPA probe (16 s, at most 20 % of the GPU memory), appended to probe_track.txt.
# Read-only for the run. Ends after the final stage 2b model, or when the chain is no longer running.
cd /workspace/diag
r=/workspace/mac_peplm_vm/runs/vm1
seen=" "
while pgrep -f "run_local.sh vm1" > /dev/null; do
  last=0; [ -f $r/stage2b/COMPLETED ] && last=1
  for f in $r/stage2a/{last,model}.pt $r/stage2b/{last,model}.pt; do
    [ -f $f ] || continue
    k=$f:$(stat -c %Y $f)
    [[ $seen == *" $k "* ]] && continue
    seen="$seen$k "
    ./run.sh -W ignore /workspace/diag/probe2.py $f >> probe_track.txt 2>> probe_track.err || echo "probe failed for $k" >> probe_track.txt
  done
  [ $last = 1 ] && break
  sleep 60
done
