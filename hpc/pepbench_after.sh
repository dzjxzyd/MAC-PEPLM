#!/usr/bin/env bash
# Runs PepBenchmark after the main chain: waits until stage2b is complete and run_local.sh has ended, however often the chain is restarted.
# Finished runs are skipped, so starting this again continues where it stopped.
h=/workspace/mac_peplm_vm; r=$h/runs/vm1; b=/workspace/pepbench; s=$h/code/hpc/run_pepbench.py
say() { echo "[$(date '+%F %T')] pepbench: $*" | tee -a "$r/chain.log"; }
until [ -f "$r/stage2b/COMPLETED" ] && ! pgrep -f "run_local.sh vm1" > /dev/null; do sleep 60; done
rm -f $b/results/*/*/*.lock                              # left over from a killed worker; no other worker runs at this point
say "start"
"$b/run.sh" "$h/code/tools/prepare_pepbench.py" seen > "$b/logs/seen.log" 2>&1        # real.* may have been filtered since the last count
for w in 1 2 3; do
  "$b/run.sh" "$s" --arm mac --model "$r/stage2b/model.pt" --out "$b/results" > "$b/logs/mac_$w.log" 2>&1 & pids[$w]=$!
  sleep 45                                               # the first worker compiles and caches the kernels
done
status=0; for w in 1 2 3; do wait "${pids[$w]}" || status=1; done
"$b/run.sh" "$s" --arm esm2_8m --out "$b/results" > "$b/logs/esm.log" 2>&1 || status=1
"$b/run.sh" "$h/code/hpc/summarize_pepbench.py" --results "$b/results" --paper "$b/paper_scores.csv" --out "$h/results/vm1/pepbench" > "$b/logs/summary.log" 2>&1 || status=1
[ $status -eq 0 ] && say "done" || say "FAILED, see $b/logs"
