#!/bin/bash
# Laptop driver for the R5a exclusive-node layout. Node jobs 0..33 (48 work items each) go in batches of 4
# (array a-b%4), all named g5_node with --dependency=singleton, so at most 4 run. At most 2 batches (8 array
# elements) of ours are queued or running at any time (group policy: queued + running <= 24; the group had 14).
# Each batch script is generated from node.sbatch into ~/wordson/submit/, submitted with the group wrapper
# (sbatch <script> 1 -> iiser_kolkata) and logged in ~/wordson/JOBS.txt. A status line every 30 min goes to
# benchmark/logs/g5_param_monitor.log: done (manifests), node jobs running/pending, steps running, failures.
# Exits when every batch has been submitted and none of ours is left in the queue.
# Usage: drive_batches.sh <pssh wrapper> [first batch] [poll_s] [status_s]
set -u
PSSH=$1; B=${2:-0}; POLL=${3:-300}; STAT=${4:-1800}
NJOB=34; PER=4
NB=$(( (NJOB + PER - 1) / PER ))
LOG=$(cd "$(dirname "$0")/../../.." && pwd)/logs/g5_param_monitor.log
W=/home/param_user/wordson
last_stat=0
while true; do
  q=$("$PSSH" "squeue -h -r -u \$USER -n g5_node -o %i | wc -l")
  if ! [[ "$q" =~ ^[0-9]+$ ]]; then echo "$(date '+%F %T') (check failed: no connection)" >> "$LOG"; sleep "$POLL"; continue; fi
  if [ "$B" -lt "$NB" ] && [ "$q" -le "$PER" ]; then
    a=$((B * PER)); b=$(( a + PER - 1 )); [ $b -ge $NJOB ] && b=$((NJOB - 1))
    out=$("$PSSH" "mkdir -p $W/submit && cd $W && sed 's/@ARRAY@/$a-$b%$PER/' benchmark/scripts/g5/param/node.sbatch > submit/node_b$(printf %02d $B).sbatch && \
      o=\$(sbatch submit/node_b$(printf %02d $B).sbatch 1 2>&1); echo \"\$o\" | tail -n 1; \
      J=\$(echo \"\$o\" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p'); \
      [ -n \"\$J\" ] && echo \"\$J  \$(date -Is)  submit/node_b$(printf %02d $B).sbatch (node jobs $a-$b%$PER)  via group wrapper 'sbatch <script> 1' (account iiser_kolkata)  R5a exclusive-node launch, batch $B\" >> JOBS.txt")
    echo "$(date '+%F %T') batch $B (node jobs $a-$b): $out" | tee -a "$LOG"
    grep -q "Submitted batch job" <<<"$out" && B=$((B + 1)) || { echo "submission failed; stopping"; exit 3; }
    continue
  fi
  now=$(date +%s)
  if [ $((now - last_stat)) -ge "$STAT" ]; then
    s=$("$PSSH" "cd $W/benchmark/manifest && dc=\$(ls g5_G5_cheb_s*_d*.json 2>/dev/null | wc -l); de=\$(ls g5_G5_expm*.json 2>/dev/null | wc -l); \
      nr=\$(squeue -h -r -u \$USER -n g5_node -t R | wc -l); np=\$(squeue -h -r -u \$USER -n g5_node -t PD | wc -l); \
      sr=\$(squeue -h -s -u \$USER -n g5_node -o %i | grep -vcE 'batch|extern'); \
      nf=\$(cat /scratch/param_user/wordson/logs/node/failures.txt 2>/dev/null | wc -l); \
      echo \"cheb_done=\$dc/1600 expm_done=\$de/11 node_jobs_running=\$nr node_jobs_pending=\$np steps_running=\$sr failed_items=\$nf\"")
    echo "$(date '+%F %T') batches_submitted=$B/$NB $s" | tee -a "$LOG"
    last_stat=$now
  fi
  if [ "$B" -ge "$NB" ] && [ "$q" -eq 0 ]; then echo "$(date '+%F %T') all batches done" | tee -a "$LOG"; exit 0; fi
  sleep "$POLL"
done
