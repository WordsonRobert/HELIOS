#!/bin/bash
# Laptop: one status line per check (default every 30 min) for the R5a arrays, appended to
# benchmark/logs/g5_param_monitor.log. done = finished manifests on the cluster; running/pending from squeue
# (array tasks expanded); failed = array tasks whose last sacct state is FAILED/TIMEOUT/OUT_OF_MEMORY/
# NODE_FAIL/CANCELLED and that have no manifest. Exits when nothing is running or pending, or when the
# failed count rises (so failures are handled promptly).
# Usage: monitor.sh <pssh wrapper> <job ids, comma-separated> [interval_s]
set -u
PSSH=$1; JOBS=$2; DT=${3:-1800}
LOG=$(cd "$(dirname "$0")/../../.." && pwd)/logs/g5_param_monitor.log
prev_failed=-1
while true; do
  line=$("$PSSH" "cd /home/param_user/wordson/benchmark/manifest && \
    dc=\$(ls g5_G5_cheb_s*_d*.json 2>/dev/null | wc -l); de=\$(ls g5_G5_expm*.json 2>/dev/null | wc -l); \
    r=\$(squeue -h -r -j $JOBS -t R -o %i | wc -l); p=\$(squeue -h -r -j $JOBS -t PD -o %i | wc -l); \
    f=\$(sacct -n -X -j $JOBS -o JobID%30,State%20 --parsable2 | awk -F'|' '\$2 ~ /FAIL|TIMEOUT|OUT_OF|CANCEL/ {print \$1}' | sort -u | wc -l); \
    echo \"cheb_done=\$dc expm_done=\$de running=\$r pending=\$p failed_tasks=\$f\"")
  [ -z "$line" ] && line="(check failed: no connection)"
  echo "$(date '+%F %T') $line" | tee -a "$LOG"
  r=$(sed -n 's/.*running=\([0-9]*\).*/\1/p' <<<"$line"); p=$(sed -n 's/.*pending=\([0-9]*\).*/\1/p' <<<"$line")
  f=$(sed -n 's/.*failed_tasks=\([0-9]*\).*/\1/p' <<<"$line")
  if [ -n "$r" ] && [ "$r" -eq 0 ] && [ "$p" -eq 0 ]; then echo "MONITOR: queue drained"; exit 0; fi
  if [ -n "$f" ] && [ "$prev_failed" -ge 0 ] && [ "$f" -gt "$prev_failed" ]; then echo "MONITOR: failures rose to $f"; exit 2; fi
  [ -n "$f" ] && prev_failed=$f
  sleep "$DT"
done
