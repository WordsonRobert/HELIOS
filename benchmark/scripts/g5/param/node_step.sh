#!/bin/bash
# One work item inside a node job (R5a exclusive-node layout): <job expm|cheb> <scale> <dir>.
# Skips a finished item (manifest exists); otherwise runs it as its own srun step (2 CPUs, 3 GB), resuming from
# its checkpoint if one exists. A non-zero exit is appended to $S/logs/node/failures.txt (a real failure).
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
job=$1; k=$2; d=$3
if [ "$job" = cheb ]; then tag=$(printf "G5_cheb_s%d_d%03d" $k $d); else tag=$(printf "G5_expm_s%d_d%03d" $k $d); fi
[ -f "manifest/g5_$tag.json" ] && { echo "$(date -Is) $tag already done"; exit 0; }
L=$S/logs/node; mkdir -p "$L"
echo "$(date -Is) start $tag job $SLURM_JOB_ID node $(hostname)"
srun -n1 -N1 -c2 --mem=3G --exact $PY -B scripts/g5/runs.py $job --scale $k --dir $d >> "$L/$tag.log" 2>&1
rc=$?
echo "$(date -Is) end $tag rc=$rc"
[ $rc -ne 0 ] && echo "$(date -Is) $tag rc=$rc job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-} node $(hostname)" >> "$L/failures.txt"
exit 0
