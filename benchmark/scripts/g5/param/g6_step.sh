#!/bin/bash
# One G6 work item inside a node job (R7): <mem> <runs.py arguments...>. runs.py skips a finished item and resumes
# from a checkpoint. A non-zero exit is appended to $S/logs/g6/failures.txt (a real failure).
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
mem=$1; shift
name=$(echo "$*" | tr ' ' '_' | tr -d '-')
L=$S/logs/g6; mkdir -p "$L"
echo "$(date -Is) start $name job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-} node $(hostname)"
srun -n1 -N1 -c2 --mem=$mem --exact $PY -B scripts/g6/runs.py "$@" >> "$L/$name.log" 2>&1
rc=$?
echo "$(date -Is) end $name rc=$rc"
[ $rc -ne 0 ] && echo "$(date -Is) $name rc=$rc job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-} node $(hostname)" >> "$L/failures.txt"
exit 0
