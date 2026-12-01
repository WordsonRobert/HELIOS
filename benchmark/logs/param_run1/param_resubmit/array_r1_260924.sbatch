#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g5_cheb
#SBATCH --array=72-84,86-87%15
#SBATCH --exclude=rbcn122
#SBATCH --dependency=singleton
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/arr/%x_r1_%A_%a.out
# RESUBMISSION 1 (2026-12-01) of array 260924 tasks 72-84,86-87: SIGKILLed together on rbcn122 at 22:10 elapsed, no message; once only (user rule).
# MaxArraySize on PARAM Rudra is 1001, so the 1,600 tasks are two arrays of 800 with the same name: this one
# (OFFSET 0: tasks 0-799) and array_b.sbatch (OFFSET 800). --dependency=singleton makes B wait until A has ended,
# so at most 88 (+ expm %8) run at once.
# Submit (R5a account note): sbatch array.sbatch 1   (group wrapper -> iiser_kolkata); %88 + expm %8 <= 96
# A requeued or resubmitted task resumes from its checkpoint ($S/g5_data/g5/ckpt); a finished one exits 0.
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
OFFSET=0
i=$((SLURM_ARRAY_TASK_ID + OFFSET)); k=$((i / 200)); d=$((i % 200))
tag=$(printf "G5_cheb_s%d_d%03d" $k $d)
[ -f "manifest/g5_$tag.json" ] && { echo "$tag: already done"; exit 0; }
echo "$tag on $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
exec $PY -B scripts/g5/runs.py cheb --scale $k --dir $d
