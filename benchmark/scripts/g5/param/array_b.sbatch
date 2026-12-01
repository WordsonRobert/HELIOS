#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g5_cheb
#SBATCH --array=0-799%88
#SBATCH --dependency=singleton
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/arr/%x_b_%A_%a.out
# R5a step 5: one direction per task; task i -> scale i // 200, direction i % 200 (scored scales first).
# MaxArraySize on PARAM Rudra is 1001, so the 1,600 tasks are two arrays of 800 with the same name: 
# array.sbatch (OFFSET 0: tasks 0-799) and this one (OFFSET 800: tasks 800-1599). --dependency=singleton makes B wait until A has ended,
# so at most 88 (+ expm %8) run at once.
# Submit (R5a account note): sbatch array.sbatch 1   (group wrapper -> iiser_kolkata); %88 + expm %8 <= 96
# A requeued or resubmitted task resumes from its checkpoint ($S/g5_data/g5/ckpt); a finished one exits 0.
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
OFFSET=800
i=$((SLURM_ARRAY_TASK_ID + OFFSET)); k=$((i / 200)); d=$((i % 200))
tag=$(printf "G5_cheb_s%d_d%03d" $k $d)
[ -f "manifest/g5_$tag.json" ] && { echo "$tag: already done"; exit 0; }
echo "$tag on $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
exec $PY -B scripts/g5/runs.py cheb --scale $k --dir $d
