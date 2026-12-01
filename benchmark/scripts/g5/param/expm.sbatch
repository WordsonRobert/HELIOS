#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g5_expm
#SBATCH --array=0-10%8
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/arr/%x_%A_%a.out
# R5a independent-integrator spot-check: task 0 = expm y(theta*) (G5_expm0_rep); task j = 1..10 = expm at
# scale 0, direction 20 (j - 1). Submit: sbatch expm.sbatch 1
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
j=$SLURM_ARRAY_TASK_ID
if [ "$j" -eq 0 ]; then tag=G5_expm0_rep; args="expm0"
else d=$((20 * (j - 1))); tag=$(printf "G5_expm_s0_d%03d" $d); args="expm --scale 0 --dir $d"; fi
[ -f "manifest/g5_$tag.json" ] && { echo "$tag: already done"; exit 0; }
echo "$tag on $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
exec $PY -B scripts/g5/runs.py $args
