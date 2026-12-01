#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g5_node
#SBATCH --array=20-23%4
#SBATCH --dependency=singleton
#SBATCH --exclusive
#SBATCH -N 1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1536M
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/node/%x_%A_%a.out
# R5a exclusive-node layout (2026-12-01, user-approved). PARAM Rudra's job-end cleanup kills every process of the
# job's Unix user on the node, and the account is shared, so no two of our jobs may share a node: each array element
# takes a whole node and runs work items 48j .. 48j+47 of worklist.txt (j = array index) as srun steps, 24 at a time
# (2 CPUs, 3 GB each), and waits for all of them before ending. Batches are generated from this template
# (20-23%4 = e.g. 0-3%4), all named g5_node with --dependency=singleton, so at most 4 node jobs (96 directions) run.
# Submit: sbatch <generated script> 1   (group wrapper -> iiser_kolkata)
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
j=$SLURM_ARRAY_TASK_ID
echo "node job $SLURM_ARRAY_JOB_ID_$j on $(hostname): items $((48 * j)) .. $((48 * j + 47)), restart ${SLURM_RESTART_COUNT:-0}"
sed -n "$((48 * j + 1)),$((48 * j + 48))p" scripts/g5/param/worklist.txt \
  | xargs -P 24 -L 1 bash scripts/g5/param/node_step.sh
wait
echo "node job done $(date -Is)"
