#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g6_node
#SBATCH --array=0-2%3
#SBATCH --exclusive
#SBATCH -N 1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/g6/%x_%A_%a.out
# R7 main G6 runs: 124 work items (g6_worklist.txt), round-robin over 3 exclusive node jobs; on each node 24 run at
# once as srun steps of 2 CPUs; the job waits for all of them (site job-end cleanup).
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
awk -v j=$SLURM_ARRAY_TASK_ID -v n=3 '(NR-1)%n==j' scripts/g5/param/g6_worklist.txt \
  | xargs -P 24 -L 1 bash scripts/g5/param/g6_step.sh
wait
