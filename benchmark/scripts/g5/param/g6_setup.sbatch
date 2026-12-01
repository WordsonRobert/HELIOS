#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g6_setup
#SBATCH --exclusive
#SBATCH -N 1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/g6/%x_%j.out
# R7: spectral bounds (L3, then L4) and the parity run (plain Chebyshev, gamma = 0, |S2>) on one exclusive node.
# The job waits for every step (site job-end cleanup).
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
L=$S/logs/g6; mkdir -p "$L"
srun -n1 -N1 -c2 --exact $PY -B scripts/g6/runs.py bounds --rung 3 >> "$L/G6_bounds_L3.log" 2>&1
srun -n1 -N1 -c2 --exact $PY -B scripts/g6/runs.py plain0 >> "$L/G6_plain_S2_g0.log" 2>&1 &
srun -n1 -N1 -c2 --exact $PY -B scripts/g6/runs.py bounds --rung 4 >> "$L/G6_bounds_L4.log" 2>&1 &
wait
ls -l manifest/g6_G6_bounds_L3.json manifest/g6_G6_bounds_L4.json manifest/g6_G6_plain_S2_g0.json
