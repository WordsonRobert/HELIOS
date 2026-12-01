#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g5_validate
#SBATCH -N 1 -n 4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=08:00:00
#SBATCH -o /scratch/param_user/wordson/logs/%x_%j.out
# R5a step 4 (parity, STOP rule): y(theta*) by Chebyshev twice (G5_cheb0, G5_cheb0_rep = noise floor (a))
# and two G4P FD runs recomputed with G4's own runs.py; compared with the laptop on the laptop.
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
L=$S/logs/validate_$SLURM_JOB_ID; mkdir -p "$L"
srun -n1 -c2 --exact $PY -B scripts/g5/runs.py cheb0    > "$L/G5_cheb0.log" 2>&1 &
srun -n1 -c2 --exact $PY -B scripts/g5/runs.py cheb0rep > "$L/G5_cheb0_rep.log" 2>&1 &
srun -n1 -c2 --exact $PY -B scripts/g4/runs.py fd --family G4P --rung 3 --ri 0 --param 0 --sign 1  > "$L/G4P_fd_L3_r0_p0_p.log" 2>&1 &
srun -n1 -c2 --exact $PY -B scripts/g4/runs.py fd --family G4P --rung 3 --ri 4 --param 4 --sign -1 > "$L/G4P_fd_L3_r4_p4_m.log" 2>&1 &
wait
tail -n 3 "$L"/*.log
