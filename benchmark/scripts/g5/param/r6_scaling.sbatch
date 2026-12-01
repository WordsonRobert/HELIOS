#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J g4_r6_scaling
#SBATCH --exclusive
#SBATCH -N 1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1536M
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH -o /scratch/param_user/wordson/logs/r6/%x_%j.out
# R6 criterion (iii): 16 split-operator FD propagations (eps_1A1, kappa_1A1_mode7; h 1e-4..1e-7; +/-) on one
# exclusive node, each its own srun step (2 CPUs, 3 GB). The job waits for every step (site job-end cleanup).
# Finished items are skipped; unfinished ones resume from their checkpoints.
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
L=$S/logs/r6; mkdir -p "$L"
for p in 0 4; do for h in 1e-4 1e-5 1e-6 1e-7; do for s in 1 -1; do
  t=G4S_r6so_p${p}_h${h/1e-/1e-0}_$([ $s = 1 ] && echo p || echo m)
  srun -n1 -N1 -c2 --mem=3G --exact $PY -B scripts/g4/r6_scaling.py --param $p --h $h --sign $s >> "$L/$t.log" 2>&1 \
    || echo "$(date -Is) $t rc=$? job $SLURM_JOB_ID" >> "$L/failures.txt" &
done; done; done
wait
