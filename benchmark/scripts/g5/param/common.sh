# Sourced by every PARAM Rudra job script (R5a). Paths only; nothing numerical.
# Safety: everything is read and written under these two directories only.
export W=/home/param_user/wordson                 # code (git archive) and env
export S=/scratch/param_user/wordson               # data, checkpoints, logs
export HELIOS_DATA=$S/g5_data                               # -> $S/g5_data/g5, $S/g5_data/g4
export BENCH=$W/benchmark
export PY=$W/env/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$BENCH" || exit 1
