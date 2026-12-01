#!/bin/bash
# Build the PARAM Rudra helios env (R5a) on the login node (conda create / pip install only).
# Mirrors the laptop helios env: conda gives Python 3.11.15; numpy/scipy/pytest/... are the same pip wheels
# (constraints.txt = laptop pip freeze), torch 2.5.1 from the CPU wheel index (the GPU build is not needed).
# Package caches go to scratch; nothing is written to ~/.condarc, ~/.bashrc or ~/.conda/environments.txt.
set -euo pipefail
W=/home/param_user/wordson
S=/scratch/param_user/wordson
[ -e "$W/env" ] && { echo "$W/env exists; refusing to overwrite"; exit 1; }
module load miniconda
export CONDA_PKGS_DIRS=$S/conda_pkgs PIP_CACHE_DIR=$S/pip_cache CONDA_REGISTER_ENVS=false PYTHONNOUSERSITE=1
CH=${CH:-conda-forge}
conda create -y -p "$W/env" --override-channels -c "$CH" python=3.11.15 pip
C=$W/benchmark/scripts/g5/param/constraints.txt
"$W/env/bin/python" -m pip install --no-user -c "$C" numpy==1.26.4 scipy==1.17.1 pytest pyyaml matplotlib h5py   # h5py: old-code evidence (_ham30.pyc)
"$W/env/bin/python" -m pip install --no-user -c "$C" torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
"$W/env/bin/python" -c "import sys, numpy, scipy, torch; print(sys.version.split()[0], numpy.__version__, scipy.__version__, torch.__version__, sys.prefix)"
