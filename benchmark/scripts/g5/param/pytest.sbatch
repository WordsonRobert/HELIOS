#!/bin/bash
#SBATCH -A iiser_kolkata
#SBATCH -p cpu
#SBATCH -J helios_pytest
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -o /scratch/param_user/wordson/logs/%x_%j.out
# R5a step 2: the gate pytest suite in the PARAM Rudra helios env, on a compute node; then ENV_PARAM.json.
source /home/param_user/wordson/benchmark/scripts/g5/param/common.sh
module load miniconda >/dev/null 2>&1 || true
ML=$(module list 2>&1 | tr '\n' ' ')
LS=$(lscpu)
export ML LS
$PY - <<'PY'
import json, os, socket, sys, numpy, scipy
from pathlib import Path
sys.path.insert(0, os.environ["BENCH"])
from helios_ref.provenance import record
out = {"written_by": "scripts/g5/param/pytest.sbatch (R5a step 2)", "hostname": socket.gethostname(),
       "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
       "account": os.environ.get("SLURM_JOB_ACCOUNT"), "module_list": os.environ["ML"].strip(),
       "lscpu": os.environ["LS"].splitlines(), "numpy_config_blas": numpy.show_config(mode="dicts")["Build Dependencies"]["blas"],
       "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
out.update(record())
Path(os.environ["W"], "ENV_PARAM.json").write_text(json.dumps(out, indent=1, default=str))
print("ENV_PARAM.json written:", out["hostname"], out["git_commit"], out["git_worktree_clean"])
PY
srun -n1 -c8 $PY -B -m pytest -p no:cacheprovider -rs -q tests
echo "pytest exit $?"
