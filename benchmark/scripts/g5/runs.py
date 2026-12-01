"""G5 Stage A runs (REGISTRATION.md R5). One job per call:

  expm  --scale k --dir d    y(theta* + dtheta[k, d]) by fock.py sparse H + scipy expm_multiply at L3
                             (helios_ref/expm_ind.py, exactly G4's X_ind method and settings)
  expm0                      repeat of G4's G4P_expm_L3 (theta*), for the propagator noise floor
  cheb  --scale k --dir d    the same direction with the matrix-free Chebyshev reference at L3
                             (helios_ref/cheb.py, exactly G4's FD-run settings: step 1 fs, theta* bounds of
                             the G4P TL L3 manifest, cut |J_k| < 1e-15)
  cheb0                      plain Chebyshev at theta*, L3 (y_cheb(theta*) for D_cheb and the GPU-path check)
  cheb0rep                   R5a: the same run again (tag G5_cheb0_rep), for the noise floor on PARAM Rudra

Checkpointed like G4 (benchmark_data/g5/ckpt/<tag>.npz, at least every 30 min, fingerprint = arguments,
threads, env, sha256 of the arithmetic sources). Writes benchmark_data/g5/<tag>.npz and
manifest/g5_<tag>.json with the env record (rule 0.8).
"""
import argparse
import json
import os
import socket
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.checkpoint import Checkpoint, source_hash, thread_settings  # noqa: E402
from helios_ref.provenance import current_env, record, require_helios  # noqa: E402

CKPT = g.DATA / "ckpt"
ARITH = ["helios_ref/expm_ind.py", "helios_ref/cheb.py", "helios_ref/fock.py", "helios_ref/model.py",
         "helios_ref/units.py", "helios_ref/checkpoint.py", "scripts/g4/common.py", "scripts/g3/common.py",
         "scripts/g5/g5common.py", "scripts/g5/runs.py", "manifest/g5_directions.npz"]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def tag_of(a):
    if a.job == "expm":
        return g.tag_expm(a.scale, a.dir)
    if a.job == "cheb":
        return g.tag_cheb(a.scale, a.dir)
    return {"expm0": g.TAG_EXPM0_REP, "cheb0": g.TAG_CHEB0, "cheb0rep": g.TAG_CHEB0_REP}[a.job]


def where():
    """Host and SLURM record (metadata only; R5a)."""
    sl = {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST",
                                     "SLURM_CPUS_PER_TASK", "SLURM_RESTART_COUNT", "SLURM_CLUSTER_NAME") if k in os.environ}
    return {"host": socket.gethostname(), "slurm": sl}


def make_ckpt(a, tag):
    env = current_env()
    fp = {"tag": tag, "args": vars(a), "threads": thread_settings(), "source_sha256": source_hash(ARITH),
          "env": {k: env[k] for k in ("python", "numpy", "scipy", "prefix")}}
    return Checkpoint(CKPT / f"{tag}.npz", fp)


def monitor_factory(t0):
    last = [time.time()]

    def mon(t, p):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"  t={t:8.3f} fs  P={np.round(p, 5).tolist()}  wall {time.time() - t0:.0f} s", flush=True)
    return mon


def save(tag, out, ck, **arrays):
    g.DATA.mkdir(parents=True, exist_ok=True)
    npz = g.DATA / f"{tag}.npz"
    np.savez(npz, **arrays)
    out.update({"data": str(npz), "data_sha256": g.sha256_file(npz), "maxrss_MB": rss(),
                "source_sha256": source_hash(ARITH), "threads": thread_settings(), "checkpoint": ck.summary()})
    out["resumed"] = bool(out["checkpoint"]["resumes"])
    out.update(where())
    out.update(record())
    (g.MAN / f"g5_{tag}.json").write_text(json.dumps(out, indent=1))
    ck.remove()
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1, default=str), flush=True)


def main():
    require_helios()
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["expm", "expm0", "cheb", "cheb0", "cheb0rep"])
    ap.add_argument("--scale", type=int)
    ap.add_argument("--dir", type=int)
    a = ap.parse_args()
    tag = tag_of(a)
    if (g.MAN / f"g5_{tag}.json").exists():
        sys.exit(f"{tag}: manifest exists; refusing to overwrite a finished run")
    f = g.fam()
    D = g.load_directions()
    if a.job in ("expm", "cheb"):
        th = D["theta_star"] + D["dtheta"][a.scale, a.dir]
        base = {"scale_index": a.scale, "eps": g.SCALES[a.scale], "dir": a.dir,
                "dtheta": D["dtheta"][a.scale, a.dir].tolist()}
    else:
        th = f.theta_star.copy()
        base = {"theta": "theta*"}
    if not np.array_equal(D["theta_star"], f.theta_star):
        sys.exit("theta* in the direction file differs from G4P theta*")
    ck = make_ckpt(a, tag)
    if ck.path.exists():
        print(f"RESUME from checkpoint {ck.path}", flush=True)
    K = int(round(f.T_F / f.dt_F))
    nb = f.ladder[g.RUNG]
    t0 = time.time()
    common = {"registration": "R5", "job": a.job, "rung": g.RUNG, "nbasis": list(nb), "T_F": f.T_F,
              "dt_out": f.dt_F, **base, "theta": th.tolist(),
              "directions_sha256": g.sha256_file(g.DIR_FILE)}
    if a.job in ("expm", "expm0"):
        from helios_ref.expm_ind import populations_expm
        pops, info = populations_expm(f.model(th), nb, f.init_state, f.dt_F, K, ckpt=ck,
                                      monitor=monitor_factory(t0))
        save(tag, {"script": f"scripts/g5/runs.py {a.job}", "method": "fock.py sparse H + scipy expm_multiply",
                   **common, **info, "wall_s_this_process": time.time() - t0}, ck,
             times=f.dt_F * np.arange(K + 1), pops=pops)
    else:
        from helios_ref.cheb import FockMF, propagate_segments
        ref = json.loads((g.MAN / f"g4_G4P_tl_L{g.RUNG}_dt1.0.json").read_text())
        bounds = tuple(ref["bounds"])                         # theta* bounds of this basis (R4, as G4 FD)
        fmf = FockMF(f.model(th), nb)
        t, p, _, _, info = propagate_segments(fmf, fmf.initial_state(f.init_state), [(f.T_F, f.dt_F)],
                                              bounds=bounds, monitor=monitor_factory(t0), ckpt=ck)
        save(tag, {"script": f"scripts/g5/runs.py {a.job}", "method": "matrix-free Chebyshev (helios_ref/cheb.py)",
                   **common, "bounds": list(bounds), "step": f.dt_F, "info": info,
                   "wall_s_this_process": time.time() - t0}, ck, times=t, pops=p)


if __name__ == "__main__":
    main()
