"""G6 runs (REGISTRATION.md R7). One job per call:

  bounds --rung k                       spectral bounds of H(theta*, gamma) at rung k, union over gamma in
                                        GAMMA_BOUNDS (launch values for every other G6 run on that rung)
  plain0                                parity: plain Chebyshev from |S2>|0> at gamma = 0, L3 (vs G5_cheb0)
  tl --start S [--rung k] [--gamma-star s] [--cols all|gl|g]
                                        tangent-linear from start S: all 10 columns (all), gamma and lambda (gl)
                                        or gamma only (g); rung 3 uses a 1 fs step, rung 4 a 0.5 fs step
  fd --start S --hi i --sign +-1        plain Chebyshev at gamma = +-H_FD[i] from start S, L3

Every run records P_S1, P_S2, rho_12 and <psi0|psi> at t = 0..120 fs (1 fs). Checkpointed like G4/G5
(benchmark_data/g6/ckpt/<tag>.npz, at least every 30 min; fingerprint = arguments, threads, env, sha256 of the
arithmetic sources). Writes benchmark_data/g6/<tag>.npz and manifest/g6_<tag>.json (env record, rule 0.8).
"""
import argparse
import hashlib
import json
import os
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6common as g  # noqa: E402

from helios_ref.checkpoint import Checkpoint, source_hash, thread_settings  # noqa: E402
from helios_ref.g6ext import FockMFG, TangentG, initial_state, propagate_plain, propagate_tl_g  # noqa: E402
from helios_ref.provenance import current_env, record, require_helios  # noqa: E402

CKPT = g.DATA / "ckpt"
ARITH = ["helios_ref/g6ext.py", "helios_ref/cheb.py", "helios_ref/tangent.py", "helios_ref/fock.py",
         "helios_ref/model.py", "helios_ref/units.py", "helios_ref/checkpoint.py", "scripts/g4/common.py",
         "scripts/g3/common.py", "scripts/g6/g6common.py", "scripts/g6/runs.py"]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def where():
    sl = {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST",
                                     "SLURM_CPUS_PER_TASK", "SLURM_RESTART_COUNT", "SLURM_CLUSTER_NAME") if k in os.environ}
    return {"host": socket.gethostname(), "slurm": sl}


def tag_of(a):
    if a.job == "bounds":
        return g.tag_bounds(a.rung)
    if a.job == "plain0":
        return g.TAG_PLAIN0
    if a.job == "tl":
        return g.tag_tl(a.start, a.rung, a.gamma_star, a.cols)
    return g.tag_fd(a.start, a.hi, a.sign)


def make_ckpt(a, tag):
    env = current_env()
    fp = {"tag": tag, "args": {k: v for k, v in vars(a).items() if k != "ckpt_every_s"}, "threads": thread_settings(),
          "source_sha256": source_hash(ARITH), "env": {k: env[k] for k in ("python", "numpy", "scipy", "prefix")}}
    return Checkpoint(CKPT / f"{tag}.npz", fp, every_s=a.ckpt_every_s)


def monitor_factory(t0):
    last = [time.time()]

    def mon(t, p):
        if time.time() - last[0] > 120:
            last[0] = time.time()
            print(f"  t={t:8.3f} fs  P={np.round(p, 5).tolist()}  wall {time.time() - t0:.0f} s", flush=True)
    return mon


def bounds(rung):
    m = json.loads((g.MAN / f"g6_{g.tag_bounds(rung)}.json").read_text())
    return m["bounds"]


def save(tag, out, ck=None, **arrays):
    g.DATA.mkdir(parents=True, exist_ok=True)
    npz = g.DATA / f"{tag}.npz"
    np.savez(npz, **arrays)
    out.update({"data": str(npz), "data_sha256": sha(npz), "maxrss_MB": rss(), "source_sha256": source_hash(ARITH),
                "threads": thread_settings(), **where()})
    if ck is not None:
        out["checkpoint"] = ck.summary()
        out["resumed"] = bool(out["checkpoint"]["resumes"])
    out.update(record())
    (g.MAN / f"g6_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    if ck is not None:
        ck.remove()
    print(json.dumps({k: v for k, v in out.items() if k not in ("env",)}, indent=1, default=str), flush=True)


def run_bounds(a, tag):
    f, params, theta, _ = g.family()
    nb = g.nbasis(a.rung)
    per = {}
    for gam in g.GAMMA_BOUNDS:
        fm = FockMFG(f.model(f.theta_star), nb, gamma=gam, cmode=g.CMODE)
        per[str(gam)] = fm.spectral_bounds()
    lo, hi = min(v[0] for v in per.values()), max(v[1] for v in per.values())
    out = {"script": "scripts/g6/runs.py bounds", "registration": "R7", "rung": a.rung, "nbasis": list(nb),
           "per_gamma": per, "bounds": [lo, hi],
           "rule": "union over gamma in GAMMA_BOUNDS; the extreme eigenvalues of H0 + gamma V are concave/convex "
                   "in gamma, so the endpoints bound every |gamma| <= 3e-2"}
    g.MAN.mkdir(exist_ok=True)
    out.update(where()); out.update(record())
    (g.MAN / f"g6_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


def _psi0(f, start, nb):
    el, vib = g.STARTS[start]
    return initial_state(f.model(f.theta_star), nb, el, vib)


def run_plain(a, tag, ck, start, gamma):
    f, params, theta, _ = g.family()
    nb = g.nbasis(g.RUNG)
    fm = FockMFG(f.model(f.theta_star), nb, gamma=gamma, cmode=g.CMODE)
    psi0 = _psi0(f, start, nb)
    t0 = time.time()
    if ck.path.exists():
        print(f"RESUME from checkpoint {ck.path}", flush=True)
    r = propagate_plain(fm, psi0, g.T_F, g.DT_F, bounds(g.RUNG), ckpt=ck, monitor=monitor_factory(t0))
    out = {"script": f"scripts/g6/runs.py {a.job}", "registration": "R7", "start": start, "gamma": gamma,
           "rung": g.RUNG, "nbasis": list(nb), "bounds": bounds(g.RUNG), "info": r.pop("info"),
           "wall_s_this_process": time.time() - t0}
    if a.job == "fd":
        out.update({"hi": a.hi, "h": g.H_FD[a.hi], "sign": a.sign})
    save(tag, out, ck, **r)


def run_tl(a, tag, ck):
    f, params, theta, dH = g.family()
    nb = g.nbasis(a.rung)
    il, ig = g.lambda_index(params), params.index(g.GAMMA_LABEL)
    cols = {"all": list(range(len(params))), "gl": [ig, il], "g": [ig]}[a.cols]
    fm = FockMFG(f.model(f.theta_star), nb, gamma=a.gamma_star, cmode=g.CMODE)
    tf = TangentG(fm, [dH[i] for i in cols])
    psi0 = _psi0(f, a.start, nb)
    n_sub = 1 if a.rung == g.RUNG else 2
    t0 = time.time()
    if ck.path.exists():
        print(f"RESUME from checkpoint {ck.path}", flush=True)
    r = propagate_tl_g(tf, psi0, g.T_F, g.DT_F, bounds(a.rung), ckpt=ck, monitor=monitor_factory(t0), n_sub=n_sub)
    out = {"script": "scripts/g6/runs.py tl", "registration": "R7", "start": a.start, "rung": a.rung,
           "nbasis": list(nb), "gamma_star": a.gamma_star, "columns": [params[i] for i in cols],
           "step_fs": g.DT_F / n_sub, "bounds": bounds(a.rung), "info": r.pop("info"),
           "wall_s_this_process": time.time() - t0}
    save(tag, out, ck, **r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["bounds", "plain0", "tl", "fd"])
    ap.add_argument("--rung", type=int, default=g.RUNG, choices=[g.RUNG, g.RUNG_CHECK])
    ap.add_argument("--start", choices=list(g.STARTS))
    ap.add_argument("--gamma-star", type=float, default=0.0)
    ap.add_argument("--cols", choices=["all", "gl", "g"], default="all")
    ap.add_argument("--hi", type=int, choices=range(len(g.H_FD)))
    ap.add_argument("--sign", type=int, choices=[1, -1])
    ap.add_argument("--ckpt-every-s", type=float, default=1800.0)
    a = ap.parse_args()
    require_helios()
    if a.job != "bounds":
        a.rung = a.rung if a.job == "tl" else g.RUNG
    tag = tag_of(a)
    if (g.MAN / f"g6_{tag}.json").exists():
        print(f"{tag} already done")
        return
    if a.job == "bounds":
        return run_bounds(a, tag)
    ck = make_ckpt(a, tag)
    if a.job == "plain0":
        return run_plain(a, tag, ck, "S2", 0.0)
    if a.job == "fd":
        return run_plain(a, tag, ck, a.start, a.sign * g.H_FD[a.hi])
    return run_tl(a, tag, ck)


if __name__ == "__main__":
    main()
