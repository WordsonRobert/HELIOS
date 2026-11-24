"""G4 runs (REGISTRATION.md R4). One entry point, one job per call:

  tl     --family F --rung k [--big]                 method 2 (TL) at rung k, step 1 fs (0.5 fs with --big)
  fd     --family F --rung k --ri r --param i --sign s   method 1: one propagation at theta* +- h_i, rung k
  red    --reduced M2|G4P_red                        method 3 (torch) and method 2 on the same reduced basis
  so     --role ind|check                            G4S split-operator on the R3b box
  sofd   --ri r --param i --sign s                   G4S split-operator at theta* +- h_i (X_ind setting)
  expm   --rung k                                    G4P expm_multiply at rung k (X_ind or its check)
  expmfd --rung k --ri r --param i --sign s          G4P expm_multiply at theta* +- h_i

Checkpointing (user requirement 2026-11-24): every propagation job saves a resumable checkpoint at
benchmark_data/g4/ckpt/<tag>.npz at least every 30 min. A relaunch with the same arguments resumes from
it. The checkpoint fingerprint (arguments, thread settings, env, sha256 of the arithmetic sources) must
match, or the job refuses to resume. Launch-time quantities (TL spectral bounds) are saved in
ckpt/<tag>.launch.json and reused on resume. The manifest records the checkpoint summary and every resume.
--ckpt-every-steps / --abort-after-step exist only for the one-off checkpoint proof.

Writes data to benchmark_data/g4/<tag>.npz and manifest/g4_<tag>.json (env record per rule 0.8).
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

from helios_ref.checkpoint import Checkpoint, source_hash, thread_settings  # noqa: E402
from helios_ref.provenance import current_env, record, require_helios  # noqa: E402

MAN = c.BENCH / "manifest"
CKPT = c.DATA / "ckpt"
CTRL = ("ckpt_every_s", "ckpt_every_steps", "abort_after_step")


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sgn(s):
    return "p" if s > 0 else "m"


def tag_of(a):
    return _tag(a) + ("_CKPTPROOF" if a.proof else "")


def _tag(a):
    if a.job == "tl":
        return f"{a.family}_tl_L{a.rung}_dt{0.5 if a.big else 1.0}"
    if a.job == "fd":
        return f"{a.family}_fd_L{a.rung}_r{a.ri}_p{a.param}_{sgn(a.sign)}"
    if a.job == "red":
        return f"{a.reduced}_m2m3"
    if a.job == "so":
        return f"G4S_so_{a.role}"
    if a.job == "sofd":
        return f"G4S_sofd_r{a.ri}_p{a.param}_{sgn(a.sign)}"
    if a.job == "expm":
        return f"G4P_expm_L{a.rung}"
    return f"G4P_expmfd_L{a.rung}_r{a.ri}_p{a.param}_{sgn(a.sign)}"


def make_ckpt(a, tag):
    args = {k: v for k, v in vars(a).items() if k not in CTRL}
    env = current_env()
    fp = {"tag": tag, "args": args, "threads": thread_settings(), "source_sha256": source_hash(),
          "env": {k: env[k] for k in ("python", "numpy", "scipy", "prefix")},
          "ckpt_every_steps": a.ckpt_every_steps}
    return Checkpoint(CKPT / f"{tag}.npz", fp, every_s=a.ckpt_every_s, every_steps=a.ckpt_every_steps,
                      abort_after_step=a.abort_after_step)


def launch_value(tag, compute):
    """A launch-time value, saved beside the checkpoint so a resume reuses it exactly."""
    p = CKPT / f"{tag}.launch.json"
    if p.exists():
        return json.loads(p.read_text())["value"], True
    v = compute()
    CKPT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"value": v}))
    return v, False


def save(tag, out, ck=None, **arrays):
    c.DATA.mkdir(parents=True, exist_ok=True)
    npz = c.DATA / f"{tag}.npz"
    np.savez(npz, **arrays)
    out.update({"data": str(npz), "maxrss_MB": rss(), "source_sha256": source_hash(), "threads": thread_settings()})
    if ck is not None:
        out["checkpoint"] = ck.summary()
        out["resumed"] = bool(out["checkpoint"]["resumes"])
    out.update(record())
    (MAN / f"g4_{tag}.json").write_text(json.dumps(out, indent=1))
    if ck is not None:                                       # results are safe: drop the checkpoint
        ck.remove()
        lp = CKPT / f"{tag}.launch.json"
        if lp.exists():
            lp.unlink()
    print(json.dumps({k: v for k, v in out.items() if k not in ("env",)}, indent=1, default=str), flush=True)


def monitor_factory(t0):
    last = [time.time()]

    def mon(t, p):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"  t={t:8.3f} fs  P={np.round(p, 5).tolist()}  wall {time.time() - t0:.0f} s", flush=True)
    return mon


def announce(ck):
    if ck.path.exists():
        print(f"RESUME from checkpoint {ck.path}", flush=True)


def run_tl(a, tag, ck):
    from helios_ref.tangent import propagate_tl
    f = c.FAMILIES[a.family]()
    nb = f.ladder[a.rung]
    step = 0.5 if a.big else 1.0
    t0 = time.time()
    fmf, tf = c.tangent_for(f, nb)
    bounds, reused = launch_value(tag, lambda: list(fmf.spectral_bounds()))
    print(f"{a.family} TL L{a.rung} {nb} dim {fmf.dim} step {step} bounds {bounds}{' (saved at launch)' if reused else ''}"
          f" setup {time.time()-t0:.0f} s", flush=True)
    announce(ck)
    t, pops, J, info = propagate_tl(tf, f.init_state, f.T_F, step, f.dt_F, tuple(bounds),
                                    monitor=monitor_factory(t0), ckpt=ck)
    save(tag, {"script": "scripts/g4/runs.py tl", "registration": "R4", "family": a.family, "rung": a.rung,
               "nbasis": list(nb), "dim": fmf.dim, "step": step, "dt_out": f.dt_F, "T_F": f.T_F,
               "params": [p[2] for p in f.params], "theta_star": f.theta_star.tolist(), "bounds": bounds,
               "info": info, "wall_s_this_process": time.time() - t0}, ck, times=t, pops=pops, J=J)


def run_fd(a, tag, ck):
    from helios_ref.cheb import FockMF, propagate_segments
    f = c.FAMILIES[a.family]()
    nb = f.ladder[a.rung]
    ref = json.loads((MAN / f"g4_{a.family}_tl_L{a.rung}_dt1.0.json").read_text())
    bounds = tuple(ref["bounds"])                           # theta* bounds of this basis (R4)
    h = f.fd_steps(c.FD_REL[a.ri])
    th = f.theta_star.copy()
    th[a.param] += a.sign * h[a.param]
    t0 = time.time()
    fmf = FockMF(f.model(th), nb)
    announce(ck)
    t, p, _, _, info = propagate_segments(fmf, fmf.initial_state(f.init_state), [(f.T_F, f.dt_F)],
                                          bounds=bounds, monitor=monitor_factory(t0), ckpt=ck)
    save(tag, {"script": "scripts/g4/runs.py fd", "registration": "R4", "family": a.family, "rung": a.rung,
               "nbasis": list(nb), "ri": a.ri, "rel": c.FD_REL[a.ri], "param": a.param, "sign": a.sign,
               "h": float(h[a.param]), "bounds": list(bounds), "step": f.dt_F, "info": info,
               "wall_s_this_process": time.time() - t0}, ck, times=t, pops=p)


def run_red(a, tag, ck):
    from helios_ref.jac_torch import jacobian_dense
    from helios_ref.tangent import propagate_tl
    import torch
    torch.set_num_threads(8)
    f = c.g4p() if a.reduced == "G4P_red" else c.m2()
    nb = c.REDUCED[a.reduced]
    K = int(round(f.T_F / f.dt_F))
    t0 = time.time()
    fmf, tf = c.tangent_for(f, nb)
    bounds = fmf.spectral_bounds()
    t, pops2, J2, info = propagate_tl(tf, f.init_state, f.T_F, f.dt_F, f.dt_F, bounds)
    t2 = time.time() - t0
    H0, Vs, psi0 = c.dense_family(f, nb)
    y3, J3 = jacobian_dense(H0, Vs, f.theta_star, psi0, f.base.n_states, f.dt_F, K)
    save(tag, {"script": "scripts/g4/runs.py red", "registration": "R4", "model": a.reduced, "nbasis": list(nb),
               "dim": fmf.dim, "params": [p[2] for p in f.params], "tl_info": info, "wall_tl_s": t2,
               "wall_s": time.time() - t0, "torch": torch.__version__},
         None, times=t[1:], y2=pops2[1:], J2=J2[1:], y3=y3, J3=J3)


def _so(fam, theta, big, t0, ck):
    from helios_ref.grid_so import GridSO
    box = json.loads((MAN / "g4_box_G4S.json").read_text())
    npts = box["npts_big"] if big else box["npts"]
    dt = 0.0025 if big else 0.005
    g = GridSO(fam.model(theta), npts, box=[tuple(b) for b in box["box"]], lean=True)
    psi0 = g.gaussian_state(np.eye(fam.base.n_states)[fam.init_state])
    every = int(round(fam.dt_F / dt))
    print(f"G4S SO grid {npts} dt {dt} every {every} setup {time.time()-t0:.0f} s, maxrss {rss():.0f} MB", flush=True)
    announce(ck)
    tt, pops, edge, _ = g.propagate_lean(psi0, [(fam.T_F, dt, every)], monitor=monitor_factory(t0), ckpt=ck)
    return tt, pops, edge, g, npts, dt


def run_so(a, tag, ck):
    f = c.g4s()
    t0 = time.time()
    tt, pops, edge, g, npts, dt = _so(f, f.theta_star, a.role == "check", t0, ck)
    save(tag, {"script": "scripts/g4/runs.py so", "registration": "R4 (box R3b)", "role": a.role, "npts": npts,
               "dt": dt, "edge_norm_max": edge, "edge_by_end": g.edge_by_end,
               "max_norm_dev": float(np.max(np.abs(pops.sum(1) - 1))), "wall_s_this_process": time.time() - t0},
         ck, times=tt, pops=pops)


def run_sofd(a, tag, ck):
    f = c.g4s()
    h = f.fd_steps(c.FD_REL[a.ri])
    th = f.theta_star.copy()
    th[a.param] += a.sign * h[a.param]
    t0 = time.time()
    tt, pops, edge, g, npts, dt = _so(f, th, False, t0, ck)
    save(tag, {"script": "scripts/g4/runs.py sofd", "registration": "R4", "ri": a.ri, "rel": c.FD_REL[a.ri],
               "param": a.param, "sign": a.sign, "h": float(h[a.param]), "npts": npts, "dt": dt,
               "edge_norm_max": edge, "wall_s_this_process": time.time() - t0}, ck, times=tt, pops=pops)


def _expm(f, theta, rung, t0, ck):
    from helios_ref.expm_ind import populations_expm
    K = int(round(f.T_F / f.dt_F))
    announce(ck)
    pops, info = populations_expm(f.model(theta), f.ladder[rung], f.init_state, f.dt_F, K, ckpt=ck,
                                  monitor=monitor_factory(t0))
    print(f"G4P expm L{rung} dim {info['dim']} nnz {info['nnz']} wall {time.time()-t0:.0f} s", flush=True)
    return f.dt_F * np.arange(K + 1), pops, info


def run_expm(a, tag, ck):
    f = c.g4p()
    t0 = time.time()
    tt, pops, info = _expm(f, f.theta_star, a.rung, t0, ck)
    save(tag, {"script": "scripts/g4/runs.py expm", "registration": "R4", "rung": a.rung,
               "nbasis": list(f.ladder[a.rung]), **info, "wall_s_this_process": time.time() - t0},
         ck, times=tt, pops=pops)


def run_expmfd(a, tag, ck):
    f = c.g4p()
    h = f.fd_steps(c.FD_REL[a.ri])
    th = f.theta_star.copy()
    th[a.param] += a.sign * h[a.param]
    t0 = time.time()
    tt, pops, info = _expm(f, th, a.rung, t0, ck)
    save(tag, {"script": "scripts/g4/runs.py expmfd", "registration": "R4", "rung": a.rung, "ri": a.ri,
               "rel": c.FD_REL[a.ri], "param": a.param, "sign": a.sign, "h": float(h[a.param]), **info,
               "wall_s_this_process": time.time() - t0}, ck, times=tt, pops=pops)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["tl", "fd", "red", "so", "sofd", "expm", "expmfd"])
    ap.add_argument("--family", choices=list(c.FAMILIES))
    ap.add_argument("--rung", type=int)
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--ri", type=int)
    ap.add_argument("--reduced", choices=list(c.REDUCED))
    ap.add_argument("--role", choices=["ind", "check"])
    ap.add_argument("--param", type=int)
    ap.add_argument("--sign", type=int, choices=[1, -1])
    ap.add_argument("--ckpt-every-s", type=float, default=1800.0)
    ap.add_argument("--ckpt-every-steps", type=int, default=None, help="checkpoint proof only")
    ap.add_argument("--abort-after-step", type=int, default=None, help="checkpoint proof only")
    ap.add_argument("--proof", action="store_true", help="checkpoint proof: write under a *_CKPTPROOF tag")
    return ap


def main():
    require_helios()
    a = parser().parse_args()
    tag = tag_of(a)
    if (MAN / f"g4_{tag}.json").exists():
        sys.exit(f"{tag}: manifest exists; refusing to overwrite a finished run")
    ck = make_ckpt(a, tag)
    {"tl": run_tl, "fd": run_fd, "red": run_red, "so": run_so, "sofd": run_sofd, "expm": run_expm,
     "expmfd": run_expmfd}[a.job](a, tag, ck)


if __name__ == "__main__":
    main()
