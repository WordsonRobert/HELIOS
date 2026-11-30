"""G5 GPU path (REGISTRATION.md R5): shared by the local CPU-JAX validation (scripts/g5/jax_validate.py) and the
Colab Stage B runner (scripts/g5/run_stageB_gpu.py). Runs outside the helios env (R5 exception, Stage B
only); every output records its own env.

Validation points (fixed in R5):
  ystar             theta*                                   V1: vs G5_cheb0 (helios_ref Chebyshev), max abs <= 1e-10
  fd:<tag>          the 3 G4 FD runs, theta recomputed       V2: vs their npz populations, max abs <= 1e-10
  dir:<d>           scale 0 directions 0, 40, 80, 120, 160   V3: D_jax vs D_expm, relative <= 1e-3
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

REF_FILE = g.MAN / "g5_gpu_ref.npz"
DIRECTIONS_SHA256 = "5895c3482b5a3e59c7602a269018a38fb8573704fc00a6469a3c7c01668d3e57"   # R5


def bounds():
    return tuple(json.loads((g.MAN / f"g4_G4P_tl_L{g.RUNG}_dt1.0.json").read_text())["bounds"])


def fd_theta(tag):
    """theta of a G4 FD run, recomputed exactly as scripts/g4/runs.py run_fd did; checked against its manifest."""
    f = g.fam()
    m = json.loads((g.MAN / f"g4_{tag}.json").read_text())
    h = f.fd_steps(g.g4c.FD_REL[m["ri"]])
    th = f.theta_star.copy()
    th[m["param"]] += m["sign"] * h[m["param"]]
    if float(h[m["param"]]) != m["h"] or m["rung"] != g.RUNG:
        raise RuntimeError(f"{tag}: recomputed step differs from its manifest")
    return th


def val_points(D=None):
    D = D if D is not None else g.load_directions()
    f = g.fam()
    pts = [("ystar", f.theta_star.copy())]
    pts += [(f"fd:{t}", fd_theta(t)) for t in g.JAX_VAL_FD]
    pts += [(f"dir:{d}", D["theta_star"] + D["dtheta"][0, d]) for d in g.JAX_VAL_DIRS]
    return pts


def stageB_points(D=None):
    D = D if D is not None else g.load_directions()
    return [(k, d, D["theta_star"] + D["dtheta"][k, d]) for k in g.STAGE_B for d in range(g.N_DIR)]


def env_record():
    import jax
    import jaxlib
    import scipy
    rec = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
           "jax": jax.__version__, "jaxlib": jaxlib.__version__, "prefix": sys.prefix,
           "platform": platform.platform(), "devices": [str(d) for d in jax.devices()],
           "backend": jax.default_backend(), "x64": bool(jax.config.read("jax_enable_x64")),
           "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        rec["nvidia_smi"] = q.stdout.strip()
        v = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        rec["cuda_version"] = v.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in v else None
    except Exception as e:                                     # CPU host
        rec["nvidia_smi"] = f"unavailable ({type(e).__name__})"
    rec["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=g.BENCH, capture_output=True,
                                       text=True).stdout.strip()
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!logs", ":!manifest",
                         ":!figures", ":!GATE_REPORT.md"], cwd=g.BENCH, capture_output=True, text=True)
    rec["git_worktree_clean"] = st.returncode == 0 and not st.stdout.strip()
    return rec


def auto_batch(cap):
    """Batch size from free device memory (R5): 85 % of the free bytes over the per-member estimate."""
    import jax
    from helios_ref.cheb_jax import bytes_per_member
    dim = g.fam().base.n_states * int(np.prod(g.fam().ladder[g.RUNG]))
    st = jax.devices()[0].memory_stats() or {}
    free = st.get("bytes_limit", 0) - st.get("bytes_in_use", 0)
    if free <= 0:
        return 1, {"note": "no device memory stats (CPU); batch 1"}
    b = max(1, min(cap, int(0.85 * free // bytes_per_member(dim))))
    return b, {"bytes_limit": st.get("bytes_limit"), "bytes_in_use": st.get("bytes_in_use"),
               "bytes_per_member_est": bytes_per_member(dim)}


class Propagator:
    """Compiled once per batch size; propagate(thetas) -> pops (n, 121, 2). Pads a short last batch with
    copies of its first member (padding results are discarded)."""

    def __init__(self, B):
        from helios_ref.cheb_jax import FockJaxBatch, make_propagator
        self.f = g.fam()
        self.B = B
        self.nb = self.f.ladder[g.RUNG]
        self.K = int(round(self.f.T_F / self.f.dt_F))
        self._FJ = FockJaxBatch
        fj = FockJaxBatch([self.f.model(self.f.theta_star)] * B, self.nb)
        self.fn, self.info = make_propagator(fj, bounds(), self.f.dt_F, self.K)
        self.psi0 = fj.initial_state(self.f.init_state)
        self.compiled = None

    def compile(self):
        t0 = time.time()
        fj = self._FJ([self.f.model(self.f.theta_star)] * self.B, self.nb)
        self.compiled = self.fn.lower(fj.Wcat, self.psi0).compile()
        return time.time() - t0

    def propagate(self, thetas):
        out = []
        for i in range(0, len(thetas), self.B):
            ths = list(thetas[i:i + self.B])
            n = len(ths)
            ths += [ths[0]] * (self.B - n)
            fj = self._FJ([self.f.model(t) for t in ths], self.nb)
            fn = self.compiled or self.fn
            P = np.asarray(fn(fj.Wcat, self.psi0))                  # (K+1, B, N)
            out.append(np.transpose(P, (1, 0, 2))[:n])
        return np.concatenate(out, axis=0)


def compare(yj: dict, ref_path=REF_FILE):
    """V1-V3 against the reference file. yj: label -> pops (121, 2)."""
    R = np.load(ref_path)
    S = g.SIGMA
    res = {"bars": g.JAX_BAR, "ref_file": str(ref_path), "ref_sha256": g.sha256_file(ref_path)}
    v1 = float(np.max(np.abs(yj["ystar"][1:] - R["cheb0"][1:])))
    res["V1"] = {"max_abs": v1, "pass": v1 <= g.JAX_BAR["y_star_abs"]}
    rows = []
    for t in g.JAX_VAL_FD:
        e = float(np.max(np.abs(yj[f"fd:{t}"][1:] - R[f"fd_{t}"][1:])))
        rows.append({"tag": t, "max_abs": e, "pass": e <= g.JAX_BAR["fd_abs"]})
    res["V2"] = {"rows": rows, "pass": all(r["pass"] for r in rows)}
    rows = []
    for d in g.JAX_VAL_DIRS:
        Dj = float(np.linalg.norm(yj[f"dir:{d}"][1:] - yj["ystar"][1:])) / S
        De = float(np.linalg.norm(R[f"expm_dir_{d}"][1:] - R["expm_ystar"][1:])) / S
        rows.append({"dir": d, "D_jax": Dj, "D_expm": De, "rel": abs(Dj - De) / De,
                     "pass": abs(Dj - De) / De <= g.JAX_BAR["D_rel"]})
    res["V3"] = {"rows": rows, "pass": all(r["pass"] for r in rows)}
    res["pass"] = bool(res["V1"]["pass"] and res["V2"]["pass"] and res["V3"]["pass"])
    return res
