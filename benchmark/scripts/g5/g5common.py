"""Shared G5 definitions (REGISTRATION.md G5 (R1) and set-up R5). Nothing here depends on a G5 result.

G5 runs on G4P exactly (pyrazine G3a, 9 parameters, |S2>|0000>, T_F = 120 fs, dt = 1 fs, y = (P_S1, P_S2)
at t_k = 1..120 fs, 240 entries, sigma = 0.01). I(theta*) is G4's I_s_ref (tangent-linear at L3), read
from manifest/g4.json and checked against the sha256 recorded in R5.

Directions: 8 scales x 200 directions, numpy default_rng(20261120 + scale index), scale index 0..7 in the
registered order; u = g / |g| with g = rng.standard_normal((200, 9)) (one call per scale); delta theta
= eps s u with s_i = |theta*_i| (0.01 if theta*_i == 0; no G4P parameter is 0). Saved by
`write_directions` to manifest/g5_directions.npz with a byte-deterministic zip writer (fixed timestamps,
no compression), so the file regenerates byte-identically (pytest tests/gate/test_g5_setup.py).
"""
from __future__ import annotations

import os
import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
MAN = BENCH / "manifest"
DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
DATA = DATA_ROOT / "g5"
G4DATA = DATA_ROOT / "g4"
sys.path.insert(0, str(BENCH))


def _load(gate, name="common"):
    spec = importlib.util.spec_from_file_location(f"{gate}_{name}", BENCH / "scripts" / gate / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                     # dataclasses look the module up while it executes
    spec.loader.exec_module(mod)
    return mod


g4c = _load("g4")

# ---------------------------------------------------------------- registered (R1 G5)
SCALES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
N_DIR = 200
SEED0 = 20261120                       # direction seed = SEED0 + scale index
SIGMA = g4c.SIGMA                      # 0.01, the G4 value
S_ZERO = 0.01                          # s_i when theta*_i == 0
BAR = {"rho": 0.99, "rho_ci_lo": 0.98, "ratio_lo": 0.99, "ratio_hi": 1.01,
       "breakdown_ratio_lo": 0.9, "breakdown_ratio_hi": 1.1, "breakdown_rho": 0.9}

# ---------------------------------------------------------------- fixed by R5 (set-up)
N_BOOT = 2000
BOOT_SEED = 20261120                   # fresh default_rng(BOOT_SEED) per scale
STAGE_A = [0, 1]                       # scale indices: 1e-4, 3e-4 (scored, local, expm_multiply)
STAGE_B = [2, 3, 4, 5, 6, 7]           # descriptive, GPU Chebyshev (JAX)
RUNG = 3                               # G4P s_ref
CHEB_SPOT = list(range(0, 200, 20))    # scale 0 directions run with the Chebyshev reference as well
CHEB_SPOT_BAR = 1e-3                   # |D_expm - D_cheb| / D_cheb, all 10, else Stage A BLOCKED
PRECISION_FACTOR = 100.0               # any scored |dy|_2 < 100 x noise floor -> Stage A BLOCKED
JAX_VAL_DIRS = [0, 40, 80, 120, 160]   # scale 0 directions for the GPU-path D_dyn validation
JAX_VAL_FD = ["G4P_fd_L3_r0_p0_p", "G4P_fd_L3_r4_p4_m", "G4P_fd_L3_r8_p8_p"]   # saved G4 FD runs
JAX_BAR = {"y_star_abs": 1e-10, "fd_abs": 1e-10, "D_rel": 1e-3}
I_SHA256 = "19a1671d65f7cafb34ea1b4c259f9e2480084a4e79c78e4a6310d913f6d90200"  # float64 C-order bytes
G4_Y0_TAG = "G4P_expm_L3"             # G4's expm y(theta*) at L3, reused (settings identical, R5)


def fam():
    return g4c.g4p()


def s_vector(theta_star):
    th = np.asarray(theta_star, float)
    return np.where(th == 0.0, S_ZERO, np.abs(th))


def directions():
    """dict of the direction arrays (all deterministic from the registered seeds)."""
    f = fam()
    th = f.theta_star
    s = s_vector(th)
    P = th.size
    u = np.empty((len(SCALES), N_DIR, P))
    for k in range(len(SCALES)):
        rng = np.random.default_rng(SEED0 + k)
        g = rng.standard_normal((N_DIR, P))
        u[k] = g / np.linalg.norm(g, axis=1, keepdims=True)
    eps = np.array(SCALES)
    dtheta = eps[:, None, None] * s[None, None, :] * u
    return {"eps": eps, "seeds": np.array([SEED0 + k for k in range(len(SCALES))], dtype=np.int64),
            "theta_star": th, "s": s, "u": u, "dtheta": dtheta,
            "params": np.array([p[2] for p in f.params])}


def _npy_bytes(a):
    b = io.BytesIO()
    np.lib.format.write_array(b, np.ascontiguousarray(a), allow_pickle=False)
    return b.getvalue()


def write_npz_deterministic(path, arrays: dict):
    """An .npz (loadable by np.load) whose bytes depend only on the arrays: sorted names, fixed zip
    timestamps, no compression."""
    path = Path(path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, _npy_bytes(arrays[name]))
    path.write_bytes(buf.getvalue())
    return sha256_file(path)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


DIR_FILE = MAN / "g5_directions.npz"
SETUP_FILE = MAN / "g5_setup.json"


def load_directions(verify=True):
    if verify:
        want = json.loads(SETUP_FILE.read_text())["directions_sha256"]
        got = sha256_file(DIR_FILE)
        if got != want:
            raise RuntimeError(f"g5_directions.npz sha256 {got} != registered {want}")
    with np.load(DIR_FILE, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def I_star():
    """G4's I_s_ref for G4P (tangent-linear at L3), checked against the R5 sha256."""
    g4 = json.loads((MAN / "g4.json").read_text())["G4P"]
    if g4.get("verdict") != "PASS" or g4.get("s_ref_rung") != RUNG:
        raise RuntimeError("G4P is not PASS at s_ref = L3; G5 cannot use its I")
    I = np.ascontiguousarray(np.array(g4["I_s_ref"], dtype=np.float64))
    h = hashlib.sha256(I.tobytes()).hexdigest()
    if h != I_SHA256:
        raise RuntimeError(f"I_s_ref sha256 {h} != registered {I_SHA256}")
    return I


def theta(scale, d, D=None):
    D = D or load_directions()
    return D["theta_star"] + D["dtheta"][scale, d]


# ---------------------------------------------------------------- job tags
def tag_expm(scale, d):
    return f"G5_expm_s{scale}_d{d:03d}"


def tag_cheb(scale, d):
    return f"G5_cheb_s{scale}_d{d:03d}"


TAG_EXPM0_REP = "G5_expm0_rep"          # repeat of G4's G4P_expm_L3 (noise floor)
TAG_CHEB0 = "G5_cheb0"                  # plain Chebyshev at theta*, L3 (reference for D_cheb)
TAG_CHEB0_REP = "G5_cheb0_rep"          # R5a: one re-run of y_cheb(theta*) on PARAM Rudra (noise floor (a))

# ---------------------------------------------------------------- R5a (2026-11-30): PARAM Rudra, Chebyshev
PARAM_MAN = MAN / "g5_param"            # cluster manifests, copied back from PARAM Rudra
PARAM_DATA = DATA.parent / "g5_param"   # their npz files, copied back (resolved by file name, sha256 checked)
FLOOR_B = 7.82e-8                       # R5 floor (b): |y_expm(L3) - y_expm(L4)|_2 from G4, unchanged
PARITY_BAR = 1e-12                      # R5a: cluster vs laptop, max abs over all populations
PARITY_FD = ["G4P_fd_L3_r0_p0_p", "G4P_fd_L3_r4_p4_m"]
N_TOP_DEV = 5                           # directions per scale with the largest |log(FRHM / D_dyn)| (descriptive)


def array_task(i):
    """R5a array index -> (scale index, direction): scored scales first."""
    return i // N_DIR, i % N_DIR
