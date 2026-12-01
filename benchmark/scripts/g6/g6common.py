"""Shared G6 definitions (REGISTRATION.md R1 §G6 and set-up R7). Nothing here depends on a G6 result.

Model: G4P (pyrazine G3a, Worth, Meyer & Cederbaum 1996) at theta*, plus gamma * Q_c^2 (x) sigma_x with
Q_c = nu10a (the b1g coupling mode), gamma* = 0. theta has 10 entries, enumerated explicitly: G4P's 9 (E_S1,
E_S2, kappa_S1/S2 on 6a, 1, 9a, lambda on 10a) and gamma_nu10a = 0.0. No "nonzero parameters only" helper.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
MAN = BENCH / "manifest"
DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))
DATA = DATA_ROOT / "g6"


def _load(gate, name="common"):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"{gate}_{name}", BENCH / "scripts" / gate / f"{name}.py")
    mod = sys.modules.get(f"{gate}_{name}")
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{gate}_{name}"] = mod
        spec.loader.exec_module(mod)
    return mod


g4c = _load("g4")
SIGMA = g4c.SIGMA                                   # 0.01, the G4 noise (absolute units of every observable)
CMODE = 0                                           # nu10a is mode 0 of G3a/G4P
T_F, DT_F = 120.0, 1.0                              # G4P window and sampling
RUNG = 3                                            # G4P s_ref (G4: L3 = (33, 45, 33, 23))
RUNG_CHECK = 4                                      # descriptive basis check (L4, step 0.5 fs)
GAMMA_LABEL = "gamma_nu10a"
H_FD = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7]   # absolute gamma steps, eV
S_ONSET = [1e-3, 3e-3, 1e-2, 3e-2]                  # gamma* for the quadratic-onset check (case a), eV
GAMMA_BOUNDS = [-3e-2, 0.0, 3e-2]                   # spectral bounds = union over these gamma (covers |gamma| <= 3e-2)

ZERO_TL_REL = 1e-12                                 # R1: |dy/dgamma|_TL <= 1e-12 max|dy/dlambda|
ROUNDOFF_DY = 1e-12                                 # R7: FD "reaches round-off": max|y(+h) - y(-h)| <= 1e-12
FD_SLOPE_MIN = 1.8                                  # R7: FD "decreases as O(h^2)": slope over the 3 largest h
AGREE_BAR = 1e-5                                    # R7: nonzero cases, min_h max|J_FD - J_TL| / max|J_TL| (G4.2 bar)
ONSET_SLOPE = (1.8, 2.2)                            # descriptive: I_gg proportional to s^2
PARITY_BAR = 1e-12                                  # R7 STOP rule against G4P y(theta*) (G5_cheb0)

# initial states: electronic coefficients (S1, S2) and the vibrational spec per mode (10a, 6a, 1, 9a)
STARTS = {
    "S2": ((0.0, 1.0), [0, 0, 0, 0]),
    "S1": ((1.0, 0.0), [0, 0, 0, 0]),
    "SUP": ((1.0, 1.0), [0, 0, 0, 0]),                      # normalised by fock.initial_state
    "S2n1": ((0.0, 1.0), [1, 0, 0, 0]),                     # one quantum in nu10a
    "S2coh": ((0.0, 1.0), [("coherent", 1.0), 0, 0, 0]),    # coherent state, <Q_10a> = 1.0 (alpha = 1/sqrt 2)
}
# case -> (start, observable)
CASES = {
    "a": ("S2", "pops"), "b": ("S1", "pops"), "c": ("SUP", "pops"), "d1": ("S2n1", "pops"),
    "d2": ("S2coh", "pops"), "e1": ("S2", "rerho"), "e2": ("S2", "auto"),
}
CASE_TEXT = {
    "a": "|S2>|0>, populations", "b": "|S1>|0>, populations", "c": "(|S1>+|S2>)/sqrt2 |0>, populations",
    "d1": "|S2> x |1>_10a, populations", "d2": "|S2> x coherent(<Q_10a> = 1.0), populations",
    "e1": "Re rho_12(t) from |S2>|0>", "e2": "|<psi0|psi(t)>|^2 from |S2>|0>",
}
# pre-registered predictions, label (c), from Pi = (Q_c -> -Q_c) (x) sigma_z (R1 for a, b, c, d1, d2, e1; R7 for e2)
PREDICTION = {"a": "zero", "b": "zero", "c": "nonzero", "d1": "zero", "d2": "nonzero", "e1": "nonzero", "e2": "zero"}


def family():
    """(G4P ParamFamily, params10, theta10, dH list for TangentG). gamma is the last entry, value 0.0."""
    from helios_ref.g6ext import SIGMA_X
    f = g4c.g4p()
    params = [p[2] for p in f.params] + [GAMMA_LABEL]
    theta = np.concatenate([f.theta_star, [0.0]])
    dH = [f.dH_elec(i) for i in range(len(f.params))] + [("Q2", CMODE, SIGMA_X)]
    return f, params, theta, dH


def lambda_index(params):
    return params.index("lambda_nu10a")


def nbasis(rung):
    return g4c.g4p().ladder[rung]


def tag_tl(start, rung=RUNG, gamma_star=0.0, cols="all"):
    s = "" if gamma_star == 0.0 else f"_gs{gamma_star:.0e}"
    return f"G6_tl_{start}_L{rung}_{cols}{s}"


def tag_fd(start, hi, sign):
    return f"G6_fd_{start}_h{hi}_{'p' if sign > 0 else 'm'}"


TAG_PLAIN0 = "G6_plain_S2_g0"                         # parity run: plain Chebyshev at gamma = 0 from |S2>


def tag_bounds(rung):
    return f"G6_bounds_L{rung}"
