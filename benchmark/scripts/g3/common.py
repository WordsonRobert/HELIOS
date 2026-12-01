"""Shared G3 definitions (REGISTRATION.md R3). Nothing here depends on a result.

Two published two-state pyrazine LVC models, both written in the reference
convention H = sum_j w_j (a_j^+ a_j + 1/2) + W0 + sum_j W1[j] Q_j (eV, fs,
dimensionless Q), state 0 = S1, state 1 = S2; initial state S2 (x) |0...0>.

G3a  G. A. Worth, H.-D. Meyer, L. S. Cederbaum, J. Chem. Phys. 105, 4412 (1996),
     doi:10.1063/1.472327. Table I (p. 4414), Eq. (10): H = sum w/2(-d2+Q2)
     + diag(-D, +D) + lam Q10a sx + sum_T Q_T diag(k1, k2). Modes (10a, 6a, 1, 9a).
G3b  R. Schneider, W. Domcke, Chem. Phys. Lett. 150, 235 (1988),
     doi:10.1016/0009-2614(88)80034-4. Table 1 (p. 237), Eq. (1a,b):
     H = [[E1 + H0 + sum k1 Q, lam Q10a], [lam Q10a, E2 + H0 + sum k2 Q]].
     Modes (10a, 1, 6a). Values in parentheses in Table 1 (ref. [14]) are NOT used.
The w/2(-d2 + Q2) kinetic+harmonic term is w(a^+a + 1/2), so no conversion is needed.
"""
import os
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
DATA = DATA_ROOT / "g3"
S1, S2 = 0, 1

MODELS = {
    "G3a": dict(modes=["10a", "6a", "1", "9a"],
                omega=[0.0936, 0.0740, 0.1273, 0.1568],
                kappa1=[0.0, -0.0964, 0.0470, 0.1594],
                kappa2=[0.0, 0.1194, 0.2012, 0.0484],
                lam=[0.1825, 0.0, 0.0, 0.0],
                E=[-0.4617, 0.4617],
                source="Worth, Meyer, Cederbaum, JCP 105, 4412 (1996), doi:10.1063/1.472327, Table I p. 4414, Eq. (10)"),
    "G3b": dict(modes=["10a", "1", "6a"],
                omega=[0.118, 0.126, 0.074],
                kappa1=[0.0, 0.037, -0.105],
                kappa2=[0.0, -0.254, 0.149],
                lam=[0.262, 0.0, 0.0],
                E=[3.94, 4.84],
                source="Schneider, Domcke, CPL 150, 235 (1988), doi:10.1016/0009-2614(88)80034-4, Table 1 p. 237, Eq. (1)"),
}


def load_model(name):
    import sys
    sys.path.insert(0, str(BENCH))
    from helios_ref.model import lvc_two_state
    p = MODELS[name]
    m = lvc_two_state(p["omega"], p["E"], p["kappa1"], p["kappa2"], p["lam"], note=f"{name}: {p['source']}")
    m.mode_labels = ["nu" + s for s in p["modes"]]
    return m


# ---- registered settings (REGISTRATION.md R3) --------------------------------
LADDER = {"G3a": {1: (20, 28, 20, 14), 2: (26, 36, 26, 18), 3: (33, 45, 33, 23), 4: (42, 57, 42, 29)},
          "G3b": {1: (21, 16, 26), 2: (27, 21, 33), 3: (34, 27, 42), 4: (43, 34, 53)}}
T_END = {"G3a": 120.0, "G3b": 1200.0}
DT_REF = {"G3a": 0.1, "G3b": 0.5}            # Fock output/step spacing of s_ref; s_big halves it
SO_DT = {"G3a": (0.1, 0.05), "G3b": (0.05, 0.025)}   # (X_ind, check)
TOL = {"G3a.1": 0.03, "G3a.2": 0.03, "G3a.3": None, "G3b": 0.05}
BAR = {"G3a.1": 0.01, "G3a.2": 0.01, "G3a.3": 0.01, "G3b": 0.05 / 3}
TARGET = {"G3a.1": 0.14, "G3a.2": 0.48, "G3a.3": 0.20, "G3b": 0.3}
SCORED = {"G3a": ["G3a.1", "G3a.2", "G3a.3"], "G3b": ["G3b"]}


def _w(t, lo, hi):
    return (t >= lo - 1e-9) & (t <= hi + 1e-9)


def quantities(model, t, P2):
    """Scored quantities on the given output grid (no interpolation), plus diagnostics."""
    t, P2 = np.asarray(t), np.asarray(P2)
    if model == "G3a":
        w1 = _w(t, 0, 70); i1 = np.argmin(np.where(w1, P2, np.inf))
        w2 = _w(t, 70, 100); i2 = np.argmax(np.where(w2, P2, -np.inf))
        w3 = _w(t, t[i2], 120); i3 = np.argmin(np.where(w3, P2, np.inf))
        return {"G3a.1": float(P2[i1]), "G3a.2": float(P2[i2]), "G3a.3": float(P2[i3]),
                "diag": {"t_m1": float(t[i1]), "t_p": float(t[i2]), "t_m3": float(t[i3])}}
    w = _w(t, 600, 1200)
    below = np.where(P2 < 0.5)[0]
    return {"G3b": float(P2[w].mean()),
            "diag": {"n_samples_600_1200": int(w.sum()),
                     "t_first_P2_below_0.5": float(t[below[0]]) if below.size else None}}


def on_grid(t, P, dt):
    k = np.where(np.abs(t / dt - np.round(t / dt)) < 1e-6)[0]
    return t[k], P[k]
