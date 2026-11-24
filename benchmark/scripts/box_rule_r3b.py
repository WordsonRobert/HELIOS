"""STANDING split-operator box rule R3b (REGISTRATION.md R3b, user-approved 2026-11-24).
Uses the model and the initial state only, never a propagation result.

Per mode j:
  (a) the classically accessible region on the LOWER ADIABATIC surface at the
      initial-state energy + 0.5 eV:
        V_low(Q) = lowest eigenvalue of W(Q) + sum_k w_k Q_k^2 / 2,
        E0       = <psi0|H|psi0>  (|n>|0..0>: W0[n,n] + sum_k w_k/2 + sum_k W2[k,k,n,n]/2),
        A_j      = { Q_j : min over the other modes of V_low <= E0 + 0.5 eV }  (all wells, union),
      found by scanning Q_j on a 0.05 grid over [-SCAN, SCAN], minimising V_low over the
      other modes at each Q_j (multi-start + warm start), and root-finding the edges;
  (b) a tail margin of 5 initial-wavepacket widths (ground-state amplitude exp(-Q^2/2):
      width 1 in Q, as in R3/R3a) applied to the region in (a):
        box_j = [floor(min A_j - 5), ceil(max A_j + 5)].
  Grid spacing (carried over from R3 in the same form, so the momentum range matches):
        p_j = sqrt(2 (E0 + 0.5 - V_min) / w_j),  V_min = global min of V_low,
        n_j >= L_j (p_j + 5) / pi, rounded up to an even 2^a 3^b 5^c;
  check grid: n_big_j >= 1.25 n_j, same rounding (rule 0.3'(i)).
Edge-norm bar stays 1e-6; a leak is BLOCKED and reported, with no automatic enlargement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from helios_ref.model import VibronicModel  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402

DE_CAP = 0.5     # eV above the initial-state energy
M_TAIL = 5.0     # initial-wavepacket widths
SCAN = 40.0
DX = 0.05


def smooth(n):
    n = int(np.ceil(n))
    while True:
        if n % 2 == 0:
            k = n
            for p in (2, 3, 5):
                while k % p == 0:
                    k //= p
            if k == 1:
                return n
        n += 1


def _vlow_factory(m: VibronicModel):
    W0 = m.W0.real if m.is_real else m.W0
    W1 = m.W1.real if m.is_real else m.W1
    W2 = m.W2.real if m.is_real else m.W2
    w = m.omega
    has_w2 = bool(np.any(W2))
    eye = np.eye(m.n_states)

    def vlow(Q):
        Q = np.asarray(Q, float)
        W = W0 + np.tensordot(Q, W1, axes=(0, 0))
        if has_w2:
            W = W + np.einsum("j,k,jkab->ab", Q, Q, W2)
        W = W + 0.5 * float(np.sum(w * Q ** 2)) * eye
        return float(np.linalg.eigvalsh(W)[0])
    return vlow


def initial_energy(m: VibronicModel, n: int) -> float:
    W2d = np.einsum("kkab->ab", m.W2).real
    return float(m.W0[n, n].real + 0.5 * m.omega.sum() + 0.5 * W2d[n, n])


def _starts(m: VibronicModel):
    """Diabatic minima -kappa_a/w of every state, and the origin."""
    w = m.omega
    out = [np.zeros(m.n_modes)]
    for a in range(m.n_states):
        out.append(-m.W1[:, a, a].real / w)
    return out


def profile(m, vlow, j, x, starts, warm=None):
    """min over the other modes of V_low with Q_j = x; returns (value, argmin of the others)."""
    others = [k for k in range(m.n_modes) if k != j]
    if not others:
        return vlow(np.array([x])), np.zeros(0)

    def f(y):
        Q = np.empty(m.n_modes)
        Q[j] = x
        Q[others] = y
        return vlow(Q)
    cands = [s[others] for s in starts] + ([warm] if warm is not None else [])
    best = (np.inf, None)
    for y0 in cands:
        r = minimize(f, y0, method="BFGS", options={"gtol": 1e-9})
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    return best


def rule(m: VibronicModel, n_init: int, label: str):
    vlow = _vlow_factory(m)
    E0 = initial_energy(m, n_init)
    Ecap = E0 + DE_CAP
    starts = _starts(m)
    vmin = min(minimize(vlow, s, method="BFGS", options={"gtol": 1e-10}).fun for s in starts)
    res = {"label": label, "E0_initial_state": E0, "E_cap": Ecap, "V_min_lower_adiabatic": float(vmin),
           "modes": {}}
    for j in range(m.n_modes):
        xs = np.arange(-SCAN, SCAN + DX / 2, DX)
        vals, warm = np.empty_like(xs), None
        # sweep outward from 0 in both directions so the warm start follows the valley
        i0 = int(np.argmin(np.abs(xs)))
        for order in (range(i0, len(xs)), range(i0, -1, -1)):
            warm = None
            for i in order:
                vals[i], warm = profile(m, vlow, j, xs[i], starts, warm)
        inside = np.where(vals <= Ecap)[0]
        if inside.size == 0:
            raise RuntimeError(f"{label} mode {j}: no accessible point")
        if inside[0] == 0 or inside[-1] == len(xs) - 1:
            raise RuntimeError(f"{label} mode {j}: accessible region reaches the scan edge +-{SCAN}")
        g = lambda x: profile(m, vlow, j, x, starts)[0] - Ecap
        lo = brentq(g, xs[inside[0] - 1], xs[inside[0]], xtol=1e-6)
        hi = brentq(g, xs[inside[-1]], xs[inside[-1] + 1], xtol=1e-6)
        n_wells = int(np.sum(np.diff(inside) > 1)) + 1          # disconnected stretches along Q_j
        box = [float(np.floor(lo - M_TAIL)), float(np.ceil(hi + M_TAIL))]
        p = float(np.sqrt(2 * (Ecap - vmin) / m.omega[j]))
        n = smooth((box[1] - box[0]) * (p + M_TAIL) / np.pi)
        res["modes"][m.mode_labels[j] if m.mode_labels else str(j)] = {
            "accessible_lo": lo, "accessible_hi": hi, "stretches_along_axis": n_wells,
            "box": box, "p_max": p, "npts": n, "npts_big": smooth(1.25 * n)}
    res["box"] = [v["box"] for v in res["modes"].values()]
    res["npts"] = [v["npts"] for v in res["modes"].values()]
    res["npts_big"] = [v["npts_big"] for v in res["modes"].values()]
    res["grid_points"] = int(np.prod(res["npts"]))
    res["grid_points_big"] = int(np.prod(res["npts_big"]))
    return res


def contains(box_new, box_old):
    return all(a <= c and b >= d for (a, b), (c, d) in zip(box_new, box_old))


def main():
    require_helios()
    sys.path.insert(0, str(BENCH / "scripts" / "g3"))
    import common as g3c                                    # noqa: E402
    sys.path.pop(0)
    sys.modules.pop("common")
    sys.path.insert(0, str(BENCH / "scripts" / "g2"))
    import common as g2c                                    # noqa: E402
    held = {
        "G2 (R2a)": (g2c.load_model(), g2c.I_1B1, g2c.BOX_R2A, "manifest/g2_R2a_so_n64_dt0.05.json",
                     "manifest/g2_R2a_so_n80_dt0.025.json"),
        "G3a (R3)": (g3c.load_model("G3a"), g3c.S2,
                     json.loads((BENCH / "manifest/g3_box_rule.json").read_text())["G3a"],
                     "manifest/g3_G3a_so_ind.json", "manifest/g3_G3a_so_check.json"),
        "G3b (R3a)": (g3c.load_model("G3b"), g3c.S2,
                      json.loads((BENCH / "manifest/g3_box_rule_R3a.json").read_text())["G3b"],
                      "manifest/g3_G3b_R3a_so_ind.json", "manifest/g3_G3b_R3a_so_check_base_py313.json"),
    }
    out = {"script": "scripts/box_rule_r3b.py", "registration": "R3b", "dE_cap_eV": DE_CAP,
           "tail_margin_widths": M_TAIL, "scan": [-SCAN, SCAN, DX], "verification": {}}
    for name, (m, n0, held_box, ind, chk) in held.items():
        if isinstance(held_box, dict):
            held_box = [v["box"] for v in held_box["modes"].values()]
        r = rule(m, n0, name)
        mi, mc = (json.loads((BENCH / f).read_text()) for f in (ind, chk))
        r["held"] = {"box": [list(b) for b in held_box], "X_ind_npts": mi["npts"], "check_npts": mc["npts"],
                     "X_ind_edge_norm_max": mi["edge_norm_max"], "check_edge_norm_max": mc["edge_norm_max"],
                     "manifests": [ind, chk]}
        r["contains_held_box"] = contains(r["box"], held_box)
        r["equals_held_box"] = [list(b) for b in r["box"]] == [list(b) for b in held_box]
        out["verification"][name] = r
        print(name, "R3b box", r["box"], "held", held_box, "contains:", r["contains_held_box"],
              "npts", r["npts"], "held npts", mi["npts"], flush=True)
    out["all_contain_held"] = all(v["contains_held_box"] for v in out["verification"].values())
    out.update(record())
    out["note"] = "computed from the working tree that is committed as R3b"
    (BENCH / "manifest/box_rule_R3b.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
