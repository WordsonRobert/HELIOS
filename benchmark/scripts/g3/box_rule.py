"""Pre-registration helper (REGISTRATION.md R3): split-operator box and grid for
the G3 models from the accessible-energy rule. Uses only the model, never a
propagation result. Writes manifest/g3_box_rule.json.

Rule, per mode j:
  E_acc  = E_S2 + sum_j w_j/2 - V_min,  V_min = global minimum of the lower
           adiabatic potential (numerical, multi-start).
  r_j    = sqrt(2 E_acc / w_j)           (harmonic turning radius at E_acc)
  centres d_j: -k1_j/w_j, -k2_j/w_j, and +-lam_j/w_j  (sqrt(D^2+l^2Q^2) <= D + l|Q|
           makes each adiabatic cut at least as steep as a harmonic well centred there)
  box_j  = [min d_j - r_j - m, max d_j + r_j + m],  m = 3 (ground-state tail margin)
  n_j    >= L_j (r_j + m) / pi  (p_max = pi/dQ covers the same radius in momentum),
           rounded up to an even 2^a 3^b 5^c.
  check grid: n_big_j >= 1.25 n_j, same rounding (rule 0.3'(i)).
"""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, MODELS  # noqa: E402

M_TAIL = 3.0          # R3
M_TAIL_R3A = 5.0      # R3a (user-approved 2026-11-23), G3b only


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


def r3_rule(name, p, m_tail):
    """The R3 rule (docstring above) with tail margin m_tail."""
    return _rule(name, p, m_tail)


def standing_rule(p):
    """R3a STANDING rule (all future gates): per mode j the box is the union of
    (A) the initial wavepacket +- 5 widths (ground-state amplitude exp(-Q^2/2): width 1,
        centre 0 for a vertical start), and
    (B) the classically accessible region at E0 + 0.5 eV on every diabatic surface alpha:
        |Q_j - d_aj| <= sqrt(2 (E0 + 0.5 - Vmin_a) / w_j), d_aj = -k_aj/w_j,
        Vmin_a = E_a - sum_j k_aj^2 / (2 w_j), E0 = <H> of the initial state
        (= E_S2 + ZPE for |S2>|0>), skipped for a surface with Vmin_a > E0 + 0.5.
    Grid spacing (R3 form, carried over): p_max = pi/dQ >= max(5, max_a radius_aj)."""
    w, k1, k2 = (np.array(p[x]) for x in ("omega", "kappa1", "kappa2"))
    E1, E2 = p["E"]
    E0 = E2 + 0.5 * w.sum()
    res = {"E0": E0, "E_cap": E0 + 0.5, "modes": {}}
    for j, lab in enumerate(p["modes"]):
        lo, hi, rmax = -5.0, 5.0, 5.0
        for Ea, ka in ((E1, k1), (E2, k2)):
            vmin = Ea - np.sum(ka ** 2 / (2 * w))
            if vmin > E0 + 0.5:
                continue
            d, r = -ka[j] / w[j], np.sqrt(2 * (E0 + 0.5 - vmin) / w[j])
            lo, hi, rmax = min(lo, d - r), max(hi, d + r), max(rmax, r)
        lo, hi = float(np.floor(lo)), float(np.ceil(hi))
        n = smooth((hi - lo) * rmax / np.pi)
        res["modes"][lab] = {"box": [lo, hi], "p_needed": rmax, "npts": n, "npts_big": smooth(1.25 * n)}
    res["npts"] = [v["npts"] for v in res["modes"].values()]
    res["grid_points"] = int(np.prod(res["npts"]))
    return res


def main():
    out = {"script": "scripts/g3/box_rule.py", "m_tail": M_TAIL}
    for name, p in MODELS.items():
        out[name] = _rule(name, p, M_TAIL)
    (BENCH / "manifest/g3_box_rule.json").write_text(json.dumps(out, indent=1))
    r3a = {"script": "scripts/g3/box_rule.py", "registration": "R3a", "m_tail": M_TAIL_R3A,
           "G3b": _rule("G3b", MODELS["G3b"], M_TAIL_R3A),
           "standing_rule_for_comparison_not_used_for_G3": {n: standing_rule(p) for n, p in MODELS.items()}}
    (BENCH / "manifest/g3_box_rule_R3a.json").write_text(json.dumps(r3a, indent=1))
    print(json.dumps(r3a, indent=1))


def _rule(name, p, M_TAIL):
    if True:
        w, k1, k2, l = (np.array(p[x]) for x in ("omega", "kappa1", "kappa2", "lam"))
        E1, E2 = p["E"]

        def Vlow(Q):
            a = E1 + 0.5 * np.sum(w * Q ** 2) + k1 @ Q
            b = E2 + 0.5 * np.sum(w * Q ** 2) + k2 @ Q
            c = l @ Q
            return 0.5 * (a + b) - np.sqrt(0.25 * (a - b) ** 2 + c ** 2)

        starts = [np.array(s) for s in product(*[(-4.0, 0.0, 4.0)] * len(w))]
        vmin = min(minimize(Vlow, s, method="BFGS", options={"gtol": 1e-12}).fun for s in starts)
        Eacc = E2 + 0.5 * w.sum() - vmin
        r = np.sqrt(2 * Eacc / w)
        res = {"E_S2": E2, "ZPE": 0.5 * w.sum(), "V_min_lower_adiabatic": vmin, "E_acc": Eacc, "modes": {}}
        for j, lab in enumerate(p["modes"]):
            d = [-k1[j] / w[j], -k2[j] / w[j]] + ([l[j] / w[j], -l[j] / w[j]] if l[j] else [])
            lo, hi = min(d) - r[j] - M_TAIL, max(d) + r[j] + M_TAIL
            lo, hi = np.floor(lo), np.ceil(hi)
            n = smooth((hi - lo) * (r[j] + M_TAIL) / np.pi)
            res["modes"][lab] = {"centres": d, "r": r[j], "box": [lo, hi], "npts": n,
                                 "npts_big": smooth(1.25 * n)}
        res["npts"] = [v["npts"] for v in res["modes"].values()]
        res["npts_big"] = [v["npts_big"] for v in res["modes"].values()]
        res["grid_points"] = int(np.prod(res["npts"]))
        res["grid_points_big"] = int(np.prod(res["npts_big"]))
        return res


if __name__ == "__main__":
    main()
