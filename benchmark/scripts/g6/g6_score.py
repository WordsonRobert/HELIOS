"""Score G6 exactly as registered (REGISTRATION.md R1 §G6, set-up R7). Written before any G6 result exists.
Reads manifest/g6_*.json (provenance.load_manifest, rule 0.8) and their npz (sha256-checked); writes manifest/g6.json.

Per case (start, observable y over t_k = 1..120 fs):
  TL (method 2, L3, 10 columns): t_g = max|dy/dgamma|, t_l = max|dy/dlambda|; TL-zero iff t_g <= 1e-12 t_l.
  FD (method 1, L3): J_FD(h) = (y(+h) - y(-h)) / (2h), h in H_FD; dy(h) = max|y(+h) - y(-h)|.
     FD-zero iff (alpha) dy(h) <= 1e-12 for every h, or (beta) the LS slope of log10 max|J_FD| on log10 h over the
     3 largest h is >= 1.8 and dy(h) <= 1e-12 for every h <= 1e-5.
  Classification (R1): "exact zero" iff TL-zero and FD-zero; otherwise "nonzero".
  Consistency: TL-zero xor FD-zero -> "TL/FD inconsistent" (methods disagree: gate FAIL, diagnosed, nothing adjusted).
  Nonzero cases: FD-TL agreement e* = min_h max|J_FD(h) - J_TL| / max|J_TL| <= 1e-5 (the G4.2 bar), else gate FAIL.
  Case verdict: CONFIRMED if the classification equals the pre-registered prediction (label (c) -> tested),
  CONTRADICTED otherwise (diagnosed in the report; nothing adjusted).
Descriptive: I_gg = sum (dy/dgamma)^2 / sigma^2; CRB_gamma-only = 1/I_gg; multiparameter CRB = 1/(I_gg - I_gn I_nn^+ I_ng)
  (pseudo-inverse, rcond 1e-10, for the E-sum null direction); design gain CRB(a + case) / CRB(a) with
  I(a + case) = I(a) + I(case) (independent data); CRB = inf for an exact-zero case (gain ratio 0 if (a) is exact zero).
  Quadratic onset: I_gg of case (a) at gamma* = s, LS slope of log I_gg on log s; "proportional to s^2" iff slope in
  [1.8, 2.2]. Basis check: L3 vs L4 (0.5 fs) gamma and lambda columns.
Gate verdict: BLOCKED if the parity STOP rule fails; PENDING while runs are missing; FAIL if TL/FD are inconsistent on
  any case or a nonzero case misses the agreement bar; otherwise PASS. Hypothesis outcome reported per case.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6common as g  # noqa: E402

from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

PROV = {}


def man(tag):
    d, label = load_manifest(g.MAN / f"g6_{tag}.json", required=False)
    if d is not None:
        PROV[tag] = label
    return d


def arrays(m):
    p = g.DATA / Path(m["data"]).name
    if hashlib.sha256(p.read_bytes()).hexdigest() != m["data_sha256"]:
        raise RuntimeError(f"sha256 mismatch: {p}")
    return np.load(p)


def obs(z, kind):
    """observable vector over t_k = 1..K from a run's arrays."""
    if kind == "pops":
        return z["pops"][1:].ravel()
    if kind == "rerho":
        return np.real(z["rho12"][1:])
    return np.abs(z["amp"][1:]) ** 2


def jac(z, kind):
    if kind == "pops":
        J = z["J_pops"][1:]
        return J.reshape(-1, J.shape[-1])
    return (z["J_rerho"] if kind == "rerho" else z["J_auto"])[1:]


def fisher(J):
    return J.T @ J / g.SIGMA ** 2


def crb_multi(I, ig):
    n = [i for i in range(I.shape[0]) if i != ig]
    s = I[ig, ig] - I[ig, n] @ np.linalg.pinv(I[np.ix_(n, n)], rcond=1e-10) @ I[n, ig]
    return float(1.0 / s) if s > 0 else float("inf")


def parity():
    m = man(g.TAG_PLAIN0)
    if m is None:
        return {"status": "PENDING"}
    y = arrays(m)["pops"]
    ref, _ = load_manifest(g.MAN / "g5_param" / "g5_G5_cheb0.json")
    rp = g.DATA_ROOT / "g5_param" / Path(ref["data"]).name
    if hashlib.sha256(rp.read_bytes()).hexdigest() != ref["data_sha256"]:
        raise RuntimeError(f"sha256 mismatch: {rp}")
    yr = np.load(rp)["pops"]
    d = float(np.max(np.abs(y - yr)))
    return {"run": g.TAG_PLAIN0, "reference": "manifest/g5_param/g5_G5_cheb0.json (G4P y(theta*), Chebyshev L3)",
            "max_abs": d, "bar": g.PARITY_BAR, "pass": d <= g.PARITY_BAR}


def fd_table(start, kind):
    rows = []
    for hi, h in enumerate(g.H_FD):
        mp, mm = man(g.tag_fd(start, hi, 1)), man(g.tag_fd(start, hi, -1))
        if mp is None or mm is None:
            return None
        yp, ym = obs(arrays(mp), kind), obs(arrays(mm), kind)
        rows.append({"h": h, "J": (yp - ym) / (2 * h), "dy": float(np.max(np.abs(yp - ym)))})
    return rows


def score_case(case, tl_runs):
    start, kind = g.CASES[case]
    out = {"case": case, "text": g.CASE_TEXT[case], "start": start, "observable": kind,
           "prediction": g.PREDICTION[case]}
    z = tl_runs.get(start)
    fd = fd_table(start, kind)
    if z is None or fd is None:
        out["status"] = "PENDING"
        return out, None
    f, params, theta, _ = g.family()
    ig, il = params.index(g.GAMMA_LABEL), g.lambda_index(params)
    J = jac(z, kind)
    tg, tlam = float(np.max(np.abs(J[:, ig]))), float(np.max(np.abs(J[:, il])))
    tl_zero = tg <= g.ZERO_TL_REL * tlam
    eJ = [float(np.max(np.abs(r["J"]))) for r in fd]
    dys = [r["dy"] for r in fd]
    alpha = all(d <= g.ROUNDOFF_DY for d in dys)
    big = np.argsort(g.H_FD)[::-1][:3]
    slope = float(np.polyfit(np.log10(np.array(g.H_FD)[big]), np.log10(np.maximum(np.array(eJ)[big], 1e-300)), 1)[0])
    beta = slope >= g.FD_SLOPE_MIN and all(d <= g.ROUNDOFF_DY for h, d in zip(g.H_FD, dys) if h <= 1e-5)
    fd_zero = bool(alpha or beta)
    cls = "exact zero" if (tl_zero and fd_zero) else "nonzero"
    # ratio is display only; the registered test is tl_zero above. If dy/dlambda == 0 identically (e1: Re rho12 is
    # Pi-odd, so it is 0 for every lambda from a Pi-eigenstate start) the bar is 0 and only an exact 0 passes.
    out.update({"TL": {"max_abs_dy_dgamma": tg, "max_abs_dy_dlambda": tlam,
                       "ratio": (tg / tlam) if tlam > 0 else None,
                       "note": None if tlam > 0 else "reference column dy/dlambda is identically 0 for this "
                       "observable; the registered bar 1e-12*max|dy/dlambda| = 0, so the TL part holds only for an "
                       "exact 0 (scoring fix after first run: display ratio only, rule unchanged)",
                       "bar_ratio": g.ZERO_TL_REL, "zero": bool(tl_zero)},
                "FD": {"h": g.H_FD, "max_abs_J_FD": eJ, "max_abs_dy": dys, "roundoff_bar_dy": g.ROUNDOFF_DY,
                       "alpha_roundoff_all_h": bool(alpha), "slope_3_largest_h": slope, "beta_O_h2_then_roundoff": bool(beta),
                       "zero": fd_zero},
                "classification": cls, "consistent": bool(tl_zero == fd_zero)})
    if not tl_zero:
        e = [float(np.max(np.abs(r["J"] - J[:, ig])) / tg) for r in fd]
        k = int(np.argmin(e))
        out["FD_vs_TL"] = {"e_h": e, "h_star": g.H_FD[k], "e_star": e[k], "bar": g.AGREE_BAR, "pass": e[k] <= g.AGREE_BAR}
    predicted = "exact zero" if g.PREDICTION[case] == "zero" else "nonzero"
    out["verdict_vs_prediction"] = "CONFIRMED" if cls == predicted else "CONTRADICTED"
    I = fisher(J)
    out["I_gg"] = float(I[ig, ig])
    out["status"] = "SCORED"
    return out, I


def main():
    require_helios()
    f, params, theta, _ = g.family()
    ig = params.index(g.GAMMA_LABEL)
    res = {"script": "scripts/g6/g6_score.py", "registration": "R1 §G6, set-up R7", "label_rule":
           "classification (b) (numerical, registered tolerances); mechanism (a) where the Pi argument applies; "
           "predictions were (c) before scoring", "params": params, "theta_star": theta.tolist(),
           "model": "G4P (G3a) + gamma Q_10a^2 sigma_x, gamma* = 0", "sigma": g.SIGMA}
    gen = g.MAN / "g6_generator.json"
    res["generator_check"] = json.loads(gen.read_text()) if gen.exists() else None
    res["parity"] = parity()
    tl_runs = {}
    for s in g.STARTS:
        m = man(g.tag_tl(s))
        if m is not None:
            tl_runs[s] = arrays(m)
    cases, Is = {}, {}
    for c in g.CASES:
        cases[c], Is[c] = score_case(c, tl_runs)
    res["cases"] = cases
    # ---- symmetry-breaking quantification (descriptive)
    q = {}
    if all(v.get("status") == "SCORED" for v in cases.values()):
        a_zero = cases["a"]["classification"] == "exact zero"
        crb_a = float("inf") if a_zero else crb_multi(Is["a"], ig)
        for c, v in cases.items():
            if v["classification"] != "nonzero":
                continue
            Ic = Is[c]
            q[c] = {"I_gg": float(Ic[ig, ig]), "CRB_gamma_only": float(1.0 / Ic[ig, ig]),
                    "CRB_multiparameter": crb_multi(Ic, ig), "CRB_a_plus_case": crb_multi(Is["a"] + Ic, ig),
                    "CRB_a": crb_a,
                    "design_gain_ratio_CRB(a+case)/CRB(a)": (0.0 if np.isinf(crb_a) else crb_multi(Is["a"] + Ic, ig) / crb_a),
                    "note": "CRB(a) = inf (I_gg(a) = 0 exactly), so the ratio is 0: gamma is invisible without the case"
                    if np.isinf(crb_a) else ""}
    res["symmetry_breaking_quantification"] = q
    # ---- quadratic onset (descriptive, conjecture G2)
    on = []
    for s in g.S_ONSET:
        m = man(g.tag_tl("S2", g.RUNG, s, "g"))
        if m is None:
            continue
        J = jac(arrays(m), "pops")
        I_gg = float(np.sum(J[:, 0] ** 2) / g.SIGMA ** 2)
        on.append({"gamma_star": s, "I_gg": I_gg, "CRB_gamma_only": 1.0 / I_gg if I_gg > 0 else float("inf")})
    onset = {"rows": on}
    if len(on) == len(g.S_ONSET):
        sl = float(np.polyfit(np.log10([r["gamma_star"] for r in on]), np.log10([r["I_gg"] for r in on]), 1)[0])
        onset.update({"slope_log_Igg_vs_log_s": sl, "bar": list(g.ONSET_SLOPE),
                      "proportional_to_s2": bool(g.ONSET_SLOPE[0] <= sl <= g.ONSET_SLOPE[1]),
                      "I_gg_over_s2": [r["I_gg"] / r["gamma_star"] ** 2 for r in on]})
    res["quadratic_onset_case_a"] = onset
    # ---- basis check (descriptive)
    bc = {}
    for s in g.STARTS:
        m = man(g.tag_tl(s, g.RUNG_CHECK, 0.0, "gl"))
        if m is None or s not in tl_runs:
            continue
        z4 = arrays(m)
        for c, (st, kind) in g.CASES.items():
            if st != s:
                continue
            J3, J4 = jac(tl_runs[s], kind), jac(z4, kind)
            il = g.lambda_index(params)
            row = {}
            for name, i3, i4 in (("gamma", ig, 0), ("lambda", il, 1)):
                den = float(np.max(np.abs(J4[:, i4])))
                row[name] = {"max_abs_L4": den, "max_abs_diff_L3_L4": float(np.max(np.abs(J3[:, i3] - J4[:, i4]))),
                             "rel": float(np.max(np.abs(J3[:, i3] - J4[:, i4])) / den) if den > 0 else None}
            bc[c] = row
    res["basis_check_L3_vs_L4"] = bc
    # ---- verdict
    st = [v.get("status") for v in cases.values()]
    if res["parity"].get("status") == "PENDING":
        verdict = "PENDING"
    elif not res["parity"]["pass"]:
        verdict = "BLOCKED"
    elif "PENDING" in st:
        verdict = "PENDING"
    else:
        bad = [c for c, v in cases.items() if not v["consistent"] or ("FD_vs_TL" in v and not v["FD_vs_TL"]["pass"])]
        res["method_failures"] = bad
        verdict = "FAIL" if bad else "PASS"
        res["hypothesis"] = {c: v["verdict_vs_prediction"] for c, v in cases.items()}
        res["contradicted"] = [c for c, v in cases.items() if v["verdict_vs_prediction"] == "CONTRADICTED"]
    res["verdict"] = verdict
    res["manifest_provenance"] = PROV
    res.update(record())
    (g.MAN / "g6.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": verdict, "parity": res["parity"],
                      "cases": {c: (v.get("classification"), v.get("verdict_vs_prediction")) for c, v in cases.items()},
                      "onset": onset.get("slope_log_Igg_vs_log_s")}, indent=1, default=str))


if __name__ == "__main__":
    main()
