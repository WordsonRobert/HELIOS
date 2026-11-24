"""Score G2 exactly as registered in REGISTRATION.md R2. Reads run manifests and data;
writes manifest/g2.json and figures/g2_so2_populations.png."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BENCH, DATA, I_1A2, I_1B1, LADDER, T_END, TARGET_TINV, TARGET_Y, TOL_TINV, TOL_Y,  # noqa
                    TRIPLETS, ZIP4, subsample, t_inv, yield_at)

sys.path.insert(0, str(BENCH))
from helios_ref import plotstyle  # noqa: E402
from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

MAN = BENCH / "manifest"
BAR = {"tinv": TOL_TINV / 3, "Y": TOL_Y / 3}


PROV = {}


def man(name):
    """R3b: refuses a manifest with no env record (unless a listed pre-R3b file) or a foreign env."""
    d, label = load_manifest(MAN / name, required=False)
    if d is not None:
        PROV[name] = label
    return d


def load_npz(path):
    d = np.load(path)
    return d["times"], d["pops"]


def published():
    rows = [[float(x) for x in re.findall(r"-?\d+\.\d+", ln)]
            for ln in (ZIP4 / "pop_diab_MCTDH-SD.out").read_text().splitlines() if ln.strip()]
    A = np.array(rows)
    return A[:, 0], A[:, 1:]


def on_half_fs(times, pops):
    k = [i for i, t in enumerate(times) if abs(t * 2 - round(t * 2)) < 1e-6]
    return times[k], pops[k]


REG = sys.argv[sys.argv.index("--reg") + 1] if "--reg" in sys.argv else "R2a"
SO_PREFIX = {"R2": "", "R2a": "R2a_"}[REG]
OUT_NAME = {"R2": "g2_R2.json", "R2a": "g2.json"}[REG]


def main():
    require_helios()
    out = {"script": "scripts/g2/g2_score.py", "registration": REG,
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH, capture_output=True,
                                        text=True).stdout.strip(),
           "bars": {"tol_tinv_fs": TOL_TINV, "tol_Y": TOL_Y, "errbar_max_tinv_fs": BAR["tinv"],
                    "errbar_max_Y": BAR["Y"]}}
    F = {k: man(f"g2_fock_L{k}.json") for k in LADDER}
    out["fock"] = {k: (None if v is None else {"nbasis": v["nbasis"], "t_inv_out0.05": v["t_inv_out0.05"],
                                               "t_inv_out0.025": v["t_inv_out0.025"], "Y700": v["Y700"],
                                               "top2": v["top2_level_weight_max_per_mode"],
                                               "norm_dev": v["cheb"]["max_norm_dev"], "wall_s": v["wall_s"]})
                   for k, v in F.items()}
    # --- s_ref selection by rule 0.3'(i) on the ladder (convergence only) ---
    pairs, s_ref = {}, None
    for k in (1, 2, 3):
        if F[k] is None or F[k + 1] is None:
            continue
        Et = abs(F[k]["t_inv_out0.05"] - F[k + 1]["t_inv_out0.025"])
        Ey = abs(F[k]["Y700"] - F[k + 1]["Y700"])
        ok = Et <= BAR["tinv"] and Ey <= BAR["Y"]
        pairs[f"L{k}_vs_L{k+1}"] = {"E_big_tinv": Et, "E_big_Y": Ey, "pass": ok}
        if ok and s_ref is None:
            s_ref = k
    out["ladder_pairs"] = pairs
    out["s_ref_rung"] = s_ref
    # --- independent integrator ---
    so_ref, so_big = man(f"g2_{SO_PREFIX}so_n64_dt0.05.json"), man(f"g2_{SO_PREFIX}so_n80_dt0.025.json")
    so = {"X_ind": so_ref, "check": so_big}
    out["so"] = {k: (None if v is None else {kk: v[kk] for kk in ("npts", "dt", "t_inv", "Y700", "edge_norm_max",
                                                                   "max_norm_dev", "wall_s", "maxrss_MB")})
                 for k, v in so.items()}
    so_ok = None
    if so_ref and so_ref["edge_norm_max"] > 1e-6:
        so_ok = False                       # R2: X_ind invalid -> BLOCKED, whatever the self-check says
        out["so_self_check"] = {"pass": False, "reason": "X_ind edge norm > 1e-6 (registered validity check)",
                                "edge_norm_max": so_ref["edge_norm_max"],
                                "check_run_present": so_big is not None}
    elif so_ref and so_big:
        Et = abs(so_ref["t_inv"] - so_big["t_inv"]); Ey = abs(so_ref["Y700"] - so_big["Y700"])
        edge_ok = max(so_ref["edge_norm_max"], so_big["edge_norm_max"]) <= 1e-6
        so_ok = Et <= BAR["tinv"] and Ey <= BAR["Y"] and edge_ok
        out["so_self_check"] = {"E_tinv": Et, "E_Y": Ey, "edge_ok": edge_ok, "pass": so_ok}
    # --- error bars and verdict ---
    verdict = "PENDING"
    if s_ref is not None and so_ref is not None and so_ok is not None:
        R, B = F[s_ref], F[s_ref + 1]
        X = {"tinv": R["t_inv_out0.05"], "Y": R["Y700"]}
        Ebig = {"tinv": abs(X["tinv"] - B["t_inv_out0.025"]), "Y": abs(X["Y"] - B["Y700"])}
        Eind = {"tinv": abs(X["tinv"] - so_ref["t_inv"]), "Y": abs(X["Y"] - so_ref["Y700"])}
        eb = {q: max(Ebig[q], Eind[q]) for q in X}
        conv = so_ok and all(eb[q] <= BAR[q] for q in X)
        g21 = abs(X["tinv"] - TARGET_TINV) <= TOL_TINV
        g22 = abs(X["Y"] - TARGET_Y) <= TOL_Y
        out["scored"] = {
            "G2.1": {"t_inv_fs": X["tinv"], "target": TARGET_TINV, "dev": X["tinv"] - TARGET_TINV,
                     "tol": TOL_TINV, "E_big": Ebig["tinv"], "E_ind": Eind["tinv"], "errbar": eb["tinv"],
                     "within_tol": g21},
            "G2.2": {"Y700": X["Y"], "target": TARGET_Y, "dev": X["Y"] - TARGET_Y, "tol": TOL_Y,
                     "E_big": Ebig["Y"], "E_ind": Eind["Y"], "errbar": eb["Y"], "within_tol": g22},
            "convergence_demonstrated": conv}
        verdict = ("BLOCKED" if not conv else "PASS" if (g21 and g22) else "FAIL")
    elif all(p.get("pass") is False for p in pairs.values()) and "L3_vs_L4" in pairs:
        verdict = "BLOCKED"
    if so_ok is False:
        verdict = "BLOCKED"                 # invalid independent integrator: never PASS/FAIL
    out["verdict_before_pytest"] = verdict
    out["verdict"] = verdict                # PASS would additionally require the pytest suite (rule 0.6)

    # --- diagnostics (never scored) ---
    if s_ref is not None:
        tr, pr = load_npz(DATA / f"fock_L{s_ref}.npz")
        tp, pp = published()
        th, ph = on_half_fs(tr, pr)
        assert np.allclose(th, tp)
        mult_ours = {"T1": [4, 7, 10], "T2": [5, 8, 11], "T3": [6, 9, 12]}
        mult_pub = {"T1": [4, 5, 6], "T2": [7, 8, 9], "T3": [10, 11, 12]}
        diag = {}
        for lab, (win) in (("0_100", 100.0), ("0_700", 700.0)):
            w = th <= win + 1e-9
            d = {"P_1B1": float(np.max(np.abs(ph[w, I_1B1] - pp[w, I_1B1]))),
                 "P_1A2": float(np.max(np.abs(ph[w, I_1A2] - pp[w, I_1A2]))),
                 "Y": float(np.max(np.abs(ph[w][:, TRIPLETS].sum(1) - pp[w][:, TRIPLETS].sum(1))))}
            for m in mult_ours:
                d[m + "_README_order_(c)"] = float(np.max(np.abs(ph[w][:, mult_ours[m]].sum(1) - pp[w][:, mult_pub[m]].sum(1))))
            diag["max_abs_dP_vs_published_" + lab] = d
        diag["t_inv_published_interp_fs"] = t_inv(tp, pp)
        diag["Y700_published_file"] = float(pp[-1, TRIPLETS].sum())
        diag["ours_max_P_S0"] = F[s_ref]["max_P_S0"]; diag["ours_max_P_S3"] = F[s_ref]["max_P_S3"]
        diag["ours_multiplets_700"] = {m: float(pr[-1, ix].sum()) for m, ix in mult_ours.items()}
        diag["published_multiplets_700_README_order"] = {m: float(pp[-1, ix].sum()) for m, ix in mult_pub.items()}
        if so_ref:
            ts, ps = load_npz(Path(so_ref["data"]))
            tsh, psh = on_half_fs(ts, ps)
            diag["max_abs_dP_ref_vs_SO_0_700"] = float(np.max(np.abs(psh - ph)))
        if F.get(s_ref + 1):
            tb, pb = load_npz(DATA / f"fock_L{s_ref+1}.npz")
            tbh, pbh = on_half_fs(tb, pb)
            diag["max_abs_dP_ref_vs_big_0_700"] = float(np.max(np.abs(pbh - ph)))
        out["diagnostics"] = diag

        plt = plotstyle.setup()
        fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=False)
        S = plotstyle.SERIES
        for a_, tmax in ((ax[0], 60.0), (ax[1], 700.0)):
            w1, w2 = th <= tmax, tp <= tmax
            for lab, ours, pub, c in (("¹B1", ph[:, I_1B1], pp[:, I_1B1], S[0]),
                                      ("¹A2", ph[:, I_1A2], pp[:, I_1A2], S[1]),
                                      ("triplets (sum of 9)", ph[:, TRIPLETS].sum(1), pp[:, TRIPLETS].sum(1), S[2])):
                a_.plot(th[w1], ours[w1], color=c, lw=1.6, label=f"{lab}, this work (Fock L{s_ref})")
                a_.plot(tp[w2], pub[w2], color=c, lw=1.0, ls=(0, (4, 2)), label=f"{lab}, published MCTDH 4(f)")
            a_.set_xlim(0, tmax); a_.set_ylim(0, 1); a_.set_ylabel("diabatic population")
        ax[0].axvline(TARGET_TINV, color=plotstyle.TEXT2, lw=0.8)
        ax[0].set_title("SO2 LVC(MR-CISD): reference propagator vs published MCTDH (ESI Fig4/pop_diab_MCTDH-SD.out)")
        ax[1].set_xlabel("t (fs)")
        ax[0].legend(fontsize=7, ncol=2, loc="center right")
        fig.tight_layout()
        (BENCH / "figures").mkdir(exist_ok=True)
        fig.savefig(BENCH / "figures/g2_so2_populations.png", dpi=150)
    # unregistered wide-box SO diagnostic (never scored)
    dg = sorted(MAN.glob("g2_so_*DIAG*.json"))
    if dg:
        r = json.loads(dg[0].read_text())
        m0 = r["marginal_max"]["mode0"]; Q, rho = np.array(m0["Q"]), np.array(m0["rho"])
        out["so_diag"] = {"file": dg[0].name, "npts": r["npts"], "dt": r["dt"], "box": r["box"],
                          "t_inv": r["t_inv"], "Y700": r["Y700"], "edge_norm_max": r["edge_norm_max"],
                          "mode0_extent_1e-9": [float(Q[rho > 1e-9].min()), float(Q[rho > 1e-9].max())],
                          "mass_below_registered_lo_bend": float(rho[Q < -6.0].sum()),
                          "edge_by_end": r["edge_by_end"]}
    out["manifest_provenance"] = PROV
    out.update(record())
    (MAN / OUT_NAME).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
