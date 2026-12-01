"""G5 analysis, DESCRIPTIVE (no new runs, no bar, nothing re-scored). Reads manifest/g5.json, the per-run
manifests in manifest/g5_param/ and their npz (sha256-checked), G4's I_s_ref and G4's L3 tangent-linear J.

1. Figure: Spearman rho and median FRHM/D_dyn against eps, with the per-direction ratio spread and the
   breakdown scale marked -> figures/g5_breakdown.png.
2. Worst directions: the 5 largest |log FRHM/D_dyn| at eps = 0.1 and at eps = 0.03 (from manifest/g5.json);
   delta-theta decomposed by parameter with weight w_i = sqrt(I_ii) |dtheta_i| (share w_i / sum w).
3. Curvature: r = |y(theta*+d) - y(theta*) - J d|_2 against L = |J d|_2 (FRHM = L / sigma exactly).
   r = c eps^2 fitted on the median over directions for eps <= 1e-2 (free slope reported too); L = a eps.
   r/L = (c/a) eps reaches 1 % at eps = 0.01 a/c and 10 % at 0.1 a/c; per-direction radii also reported.
Writes manifest/g5_analysis.json. Label (b) for the numbers, descriptive.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref import plotstyle  # noqa: E402
from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

FIT_MAX_EPS = 1e-2
STATS_EPS = ["0.1", "0.03"]


def run(tag):
    m, _ = load_manifest(g.PARAM_MAN / f"g5_{tag}.json")
    p = g.PARAM_DATA / Path(m["data"]).name
    if hashlib.sha256(p.read_bytes()).hexdigest() != m["data_sha256"]:
        raise RuntimeError(f"sha256 mismatch {p}")
    return m, np.load(p)["pops"][1:].ravel()


def main():
    require_helios()
    G5 = json.loads((g.MAN / "g5.json").read_text())
    D = g.load_directions()
    I = g.I_star()
    tlm, _ = load_manifest(g.MAN / "g4_G4P_tl_L3_dt1.0.json")
    J = np.load(tlm["data"])["J"][1:].reshape(-1, I.shape[0])            # (240, 9), (k, n) order as y
    I_from_J = J.T @ J / g.SIGMA ** 2
    J_check = float(np.max(np.abs(I_from_J - I)) / np.max(np.abs(I)))
    _, y0 = run(g.TAG_CHEB0)
    names = [str(x) for x in D["params"]]
    P = len(names)
    sqrtI = np.sqrt(np.diag(I))
    out = {"script": "scripts/g5/g5_analysis.py", "label": "(b), DESCRIPTIVE (no bar; nothing re-scored)",
           "registration": "G5 R1/R5/R5a; analysis requested 2026-12-01 after the result",
           "J_source": "manifest/g4_G4P_tl_L3_dt1.0.json", "J_vs_I_s_ref_max_rel": J_check, "scales": {}}
    per = {}
    for k, eps in enumerate(g.SCALES):
        rows = []
        for d in range(g.N_DIR):
            m, y = run(g.tag_cheb(k, d))
            dth = D["dtheta"][k, d]
            assert np.allclose(m["dtheta"], dth, rtol=0, atol=0)
            dy = y - y0
            Jd = J @ dth
            L, r, n2 = float(np.linalg.norm(Jd)), float(np.linalg.norm(dy - Jd)), float(np.linalg.norm(dy))
            rows.append({"dir": d, "L": L, "r": r, "dy2": n2, "ratio": L / n2})
        per[k] = rows
        ratio = np.array([x["ratio"] for x in rows])
        rl = np.array([x["r"] / x["L"] for x in rows])
        out["scales"][str(eps)] = {
            "eps": eps, "spearman_rho": G5["all_scales"][str(eps)]["spearman_rho"],
            "median_ratio_g5json": G5["all_scales"][str(eps)]["median_ratio"],
            "median_ratio_recomputed": float(np.median(ratio)),
            "ratio_percentiles_5_25_50_75_95": np.percentile(ratio, [5, 25, 50, 75, 95]).tolist(),
            "ratio_min_max": [float(ratio.min()), float(ratio.max())],
            "median_r": float(np.median([x["r"] for x in rows])), "median_L": float(np.median([x["L"] for x in rows])),
            "median_r_over_L": float(np.median(rl)), "p90_r_over_L": float(np.percentile(rl, 90))}
    # ---- curvature fit
    eps = np.array(g.SCALES)
    sel = eps <= FIT_MAX_EPS
    mr = np.array([out["scales"][str(e)]["median_r"] for e in g.SCALES])
    mL = np.array([out["scales"][str(e)]["median_L"] for e in g.SCALES])
    slope_free, icpt = np.polyfit(np.log10(eps[sel]), np.log10(mr[sel]), 1)
    c2 = float(np.exp(np.mean(np.log(mr[sel] / eps[sel] ** 2))))            # fixed slope 2, log-space LS
    a1 = float(np.exp(np.mean(np.log(mL / eps))))
    q = []                                                                  # per-direction (r/L)/eps at eps <= 1e-2
    for k in np.where(sel)[0]:
        q += [x["r"] / x["L"] / g.SCALES[k] for x in per[k]]
    q = np.array(q)
    out["curvature"] = {
        "fit_scales": eps[sel].tolist(), "median_r_by_eps": dict(zip(map(str, g.SCALES), mr.tolist())),
        "median_L_by_eps": dict(zip(map(str, g.SCALES), mL.tolist())),
        "free_slope_log_r_vs_log_eps": float(slope_free), "free_intercept_log10": float(icpt),
        "c_quadratic (median r = c eps^2)": c2, "a_linear (median L = a eps)": a1,
        "eps_1pct_median": 0.01 * a1 / c2, "eps_10pct_median": 0.1 * a1 / c2,
        "per_direction_q=(r/L)/eps": {"median": float(np.median(q)), "p10": float(np.percentile(q, 10)),
                                      "p90": float(np.percentile(q, 90)), "max": float(q.max()), "n": int(q.size)},
        "eps_1pct_per_direction_median_p90worst": [0.01 / float(np.median(q)), 0.01 / float(np.percentile(q, 90))],
        "eps_10pct_per_direction_median_p90worst": [0.1 / float(np.median(q)), 0.1 / float(np.percentile(q, 90))],
        "observed_breakdown_scale": G5["breakdown_scale"],
        "observed_first_scale_median_ratio_outside_1pct": next(
            (e for e in g.SCALES if abs(G5["all_scales"][str(e)]["median_ratio"] - 1) > 0.01), None),
        "observed_r_over_L_median_at_breakdown": out["scales"][str(G5["breakdown_scale"])]["median_r_over_L"]}
    # ---- worst directions
    worst = {}
    for e in STATS_EPS:
        k = g.SCALES.index(float(e))
        lst = []
        for t in G5["all_scales"][e]["largest_log_ratio_dev"]:
            d = t["dir"]
            dth = D["dtheta"][k, d]
            w = sqrtI * np.abs(dth)
            share = w / w.sum()
            order = np.argsort(-share)
            row = next(x for x in per[k] if x["dir"] == d)
            lst.append({"dir": d, "ratio": t["ratio"], "r_over_L": row["r"] / row["L"],
                        "weights_sqrtIii_absdtheta": dict(zip(names, w.tolist())),
                        "share": dict(zip(names, share.tolist())),
                        "dominant": [[names[i], float(share[i])] for i in order[:3]]})
        # population reference: mean share over all 200 directions at this scale
        W = sqrtI[None, :] * np.abs(D["dtheta"][k])
        S = W / W.sum(1, keepdims=True)
        worst[e] = {"directions": lst, "mean_share_all_200": dict(zip(names, S.mean(0).tolist())),
                    "mean_share_worst5": dict(zip(names, np.mean([[x["share"][n] for n in names] for x in lst], 0).tolist()))}
    out["worst_directions"] = worst
    out.update(record())
    (g.MAN / "g5_analysis.json").write_text(json.dumps(out, indent=1))
    # ---- figure
    plt = plotstyle.setup()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rho = [out["scales"][str(e)]["spearman_rho"] for e in g.SCALES]
    ax[0].semilogx(eps, rho, "o-")
    ax[0].axhline(0.99, ls="--", lw=1, color="0.5", label="R1 bar ρ ≥ 0.99")
    ax[0].axhline(0.9, ls=":", lw=1, color="0.5", label="breakdown ρ < 0.9")
    ax[0].axvline(G5["breakdown_scale"], color="C3", lw=1, label=f"breakdown ε = {G5['breakdown_scale']}")
    ax[0].set(xlabel="ε (relative step scale)", ylabel="Spearman ρ(FRHM, D_dyn)", title="Rank agreement")
    ax[0].legend(fontsize=7)
    pc = np.array([out["scales"][str(e)]["ratio_percentiles_5_25_50_75_95"] for e in g.SCALES])
    mm = np.array([out["scales"][str(e)]["ratio_min_max"] for e in g.SCALES])
    ax[1].fill_between(eps, mm[:, 0], mm[:, 1], alpha=0.15, color="C0", label="min–max")
    ax[1].fill_between(eps, pc[:, 0], pc[:, 4], alpha=0.3, color="C0", label="5–95 %")
    ax[1].semilogx(eps, pc[:, 2], "o-", color="C0", label="median")
    ax[1].axhspan(0.99, 1.01, color="0.85", label="R1 band [0.99, 1.01]")
    ax[1].axhline(0.9, ls=":", lw=1, color="0.5"); ax[1].axhline(1.1, ls=":", lw=1, color="0.5", label="breakdown [0.9, 1.1]")
    ax[1].axvline(G5["breakdown_scale"], color="C3", lw=1)
    ax[1].set_yscale("log")
    ax[1].set(xlabel="ε (relative step scale)", ylabel="FRHM / D_dyn per direction", title="Ratio and spread (200 directions)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    (g.BENCH / "figures").mkdir(exist_ok=True)
    fig.savefig(g.BENCH / "figures/g5_breakdown.png", dpi=150)
    print(json.dumps({"J_check": J_check, "curvature": out["curvature"],
                      "worst_mean_share": {e: worst[e]["mean_share_worst5"] for e in worst},
                      "all_mean_share": {e: worst[e]["mean_share_all_200"] for e in worst}}, indent=1))


if __name__ == "__main__":
    main()
