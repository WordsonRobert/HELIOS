"""Score G5 exactly as registered (REGISTRATION.md G5 (R1), set-up R5, addendum R5a). R5a version: written and
committed before any PARAM Rudra run exists and before any G5 number is scored (the R5 version, for the laptop
expm / GPU plan, is in git history at a0ed601). Re-runnable: missing pieces are PENDING.

All D_dyn come from the matrix-free Chebyshev reference at L3 (scripts/g5/runs.py cheb), run on PARAM Rudra;
manifests copied back to manifest/g5_param/, npz to benchmark_data/g5_param/ (sha256 checked).

  g5_score.py stageA   Stage A (scored): eps = 1e-4, 3e-4; precision check; expm spot-check -> manifest/g5_stageA.json
  g5_score.py stageB   Stage B (descriptive): the other 6 scales + Stage A scales -> breakdown -> manifest/g5_stageB.json
  g5_score.py final    both, then manifest/g5.json (verdict, all scales, breakdown, largest |log(FRHM/D_dyn)|)

Per scale (200 directions): FRHM = sqrt(dtheta^T I dtheta) with I = G4's I_s_ref;
D_dyn = |y(theta* + dtheta) - y(theta*)|_2 / sigma over the 240 entries (P_S1, P_S2 at t = 1..120 fs; t = 0
excluded, as in G4); Spearman rho(FRHM, D_dyn) (scipy.stats.spearmanr); bootstrap 95% CI: a fresh
numpy default_rng(20261120) per scale, idx = rng.integers(0, 200, size=(2000, 200)) in one call, rho on
each resample, CI = numpy percentiles 2.5 and 97.5 (default linear interpolation); median of FRHM/D_dyn.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

PROV = {}
NPZ_SHA = {}


def man(tag):
    """A PARAM Rudra run manifest (R5a), loaded through provenance.load_manifest (rule 0.8)."""
    d, label = load_manifest(g.PARAM_MAN / f"g5_{tag}.json", required=False)
    if d is not None:
        PROV[tag] = label
    return d


def pops(m):
    """Populations at t_k, k = 1..120, from the copied-back npz; its sha256 must match the manifest."""
    p = g.PARAM_DATA / Path(m["data"]).name
    h = g.sha256_file(p)
    if h != m["data_sha256"]:
        raise RuntimeError(f"{p}: sha256 differs from its manifest")
    NPZ_SHA[p.name] = h
    return np.load(p)["pops"][1:]


def frhm(I, dth):
    return float(np.sqrt(dth @ I @ dth))


def scale_stats(F, D):
    F, D = np.asarray(F, float), np.asarray(D, float)
    n = F.size
    rho = float(spearmanr(F, D).statistic)
    rng = np.random.default_rng(g.BOOT_SEED)
    idx = rng.integers(0, n, size=(g.N_BOOT, n))
    rb = np.array([spearmanr(F[i], D[i]).statistic for i in idx])
    lo, hi = np.percentile(rb, [2.5, 97.5])
    ratio = F / D
    return {"n": int(n), "spearman_rho": rho, "rho_ci95": [float(lo), float(hi)],
            "boot_nan": int(np.isnan(rb).sum()), "median_ratio": float(np.median(ratio)),
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
            "FRHM_range": [float(F.min()), float(F.max())], "D_dyn_range": [float(D.min()), float(D.max())]}


def scored_pass(st):
    b = g.BAR
    checks = {"rho >= 0.99": st["spearman_rho"] >= b["rho"], "CI lower >= 0.98": st["rho_ci95"][0] >= b["rho_ci_lo"],
              "median ratio in [0.99, 1.01]": b["ratio_lo"] <= st["median_ratio"] <= b["ratio_hi"]}
    return checks, all(checks.values())


def breakdown(st):
    b = g.BAR
    return (not b["breakdown_ratio_lo"] <= st["median_ratio"] <= b["breakdown_ratio_hi"]) or \
        st["spearman_rho"] < b["breakdown_rho"]



def _setup():
    D = g.load_directions()
    I = g.I_star()
    setup = json.loads(g.SETUP_FILE.read_text())
    return D, I, setup


def _check_dir_file(m, tag, setup):
    if m["directions_sha256"] != setup["directions_sha256"]:
        raise RuntimeError(f"{tag} used a different direction file")


def score_scale(k, D, I, y0, setup):
    """(stats or PENDING record, per-direction rows, missing tags) for scale index k."""
    rows, missing = [], []
    for d in range(g.N_DIR):
        tag = g.tag_cheb(k, d)
        m = man(tag)
        if m is None:
            missing.append(tag)
            continue
        _check_dir_file(m, tag, setup)
        if m["scale_index"] != k or m["dir"] != d:
            raise RuntimeError(f"{tag}: manifest scale/dir mismatch")
        n2 = float(np.linalg.norm(pops(m) - y0))
        rows.append({"dir": d, "FRHM": frhm(I, D["dtheta"][k, d]), "D_dyn": n2 / g.SIGMA, "dy2": n2,
                     "node": m.get("slurm", {}).get("SLURM_JOB_NODELIST"), "wall_s": m.get("wall_s_this_process")})
    if len(rows) < g.N_DIR:
        return {"status": "PENDING", "done": len(rows)}, rows, missing
    st = scale_stats([r["FRHM"] for r in rows], [r["D_dyn"] for r in rows])
    st["breakdown"] = breakdown(st)
    st["min_dy2"] = float(min(r["dy2"] for r in rows))
    dev = sorted(rows, key=lambda r: -abs(np.log(r["FRHM"] / r["D_dyn"])))[:g.N_TOP_DEV]
    st["largest_log_ratio_dev"] = [{"dir": r["dir"], "FRHM": r["FRHM"], "D_dyn": r["D_dyn"],
                                    "ratio": r["FRHM"] / r["D_dyn"]} for r in dev]
    return st, rows, missing


def _base(script):
    setup = json.loads(g.SETUP_FILE.read_text())
    return {"script": script, "registration": "G5 (R1), set-up R5, addendum R5a", "model": "G4P",
            "propagator": "matrix-free Chebyshev (helios_ref/cheb.py), L3 (33,45,33,23), G4 FD-run settings",
            "execution": "PARAM Rudra, partition cpu, account iiser_kolkata (R5a, approved 2026-12-01)",
            "I_source": setup["I_source"], "I_sha256_float64": g.I_SHA256,
            "directions_sha256": setup["directions_sha256"], "boot_seed": g.BOOT_SEED, "label": "(b)"}


def stage_a():
    D, I, setup = _setup()
    out = {**_base("scripts/g5/g5_score.py stageA"), "y_star": f"manifest/g5_param/g5_{g.TAG_CHEB0}.json",
           "scales": {}}
    missing = []
    c0 = man(g.TAG_CHEB0)
    if c0 is None:
        out.update({"verdict": "PENDING", "missing": "y(theta*)"})
        (g.MAN / "g5_stageA.json").write_text(json.dumps(out, indent=1))
        print("G5 Stage A: PENDING (no y(theta*))")
        return out
    y0 = pops(c0)
    dy_all, Dcheb0 = [], {}
    for k in g.STAGE_A:
        st, rows, miss = score_scale(k, D, I, y0, setup)
        if "spearman_rho" in st:
            st["checks"], st["pass"] = scored_pass(st)
        out["scales"][str(g.SCALES[k])] = st
        missing += miss
        dy_all += [r["dy2"] for r in rows]
        if k == 0:
            Dcheb0 = {r["dir"]: r["D_dyn"] for r in rows}

    # precision check (R5a: floor = max(a, b); a = re-run of y(theta*) on PARAM Rudra, b = R5 value)
    rep = man(g.TAG_CHEB0_REP)
    prec = {"factor": g.PRECISION_FACTOR, "floor_b_L3_vs_L4_expm_2norm": g.FLOOR_B}
    if rep is None:
        missing.append(g.TAG_CHEB0_REP)
    else:
        yr = pops(rep)
        prec["floor_a_repeat_2norm"] = float(np.linalg.norm(yr - y0))
        prec["floor_a_repeat_maxabs"] = float(np.max(np.abs(yr - y0)))
        nf = max(g.FLOOR_B, prec["floor_a_repeat_2norm"])
        prec["noise_floor_2norm"] = nf
        prec["bar_2norm"] = g.PRECISION_FACTOR * nf
        if dy_all:
            prec["min_dy2_scored_so_far"] = float(min(dy_all))
        if not missing:
            prec["min_dy2_eps1e-4"] = out["scales"][str(g.SCALES[0])]["min_dy2"]
            prec["min_dy2_all_scored"] = float(min(dy_all))
            prec["min_dy2_eps1e-4_over_floor"] = prec["min_dy2_eps1e-4"] / nf
            prec["pass"] = bool(min(dy_all) >= g.PRECISION_FACTOR * nf)
    out["precision"] = prec

    # independent-integrator spot-check (R5a: expm_multiply on PARAM Rudra against the Chebyshev D_dyn)
    e0 = man(g.TAG_EXPM0_REP)
    spot = {"dirs": g.CHEB_SPOT, "bar": g.CHEB_SPOT_BAR, "rows": []}
    if e0 is None:
        missing.append(g.TAG_EXPM0_REP)
    else:
        ye0 = pops(e0)
        spot["y_star_expm_vs_cheb_maxabs"] = float(np.max(np.abs(ye0 - y0)))
        for d in g.CHEB_SPOT:
            m = man(g.tag_expm(0, d))
            if m is None:
                missing.append(g.tag_expm(0, d))
                continue
            _check_dir_file(m, g.tag_expm(0, d), setup)
            if d not in Dcheb0:
                continue
            De = float(np.linalg.norm(pops(m) - ye0)) / g.SIGMA
            spot["rows"].append({"dir": d, "D_expm": De, "D_cheb": Dcheb0[d], "rel": abs(De - Dcheb0[d]) / Dcheb0[d]})
        if len(spot["rows"]) == len(g.CHEB_SPOT):
            spot["max_rel"] = max(r["rel"] for r in spot["rows"])
            spot["pass"] = bool(spot["max_rel"] <= g.CHEB_SPOT_BAR)
    out["spot_check_expm"] = spot

    out["missing"] = len(missing)
    if missing:
        out["verdict"] = "PENDING"
    elif not prec["pass"] or not spot["pass"]:
        out["verdict"] = "BLOCKED"
        out["blocked_by"] = [n for n, ok in (("precision", prec["pass"]), ("spot_check_expm", spot["pass"])) if not ok]
    else:
        out["verdict"] = "PASS" if all(out["scales"][str(g.SCALES[k])]["pass"] for k in g.STAGE_A) else "FAIL"
    out["provenance"] = PROV
    out["npz_sha256"] = NPZ_SHA
    out.update(record())
    (g.MAN / "g5_stageA.json").write_text(json.dumps(out, indent=1))
    print(f"G5 Stage A: {out['verdict']} (missing {len(missing)})")
    return out


def stage_b():
    D, I, setup = _setup()
    stA = json.loads((g.MAN / "g5_stageA.json").read_text())
    out = {**_base("scripts/g5/g5_score.py stageB"), "stageA_verdict": stA["verdict"], "scales": {}}
    c0 = man(g.TAG_CHEB0)
    y0 = pops(c0) if c0 else None
    allst = {}
    for k in g.STAGE_A:
        st = stA.get("scales", {}).get(str(g.SCALES[k]), {})
        if "spearman_rho" in st:
            allst[k] = {**st, "source": "manifest/g5_stageA.json"}
    missing = 0
    for k in g.STAGE_B:
        if y0 is None:
            out["scales"][str(g.SCALES[k])] = {"status": "PENDING", "done": 0}
            missing += g.N_DIR
            continue
        st, rows, miss = score_scale(k, D, I, y0, setup)
        missing += len(miss)
        if "spearman_rho" in st:
            allst[k] = st
        else:
            out["scales"][str(g.SCALES[k])] = st
    for k in sorted(allst):
        out["scales"][str(g.SCALES[k])] = allst[k]
    bd = [g.SCALES[k] for k in sorted(allst) if allst[k]["breakdown"]]
    complete = len(allst) == len(g.SCALES)
    out["breakdown_scale"] = (bd[0] if bd else "none in the registered range") if complete else "INCOMPLETE"
    out["missing"] = missing
    out["provenance"] = PROV
    out["npz_sha256"] = NPZ_SHA
    out.update(record())
    (g.MAN / "g5_stageB.json").write_text(json.dumps(out, indent=1))
    print(f"G5 Stage B: breakdown scale {out['breakdown_scale']} (missing {missing})")
    return out


def final():
    a = stage_a()
    b = stage_b()
    out = {**_base("scripts/g5/g5_score.py final"), "verdict": a["verdict"],
           "verdict_rule": "Stage A (eps 1e-4, 3e-4): R1 bars; BLOCKED by the precision or expm spot-check (R5/R5a)",
           "stageA": {k: a.get(k) for k in ("scales", "precision", "spot_check_expm", "missing", "blocked_by")
                      if k in a},
           "all_scales": b["scales"], "breakdown_scale": b["breakdown_scale"],
           "parity": json.loads((g.MAN / "g5_param_parity.json").read_text())
           if (g.MAN / "g5_param_parity.json").exists() else None,
           "sources": {"stageA": "manifest/g5_stageA.json", "stageB": "manifest/g5_stageB.json"}}
    out.update(record())
    (g.MAN / "g5.json").write_text(json.dumps(out, indent=1))
    print(f"G5: {out['verdict']}; breakdown scale {out['breakdown_scale']}")
    return out


if __name__ == "__main__":
    require_helios()
    {"stageA": stage_a, "stageB": stage_b, "final": final}[sys.argv[1]]()
