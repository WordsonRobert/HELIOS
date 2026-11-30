"""Score G5 exactly as registered (REGISTRATION.md G5 (R1) and set-up R5). Written and committed before any
G5 result exists. Re-runnable: missing pieces are PENDING.

  g5_score.py stageA   Stage A (scored): eps = 1e-4, 3e-4, scipy expm_multiply at L3 (local manifests,
                       loaded through provenance.load_manifest, rule 0.8) -> manifest/g5_stageA.json
  g5_score.py stageB   Stage B (descriptive): the 6 other scales from the GPU Chebyshev path, merged by
                       scripts/g5/merge_stageB.py (index manifest/g5_stageB_chunks.json), plus the Stage A
                       scales from g5_stageA.json -> breakdown scale -> manifest/g5_stageB.json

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


def man(name):
    d, label = load_manifest(g.MAN / f"{name}.json", required=False)
    if d is not None:
        PROV[name] = label
    return d


def pops(m, check_sha=True):
    if check_sha and "data_sha256" in m and g.sha256_file(m["data"]) != m["data_sha256"]:
        raise RuntimeError(f"{m['data']}: sha256 differs from its manifest")
    return np.load(m["data"])["pops"][1:]                        # t_k, k = 1..120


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


def stage_a():
    D = g.load_directions()
    I = g.I_star()
    setup = json.loads(g.SETUP_FILE.read_text())
    m0 = man(f"g4_{g.G4_Y0_TAG}")
    if g.sha256_file(m0["data"]) != setup["y_star_expm"]["npz_sha256"]:
        raise RuntimeError("G4 expm y(theta*) npz differs from the sha256 recorded in g5_setup.json")
    y0 = pops(m0)
    out = {"script": "scripts/g5/g5_score.py stageA", "registration": "G5 (R1), set-up R5", "model": "G4P",
           "propagator": "fock.py sparse H + scipy expm_multiply, L3 (33,45,33,23)",
           "I_source": setup["I_source"], "I_sha256_float64": g.I_SHA256,
           "y_star": f"manifest/g4_{g.G4_Y0_TAG}.json (G4 run, reused: settings identical, R5)",
           "directions_sha256": setup["directions_sha256"], "scales": {}, "label": "(b)"}
    missing, dy_all, Dexpm0 = [], [], {}
    for k in g.STAGE_A:
        F, Dd, dy = [], [], []
        for d in range(g.N_DIR):
            m = man(f"g5_{g.tag_expm(k, d)}")
            if m is None:
                missing.append(g.tag_expm(k, d))
                continue
            if m["directions_sha256"] != setup["directions_sha256"]:
                raise RuntimeError(f"{g.tag_expm(k, d)} used a different direction file")
            n2 = float(np.linalg.norm(pops(m) - y0))
            F.append(frhm(I, D["dtheta"][k, d]))
            Dd.append(n2 / g.SIGMA)
            dy.append(n2)
            if k == 0:
                Dexpm0[d] = n2 / g.SIGMA
        dy_all += dy
        if len(F) == g.N_DIR:
            st = scale_stats(F, Dd)
            st["checks"], st["pass"] = scored_pass(st)
            st["breakdown"] = breakdown(st)
            st["min_dy2"] = float(min(dy))
            out["scales"][str(g.SCALES[k])] = st
        else:
            out["scales"][str(g.SCALES[k])] = {"status": "PENDING", "done": len(F)}

    # precision check (R5)
    rep = man(f"g5_{g.TAG_EXPM0_REP}")
    m4 = man("g4_G4P_expm_L4")
    floor = {"L3_vs_L4_expm_2norm": float(np.linalg.norm(y0 - pops(m4))),
             "repeat_2norm": float(np.linalg.norm(y0 - pops(rep))) if rep else None,
             "repeat_maxabs": float(np.max(np.abs(y0 - pops(rep)))) if rep else None}
    prec = {"floor": floor, "factor": g.PRECISION_FACTOR}
    if rep is not None:
        nf = max(floor["L3_vs_L4_expm_2norm"], floor["repeat_2norm"])
        prec["noise_floor_2norm"] = nf
        prec["bar_2norm"] = g.PRECISION_FACTOR * nf
        if dy_all:
            prec["min_dy2_scored_so_far"] = float(min(dy_all))
        if not missing:
            prec["min_dy2_eps1e-4"] = out["scales"][str(g.SCALES[0])]["min_dy2"]
            prec["min_dy2_all_scored"] = float(min(dy_all))
            prec["pass"] = bool(min(dy_all) >= g.PRECISION_FACTOR * nf)
    out["precision"] = prec

    # Chebyshev spot-check (R5)
    c0 = man(f"g5_{g.TAG_CHEB0}")
    spot = {"dirs": g.CHEB_SPOT, "bar": g.CHEB_SPOT_BAR, "rows": []}
    if c0 is not None:
        yc0 = pops(c0)
        spot["y_star_cheb_vs_expm_maxabs"] = float(np.max(np.abs(yc0 - y0)))
        for d in g.CHEB_SPOT:
            m = man(f"g5_{g.tag_cheb(0, d)}")
            if m is None or d not in Dexpm0:
                continue
            Dc = float(np.linalg.norm(pops(m) - yc0)) / g.SIGMA
            spot["rows"].append({"dir": d, "D_expm": Dexpm0[d], "D_cheb": Dc, "rel": abs(Dexpm0[d] - Dc) / Dc})
        if len(spot["rows"]) == len(g.CHEB_SPOT):
            spot["max_rel"] = max(r["rel"] for r in spot["rows"])
            spot["pass"] = bool(spot["max_rel"] <= g.CHEB_SPOT_BAR)
    out["cheb_spot"] = spot
    for t in g.CHEB_SPOT:
        if man(f"g5_{g.tag_cheb(0, t)}") is None:
            missing.append(g.tag_cheb(0, t))
    for t in (g.TAG_CHEB0, g.TAG_EXPM0_REP):
        if man(f"g5_{t}") is None:
            missing.append(t)

    out["missing"] = len(missing)
    if missing:
        out["verdict"] = "PENDING"
    elif not prec["pass"] or not spot["pass"]:
        out["verdict"] = "BLOCKED"
        out["blocked_by"] = [n for n, ok in (("precision", prec["pass"]), ("cheb_spot", spot["pass"])) if not ok]
    else:
        out["verdict"] = "PASS" if all(out["scales"][str(g.SCALES[k])]["pass"] for k in g.STAGE_A) else "FAIL"
    out["provenance"] = PROV
    out.update(record())
    (g.MAN / "g5_stageA.json").write_text(json.dumps(out, indent=1))
    print(f"G5 Stage A: {out['verdict']} (missing {len(missing)})")
    return out


def stage_b():
    """Stage B (descriptive): GPU Chebyshev outputs merged by merge_stageB.py."""
    D = g.load_directions()
    I = g.I_star()
    idx = json.loads((g.MAN / "g5_stageB_chunks.json").read_text())
    if idx["directions_sha256"] != json.loads(g.SETUP_FILE.read_text())["directions_sha256"]:
        raise RuntimeError("Stage B used a different direction file")
    if not idx["gpu_validation"]["pass"]:
        raise RuntimeError("GPU validation did not pass; the GPU path is not used (R5)")
    ystar = {}                                   # per GPU session: its own y_jax(theta*) (R5)
    for sid, s in idx["sessions"].items():
        p = g.DATA / "stageB" / s["y_val_file"]
        if g.sha256_file(p) != s["y_val_sha256"]:
            raise RuntimeError(f"{p}: sha256 differs from the index")
        z = np.load(p)
        ystar[sid] = z["pops"][list(z["labels"]).index("ystar")][1:]
    got = {}
    for ch in idx["chunks"]:
        p = g.DATA / "stageB" / ch["file"]
        if g.sha256_file(p) != ch["sha256"]:
            raise RuntimeError(f"{p}: sha256 differs from the chunk manifest")
        z = np.load(p)
        for s, d, y in zip(z["scale"], z["dir"], z["pops"]):
            got[(int(s), int(d))] = (y[1:], ch["session"])
    stA = json.loads((g.MAN / "g5_stageA.json").read_text())
    out = {"script": "scripts/g5/g5_score.py stageB", "registration": "G5 (R1), set-up R5", "label": "(b)",
           "propagator": "JAX FP64 matrix-free Chebyshev (helios_ref/cheb_jax.py), L3, on " + idx["gpu"],
           "gpu_validation": idx["gpu_validation"], "sessions": idx["sessions"], "stageA_verdict": stA["verdict"], "scales": {}}
    allst = {}
    for k in g.STAGE_A:
        st = stA["scales"].get(str(g.SCALES[k]), {})
        if "spearman_rho" in st:
            allst[k] = {**st, "source": "manifest/g5_stageA.json (expm_multiply)"}
    for k in g.STAGE_B:
        keys = [(k, d) for d in range(g.N_DIR)]
        if not all(x in got for x in keys):
            out["scales"][str(g.SCALES[k])] = {"status": "INCOMPLETE", "done": sum(x in got for x in keys)}
            continue
        F = [frhm(I, D["dtheta"][k, d]) for d in range(g.N_DIR)]
        Dd = [float(np.linalg.norm(got[(k, d)][0] - ystar[got[(k, d)][1]])) / g.SIGMA for d in range(g.N_DIR)]
        st = scale_stats(F, Dd)
        st["breakdown"] = breakdown(st)
        allst[k] = {**st, "source": "GPU Chebyshev"}
    for k, st in allst.items():
        out["scales"][str(g.SCALES[k])] = st
    bd = [g.SCALES[k] for k in sorted(allst) if allst[k]["breakdown"]]
    complete = len(allst) == len(g.SCALES)
    out["breakdown_scale"] = (bd[0] if bd else "none in the registered range") if complete else "INCOMPLETE"
    out.update(record())
    (g.MAN / "g5_stageB.json").write_text(json.dumps(out, indent=1))
    print(f"G5 Stage B: breakdown scale {out['breakdown_scale']}")
    return out


if __name__ == "__main__":
    require_helios()
    {"stageA": stage_a, "stageB": stage_b}[sys.argv[1]]()
