"""Score G3 exactly as registered in REGISTRATION.md R3. Reads run manifests and data;
writes manifest/g3.json and figures/g3_pyrazine_P2.png."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BAR, BENCH, DT_REF, LADDER, MODELS, S2, SCORED, TARGET, TOL, on_grid  # noqa: E402

sys.path.insert(0, str(BENCH))
from helios_ref import plotstyle  # noqa: E402
from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

MAN = BENCH / "manifest"
EDGE_BAR = 1e-6


PROV = {}


def load_npz(path):
    d = np.load(Path(path))
    return d["times"], d["pops"]


def man(name):
    """R3b: refuses a manifest with no env record (unless a listed pre-R3b file) or a foreign env."""
    d, label = load_manifest(MAN / name, required=False)
    if d is not None:
        PROV[name] = label
    return d


def within(q, x):
    if q == "G3a.3":
        return x < TARGET[q]
    return abs(x - TARGET[q]) <= TOL[q]


def score_model(mod):
    dref = DT_REF[mod]
    F = {k: man(f"g3_{mod}_fock_L{k}.json") for k in LADDER[mod]}
    Xr = lambda k: F[k][f"X_out{dref}"]
    Xb = lambda k: F[k][f"X_out{dref / 2}"]
    res = {"source": MODELS[mod]["source"],
           "fock": {k: (None if v is None else {"nbasis": v["nbasis"], f"X_out{dref}": Xr(k),
                                                f"X_out{dref / 2}": Xb(k),
                                                "top2": v["top2_level_weight_max_per_mode"],
                                                "norm_dev": v["cheb"]["max_norm_dev"], "wall_s": v["wall_s"]})
                    for k, v in F.items()}}
    pairs, s_ref = {}, None
    for k in (1, 2, 3):
        if F[k] is None or F[k + 1] is None:
            continue
        E = {q: abs(Xr(k)[q] - Xb(k + 1)[q]) for q in SCORED[mod]}
        ok = all(E[q] <= BAR[q] for q in E)
        pairs[f"L{k}_vs_L{k + 1}"] = {"E_big": E, "pass": ok}
        if ok and s_ref is None:
            s_ref = k
    res["ladder_pairs"], res["s_ref_rung"] = pairs, s_ref

    pre = "_R3a" if mod == "G3b" else ""          # R3a: G3b box tail margin 5 (user-approved)
    if mod == "G3b":
        r3 = man("g3_G3b_so_ind.json")
        res["R3_record"] = None if r3 is None else {
            "verdict_under_R3": "BLOCKED" if r3["edge_norm_max"] > EDGE_BAR else "n/a",
            "X_ind_edge_norm_max": r3["edge_norm_max"], "box": r3["box"], "npts": r3["npts"], "X": r3["X"]}
    ind, chk = man(f"g3_{mod}{pre}_so_ind.json"), man(f"g3_{mod}{pre}_so_check.json")
    res["so_registration"] = "R3a" if mod == "G3b" else "R3"
    res["so"] = {r: (None if v is None else {kk: v[kk] for kk in ("npts", "box", "dt", "X", "edge_norm_max",
                                                                   "edge_by_end", "max_norm_dev", "wall_s",
                                                                   "maxrss_MB")})
                 for r, v in (("X_ind", ind), ("check", chk))}
    so_ok, so_reason = None, None
    if ind is not None and ind["edge_norm_max"] > EDGE_BAR:
        so_ok, so_reason = False, f"X_ind edge norm {ind['edge_norm_max']:.2e} > {EDGE_BAR:g} (registered validity check)"
    elif ind is not None and chk is not None:
        E = {q: abs(ind["X"][q] - chk["X"][q]) for q in SCORED[mod]}
        edge_ok = chk["edge_norm_max"] <= EDGE_BAR
        so_ok = edge_ok and all(E[q] <= BAR[q] for q in E)
        res["so_self_check"] = {"E": E, "check_edge_ok": edge_ok}
        so_reason = None if so_ok else "SO self-check failed"
    elif ind is None:
        so_reason = "X_ind not run"
    else:
        so_reason = "check run not run"
    res["so_valid"], res["so_reason"] = so_ok, so_reason

    verdict = "PENDING"
    if s_ref is not None:
        R, B = Xr(s_ref), Xb(s_ref + 1)
        scored = {}
        for q in SCORED[mod]:
            Eb = abs(R[q] - B[q])
            Ei = abs(R[q] - ind["X"][q]) if ind is not None else None
            eb = max(Eb, Ei) if Ei is not None else None
            scored[q] = {"X": R[q], "target": TARGET[q], "tol": TOL[q], "dev": R[q] - TARGET[q],
                         "E_big": Eb, "E_ind": Ei, "errbar": eb, "bar": BAR[q], "within_tol": within(q, R[q])}
            if q == "G3a.3":
                scored[q]["margin_below_0.2"] = TARGET[q] - R[q]
        conv = bool(so_ok) and all(s["errbar"] is not None and s["errbar"] <= s["bar"] for s in scored.values())
        res["scored"], res["convergence_demonstrated"] = scored, conv
        res["diag_s_ref"] = R["diag"]
        if so_ok is None:
            verdict = "PENDING"                  # independent integrator not finished
        elif not conv:
            verdict = "BLOCKED"
        else:
            verdict = "PASS" if all(s["within_tol"] for s in scored.values()) else "FAIL"
    elif pairs and all(not p["pass"] for p in pairs.values()) and "L3_vs_L4" in pairs:
        verdict = "BLOCKED"
    if so_ok is False:
        verdict = "BLOCKED"
    res["verdict"] = verdict
    return res


def main():
    require_helios()
    out = {"script": "scripts/g3/g3_score.py", "registration": "R3",
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH, capture_output=True,
                                        text=True).stdout.strip()}
    for mod in ("G3a", "G3b"):
        out[mod] = score_model(mod)
    base = MAN / "g3_G3b_R3a_so_check_base_py313.json"
    chk = out["G3b"]["so"]["check"]
    note = ("The first R3a check run was cut off at t = 1118 fs by an abrupt reboot "
            "(logs/g3_G3b_R3a_so_check_INTERRUPTED.log). It was relaunched under base Python 3.13.11 / numpy 2.4.6 "
            "by mistake (logs/g3_G3b_R3a_so_check_base_py313.log), then rerun under the helios env as R3b requires "
            "(logs/g3_G3b_R3a_so_check.log); only the helios run is scored.")
    if base.exists() and chk is not None:
        b = json.loads(base.read_text())
        c = json.loads((MAN / "g3_G3b_R3a_so_check.json").read_text())
        tb, pb = load_npz(b["data"])
        tc, pc = load_npz(c["data"])
        same_t = tb.shape == tc.shape and float(np.max(np.abs(tb - tc))) == 0.0
        out["G3b"]["check_env_comparison"] = {
            "base_py313_X": b["X"]["G3b"], "helios_X": c["X"]["G3b"],
            "abs_diff_X": abs(b["X"]["G3b"] - c["X"]["G3b"]),
            "max_abs_diff_populations_all_t": float(np.max(np.abs(pb - pc))) if same_t else None,
            "same_output_times": same_t,
            "edge_norm_max": {"base_py313": b["edge_norm_max"], "helios": c["edge_norm_max"]},
            "bar_G3b": BAR["G3b"]}
    out["G3b"]["so_environment_note"] = note
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", str(BENCH / "tests")],
                       capture_output=True, text=True, cwd=str(BENCH))
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    out["pytest"] = {"returncode": r.returncode, "summary": tail,
                     "python": sys.version.split()[0], "numpy": np.__version__}
    v = [out[m]["verdict"] for m in ("G3a", "G3b")]
    out["verdict"] = ("FAIL" if "FAIL" in v else "PENDING" if "PENDING" in v else
                      "BLOCKED" if "BLOCKED" in v else "PASS" if r.returncode == 0 else "BLOCKED")
    out["verdict_note"] = ("PASS additionally requires the full pytest suite (rule 0.6): "
                           f"{tail} (Python {out['pytest']['python']})")
    out["figure_digitisation"] = ("None. Every G3 target is a number stated in the papers' text (Worth 1996 "
                                  "p. 4421; Schneider & Domcke 1988 p. 241). No value was read from a published "
                                  "figure, so no digitisation method or digitisation uncertainty applies. "
                                  "R3 registered no digitised target.")

    plt = plotstyle.setup()
    S = plotstyle.SERIES
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.8))
    for a_, mod, tmax in ((ax[0], "G3a", 120.0), (ax[1], "G3b", 1200.0)):
        r = out[mod]
        k = r["s_ref_rung"] or max((kk for kk, vv in r["fock"].items() if vv), default=None)
        if k is None:
            continue
        d = np.load(Path(man(f"g3_{mod}_fock_L{k}.json")["data"]))
        t, P = on_grid(d["times"], d["pops"], DT_REF[mod])
        a_.plot(t, P[:, S2], color=S[0], lw=1.4, label=f"P2, Fock L{k}" + (" (s_ref)" if r["s_ref_rung"] else ""))
        so = man(f"g3_{mod}{'_R3a' if mod == 'G3b' else ''}_so_ind.json")
        if so:
            ds = np.load(Path(so["data"]))
            a_.plot(ds["times"], ds["pops"][:, S2], color=S[1], lw=0.9, ls=(0, (4, 2)),
                    label="P2, split-operator X_ind" + ("" if r["so_valid"] is not False else " (invalid: edge)"))
        if mod == "G3a":
            a_.axhspan(0.14 - 0.03, 0.14 + 0.03, xmin=0, xmax=70 / 120, color=S[2], alpha=0.15, lw=0)
            a_.axhspan(0.48 - 0.03, 0.48 + 0.03, xmin=70 / 120, xmax=100 / 120, color=S[3], alpha=0.15, lw=0)
            a_.set_title("G3a: Worth, Meyer & Cederbaum 1996, 4-mode model (bands: registered target ± tol)")
        else:
            a_.axhspan(0.25, 0.35, xmin=600 / 1200, xmax=1.0, color=S[2], alpha=0.15, lw=0)
            a_.set_title("G3b: Schneider & Domcke 1988, 3-mode model (band: 0.3 ± 0.05 over 600–1200 fs)")
        a_.set_xlim(0, tmax); a_.set_ylim(0, 1); a_.set_ylabel("diabatic P2")
        a_.legend(fontsize=7, loc="upper right")
    ax[1].set_xlabel("t (fs)")
    fig.tight_layout()
    (BENCH / "figures").mkdir(exist_ok=True)
    fig.savefig(BENCH / "figures/g3_pyrazine_P2.png", dpi=150)
    out["manifest_provenance"] = PROV
    out.update(record())
    (MAN / "g3.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
