"""Score G4 exactly as registered (REGISTRATION.md R1, R1a, R4). Reads manifests through
provenance.load_manifest (rule 0.8) and their npz data; writes manifest/g4.json and
figures/g4_fd_sweep.png. Re-runnable: missing pieces are PENDING."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

from helios_ref import plotstyle  # noqa: E402
from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

MAN = c.BENCH / "manifest"
B = c.BAR
PROV = {}


def man(name):
    d, label = load_manifest(MAN / f"{name}.json", required=False)
    if d is not None:
        PROV[name] = label
    return d


def npz(m):
    return np.load(m["data"])


def tl(fam, k, step):
    m = man(f"g4_{fam}_tl_L{k}_dt{step}")
    if m is None:
        return None
    d = npz(m)
    return {"m": m, "y": d["pops"][1:], "J": d["J"][1:]}          # t_k, k = 1..K


def fisher(J):
    """J (K, N, P) -> I = J^T J / sigma^2 over all (k, n)."""
    Jf = J.reshape(-1, J.shape[-1])
    return Jf.T @ Jf / c.SIGMA ** 2


def j_columns(Jref, Jcmp):
    """Per-column G4.0b comparison of Jref against Jcmp (Jcmp is the denominator)."""
    allmax = float(np.max(np.abs(Jcmp)))
    cols, ok = [], True
    for i in range(Jcmp.shape[-1]):
        cm = float(np.max(np.abs(Jcmp[..., i])))
        diff = float(np.max(np.abs(Jref[..., i] - Jcmp[..., i])))
        if cm >= B["G4.0b_null_thr"] * allmax:
            e, bar, kind = diff / cm, B["G4.0b"], "relative"
        else:
            e, bar, kind = diff, B["G4.0b_null_abs"] * allmax, "absolute (near-null column)"
        cols.append({"E_J": e, "bar": bar, "kind": kind, "pass": e <= bar})
        ok &= e <= bar
    return cols, bool(ok)


def eig_desc(I, f):
    w, V = np.linalg.eigh(0.5 * (I + I.T))
    E_idx = [i for i, (k, idx, _) in enumerate(f.params) if k == "W0" and idx[0] == idx[1]]
    u = np.zeros(I.shape[0])
    u[E_idx] = 1.0 / np.sqrt(len(E_idx))
    return {"eig": w.tolist(), "lambda_min": float(w[0]), "lambda_max": float(w[-1]),
            "cond": float(w[-1] / w[0]) if w[0] > 0 else None, "v_min": V[:, 0].tolist(),
            "E_sum_direction": {"params": [f.params[i][2] for i in E_idx], "uIu": float(u @ I @ u),
                                "norm_Iu": float(np.linalg.norm(I @ u)), "uIu_over_lambda_max": float(u @ I @ u / w[-1])}}


def g43(I):
    sym = float(np.max(np.abs(I - I.T)) / np.max(np.abs(I)))
    w = np.linalg.eigvalsh(0.5 * (I + I.T))
    return {"sym_rel": sym, "sym_pass": sym <= B["G4.3_sym"], "lambda_min": float(w[0]), "lambda_max": float(w[-1]),
            "psd_pass": bool(w[0] >= -B["G4.3_psd"] * w[-1]), "pass": bool(sym <= B["G4.3_sym"] and w[0] >= -B["G4.3_psd"] * w[-1])}


def score_family(name):
    f = c.FAMILIES[name]()
    P, rungs = len(f.params), sorted(f.ladder)
    res = {"source": f.source, "params": [p[2] for p in f.params], "theta_star": f.theta_star.tolist(),
           "T_F": f.T_F, "dt_F": f.dt_F, "init_state": f.base.state_labels[f.init_state], "ladder_pairs": {}}
    # ---- G4.0 E_big over the ladder
    s_ref = None
    for k in rungs[:-1]:
        a, b = tl(name, k, 1.0), tl(name, k + 1, 0.5)
        if a is None or b is None:
            continue
        Ey = float(np.max(np.abs(a["y"] - b["y"])))
        cols, jok = j_columns(a["J"], b["J"])
        ok = Ey <= B["G4.0a"] and jok
        res["ladder_pairs"][f"L{k}_vs_L{k + 1}"] = {"E_big_y": Ey, "E_J_max": max(x["E_J"] for x in cols if x["kind"] == "relative"),
                                                   "J_columns": cols, "pass": ok,
                                                   "wall_s": [x["m"].get("wall_s", x["m"].get("wall_s_this_process")) for x in (a, b)]}
        if ok:
            s_ref = k
            break
    res["s_ref_rung"] = s_ref
    top = f"L{rungs[-2]}_vs_L{rungs[-1]}"
    if s_ref is None:
        res["G4.0"] = "BLOCKED" if top in res["ladder_pairs"] else "PENDING"
        res["verdict"] = res["G4.0"]
        return res, f
    R, Bg = tl(name, s_ref, 1.0), tl(name, s_ref + 1, 0.5)
    I_ref, I_big = fisher(R["J"]), fisher(Bg["J"])

    # ---- G4.2 FD sweep at s_ref
    sweep = {}
    for ri, r in enumerate(c.FD_REL):
        h = f.fd_steps(r)
        runs = [[man(f"g4_{name}_fd_L{s_ref}_r{ri}_p{i}_{s}") for s in ("p", "m")] for i in range(P)]
        if not all(x is not None for pr in runs for x in pr):
            continue
        assert all(pr[0]["h"] == h[i] == pr[1]["h"] for i, pr in enumerate(runs))
        Jfd = np.stack([(npz(pr[0])["pops"][1:] - npz(pr[1])["pops"][1:]) / (2 * h[i]) for i, pr in enumerate(runs)], -1)
        sweep[ri] = {"r": r, "J": Jfd, "I": fisher(Jfd)}
    g42 = {"n_steps_run": len(sweep), "n_steps_registered": len(c.FD_REL)}
    r_star = None
    if len(sweep) == len(c.FD_REL):
        e = {ri: float(np.max(np.abs(s["I"] - I_ref)) / np.max(np.abs(I_ref))) for ri, s in sweep.items()}
        r_star = min(e, key=e.get)
        Is = sweep[r_star]["I"]
        nb = {ri: float(np.max(np.abs(Is - sweep[ri]["I"])) / np.max(np.abs(Is))) for ri in (r_star - 1, r_star + 1) if ri in sweep}
        plateau = any(v <= B["G4.2"] for v in nb.values())
        g42.update({"e_r": {str(c.FD_REL[k]): v for k, v in e.items()}, "r_star": c.FD_REL[r_star], "r_star_index": r_star,
                    "e_r_star": e[r_star], "neighbour_self_consistency": {str(c.FD_REL[k]): v for k, v in nb.items()},
                    "plateau": plateau, "pass": bool(plateau and e[r_star] <= B["G4.2"]),
                    "h_star": f.fd_steps(c.FD_REL[r_star]).tolist(),
                    "J_FD_vs_TL_columns": j_columns(sweep[r_star]["J"], R["J"])[0]})
        g42["G4.3_on_I_FD_r_star"] = g43(Is)
    res["G4.2"] = g42

    # ---- independent integrator (0.3'(ii)) and the independent J
    ind = {}
    if name == "G4S":
        a, b = man("g4_G4S_so_ind"), man("g4_G4S_so_check")
        ind["method"] = "split-operator (helios_ref/grid_so.py lean), R3b box"
        X, Xc = (npz(a)["pops"][1:] if a else None), (npz(b)["pops"][1:] if b else None)
        edges = [x["edge_norm_max"] for x in (a, b) if x]
        ind["edge_norm_max"] = {"ind": a["edge_norm_max"] if a else None, "check": b["edge_norm_max"] if b else None}
        edge_ok = all(e <= 1e-6 for e in edges) and len(edges) == 2
        fdtag = lambda ri, i, s: f"g4_G4S_sofd_r{ri}_p{i}_{s}"
    else:
        a, b = man(f"g4_G4P_expm_L{s_ref}"), man(f"g4_G4P_expm_L{s_ref + 1}")
        ind["method"] = "fock.py sparse H + scipy expm_multiply (split-operator grid does not fit, R4)"
        X, Xc = (npz(a)["pops"][1:] if a else None), (npz(b)["pops"][1:] if b else None)
        edge_ok = True
        fdtag = lambda ri, i, s: f"g4_G4P_expmfd_L{s_ref}_r{ri}_p{i}_{s}"
    if X is not None and Xc is not None:
        ind["X_ind_vs_check"] = float(np.max(np.abs(X - Xc)))
        ind["E_ind_y"] = float(np.max(np.abs(R["y"] - X)))
        ind["valid"] = bool(edge_ok and ind["X_ind_vs_check"] <= B["G4.0a"])
    Jind = None
    if r_star is not None:
        h = f.fd_steps(c.FD_REL[r_star])
        runs = [[man(fdtag(r_star, i, s)) for s in ("p", "m")] for i in range(P)]
        ind["fd_runs_done"] = sum(x is not None for pr in runs for x in pr)
        ind["fd_runs_needed"] = 2 * P
        if all(x is not None for pr in runs for x in pr):
            Jind = np.stack([(npz(pr[0])["pops"][1:] - npz(pr[1])["pops"][1:]) / (2 * h[i]) for i, pr in enumerate(runs)], -1)
            if name == "G4S":
                ind["fd_edge_norm_max"] = max(x["edge_norm_max"] for pr in runs for x in pr)
            ind["J_ind_columns"], ind["J_ind_pass"] = j_columns(R["J"], Jind)
    res["independent"] = ind

    # ---- G4.0 verdict
    pair = res["ladder_pairs"][f"L{s_ref}_vs_L{s_ref + 1}"]
    if "valid" in ind and Jind is not None:
        errbar_y = max(pair["E_big_y"], ind["E_ind_y"])
        g40a = bool(ind["valid"] and errbar_y <= B["G4.0a"])
        g40b = bool(pair["pass"] and ind["J_ind_pass"] and (name != "G4S" or ind["fd_edge_norm_max"] <= 1e-6))
        res["G4.0a"] = {"errbar_y": errbar_y, "E_big_y": pair["E_big_y"], "E_ind_y": ind["E_ind_y"], "pass": g40a}
        res["G4.0b"] = {"E_big_J_max": pair["E_J_max"],
                        "E_ind_J_max": max(x["E_J"] for x in ind["J_ind_columns"] if x["kind"] == "relative"), "pass": g40b}
        res["G4.0"] = "PASS" if (g40a and g40b) else "BLOCKED"
    else:
        res["G4.0"] = "PENDING"

    res["G4.3"] = g43(I_ref)
    res["descriptive"] = {"I_s_ref": eig_desc(I_ref, f), "I_s_big": eig_desc(I_big, f)}
    res["I_s_ref"] = I_ref.tolist()

    if res["G4.0"] != "PASS":
        res["verdict"] = res["G4.0"]
    elif "pass" not in g42:
        res["verdict"] = "PENDING"
    else:
        res["verdict"] = "PASS" if (g42["pass"] and res["G4.3"]["pass"]) else "FAIL"
    res["_sweep"] = sweep
    return res, f


def g41():
    out = {}
    for red in c.REDUCED:
        m = man(f"g4_{red}_m2m3")
        if m is None:
            out[red] = None
            continue
        d = npz(m)
        e = float(np.max(np.abs(d["J2"] - d["J3"])) / np.max(np.abs(d["J3"])))
        out[red] = {"nbasis": m["nbasis"], "dim": m["dim"], "E_rel": e, "y_diff": float(np.max(np.abs(d["y2"] - d["y3"]))),
                    "bar": B["G4.1"], "pass": e <= B["G4.1"], "torch": m["torch"]}
    done = all(v is not None for v in out.values())
    return out, ("PENDING" if not done else "PASS" if all(v["pass"] for v in out.values()) else "FAIL")


def main():
    require_helios()
    out = {"script": "scripts/g4/g4_score.py", "registration": "R1, R1a, R4"}
    sweeps = {}
    for name in c.FAMILIES:
        r, f = score_family(name)
        sweeps[name] = (r.pop("_sweep", {}), r)
        out[name] = r
    out["G4.1"], g41v = g41()
    out["G4.1_verdict"] = g41v
    out["G4.4"] = all(out[n]["verdict"] in ("PASS", "FAIL") for n in c.FAMILIES)
    m4 = man("g4_method4")
    if m4:
        Iold = np.array(m4["I_old"])
        wo = np.linalg.eigvalsh(0.5 * (Iold + Iold.T))
        cmp = {"object": m4["object"], "eig_old": wo.tolist(),
               "numerical_rank_old": int(np.sum(wo > 1e-10 * wo[-1]))}
        if "I_s_ref" in out["G4S"]:
            names = out["G4S"]["params"]
            idx = [names.index(m4["mapping_to_G4S"][n]) for n in m4["param_names_old"]]
            Iours = np.array(out["G4S"]["I_s_ref"])[np.ix_(idx, idx)]
            wn = np.linalg.eigvalsh(Iours)
            nrm = lambda A: A / np.trace(A)
            cmp.update({"eig_ours_restricted": wn.tolist(), "numerical_rank_ours_restricted": int(np.sum(wn > 1e-10 * wn[-1])),
                        "trace_normalised_frobenius_diff": float(np.linalg.norm(nrm(Iold) - nrm(Iours)) / np.linalg.norm(nrm(Iours)))})
        out["method4"] = cmp
    else:
        out["method4"] = None
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", str(c.BENCH / "tests")], capture_output=True,
                       text=True, cwd=str(c.BENCH))
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    out["pytest"] = {"returncode": r.returncode, "summary": tail}
    v = [out[n]["verdict"] for n in c.FAMILIES] + [g41v]
    out["verdict"] = ("FAIL" if "FAIL" in v else "PENDING" if "PENDING" in v else "BLOCKED" if "BLOCKED" in v else
                      "PASS" if (out["G4.4"] and r.returncode == 0) else "BLOCKED")
    out["manifest_provenance"] = PROV
    out.update(record())
    (MAN / "g4.json").write_text(json.dumps(out, indent=1, default=str))

    plt = plotstyle.setup()
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.8))
    for name, (sw, rr) in sweeps.items():
        e = rr.get("G4.2", {}).get("e_r")
        if e:
            ax.loglog([float(k) for k in e], list(e.values()), "o-", label=name)
    ax.axhline(B["G4.2"], ls="--", lw=1, color="0.5", label="G4.2 bar 1e-5")
    ax.set(xlabel="relative FD step r", ylabel="max |I_FD − I_TL| / max |I_TL|", title="G4.2 FD step sweep")
    ax.legend()
    fig.tight_layout()
    (c.BENCH / "figures").mkdir(exist_ok=True)
    fig.savefig(c.BENCH / "figures/g4_fd_sweep.png", dpi=150)
    print(json.dumps({n: {"verdict": out[n]["verdict"], "s_ref": out[n].get("s_ref_rung"),
                          "G4.0": out[n].get("G4.0"), "h_star_index": out[n].get("G4.2", {}).get("r_star_index")}
                      for n in c.FAMILIES} | {"G4.1": g41v, "verdict": out["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
