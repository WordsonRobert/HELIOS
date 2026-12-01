"""R6 (POST-RESULT amendment): re-score G4S G4.0b with the "null by structure" criterion and write
manifest/g4_amended.json. manifest/g4.json (the R4 verdict) is read, never written.

Criterion for a near-null column (REGISTRATION.md R6):
  (i)   code assertion: no W0/W1/W2 element between {1A1,1B2} and {1B1,1A2}; the generator lies in {1A1,1B2};
        the start lies in {1B1,1A2};
  (ii)  the TL column is exactly 0.0 at every rung/step run (L1..L5);
  (iii) split-operator FD residue at h in {1e-4..1e-7} for eps_1A1 and kappa_1A1_mode7: slope of log10 E_J
        on log10 h in [-1.25, -0.75], and max|dp| = 2 h E_J <= 1e-12 at every h.
Non-null columns: R4's relative bar 1e-5, unchanged. Label (b).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from r6_scaling import H_R6, PARAMS_R6, tag_of  # noqa: E402

from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402

MAN = c.BENCH / "manifest"
SLOPE = (-1.25, -0.75)
DP_MAX = 1e-12
TL_RUNS = ["L1_dt1.0", "L2_dt1.0", "L2_dt0.5", "L3_dt1.0", "L3_dt0.5", "L4_dt1.0", "L4_dt0.5", "L5_dt0.5"]
PROV = {}
SHA = {}


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def man(name):
    d, label = load_manifest(MAN / f"{name}.json", required=False)
    if d is not None:
        PROV[name] = label
    return d


def structure(f):
    lab = f.base.state_labels
    AB, BA = [lab.index("1A1"), lab.index("1B2")], [lab.index("1B1"), lab.index("1A2")]
    m = f.model(f.theta_star)
    decoupled = bool(np.all(m.W0[np.ix_(AB, BA)] == 0) and np.all(m.W1[:, AB][:, :, BA] == 0)
                     and np.all(m.W2 == 0))
    start_ok = f.init_state in BA
    inside = []
    for i in range(len(f.params)):
        E = f.dH_elec(i)[2]
        inside.append({int(x) for x in np.argwhere(E != 0).ravel()} <= set(AB))
    return decoupled, start_ok, inside


def scaling(f):
    out, ok = {}, True
    for i in PARAMS_R6:
        rows = []
        for h in H_R6:
            mp, mm = man(f"g4_{tag_of(i, h, 1)}"), man(f"g4_{tag_of(i, h, -1)}")
            if mp is None or mm is None:
                rows.append({"h": h, "status": "PENDING"})
                continue
            assert mp["h"] == h == mm["h"] and mp["param"] == i == mm["param"]
            # manifests record the path on PARAM; the npz were fetched to c.DATA with sha256 verified (fetch_phase1.sh)
            fp, fm = c.DATA / Path(mp["data"]).name, c.DATA / Path(mm["data"]).name
            pp, pm = np.load(fp)["pops"][1:], np.load(fm)["pops"][1:]
            SHA[fp.name], SHA[fm.name] = _sha(fp), _sha(fm)
            dp = np.abs(pp - pm)
            EJ = float(dp.max() / (2 * h))
            rows.append({"h": h, "E_J": EJ, "E_J_times_h": EJ * h, "max_dp": float(dp.max()),
                         "max_dp_by_state": dp.max(0).tolist(),
                         "edge_norm_max": max(mp["edge_norm_max"], mm["edge_norm_max"])})
        col = {"param": f.params[i][2], "rows": rows}
        if all("E_J" in r for r in rows):
            x, y = np.log10([r["h"] for r in rows]), np.log10([r["E_J"] for r in rows])
            slope = float(np.polyfit(x, y, 1)[0])
            col.update({"slope_log10EJ_log10h": slope, "slope_bar": list(SLOPE),
                        "max_dp_all_h": max(r["max_dp"] for r in rows), "dp_bar": DP_MAX,
                        "E_J_times_h_range": [min(r["E_J_times_h"] for r in rows), max(r["E_J_times_h"] for r in rows)],
                        "pass": bool(SLOPE[0] <= slope <= SLOPE[1] and all(r["max_dp"] <= DP_MAX for r in rows))})
        else:
            col["pass"] = None
        out[f.params[i][2]] = col
    passes = [v["pass"] for v in out.values()]
    return out, (None if None in passes else all(passes))


def main():
    require_helios()
    g4 = json.loads((MAN / "g4.json").read_text())
    f = c.g4s()
    S = g4["G4S"]
    names = S["params"]
    decoupled, start_ok, inside = structure(f)
    tl_max = {}
    for r in TL_RUNS:
        m = man(f"g4_G4S_tl_{r}")
        J = np.load(m["data"])["J"]
        tl_max[r] = [float(np.max(np.abs(J[..., i]))) for i in range(len(names))]
    sc, sc_ok = scaling(f)
    cols = []
    for i, (n, cj) in enumerate(zip(names, S["independent"]["J_ind_columns"])):
        row = {"param": n, "R4": cj}
        if cj["kind"] == "relative":
            row.update({"kind": "relative (R4, unchanged)", "pass": cj["pass"]})
        else:
            tl0 = all(tl_max[r][i] == 0.0 for r in TL_RUNS)
            row.update({"kind": "near-null: null-by-structure test (R6)",
                        "i_code_assertion": bool(decoupled and start_ok and inside[i]),
                        "ii_TL_exactly_zero_all_rungs": tl0,
                        "iii_scaling": ("run" if n in sc else "representatives " + ", ".join(sc)),
                        "R4_h_star_max_dp": cj["E_J"] * 2 * S["G4.2"]["h_star"][i]})
            ok3 = sc_ok
            row["pass"] = None if ok3 is None else bool(row["i_code_assertion"] and tl0 and ok3)
        cols.append(row)
    pair = S["ladder_pairs"][f"L{S['s_ref_rung']}_vs_L{S['s_ref_rung'] + 1}"]
    edge_ok = S["independent"]["fd_edge_norm_max"] <= 1e-6
    cp = [r["pass"] for r in cols]
    g40b = None if None in cp else bool(pair["pass"] and all(cp) and edge_ok)
    g4s = ("PENDING" if g40b is None else
           "PASS" if (S["G4.0a"]["pass"] and g40b and S["G4.2"]["pass"] and S["G4.3"]["pass"]) else
           "BLOCKED" if not g40b else "FAIL")
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", str(c.BENCH / "tests")],
                       capture_output=True, text=True, cwd=str(c.BENCH))
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    g44 = g4["G4P"]["verdict"] in ("PASS", "FAIL") and g4s in ("PASS", "FAIL")
    v = [g4["G4P"]["verdict"], g4s, g4["G4.1_verdict"]]
    verdict = ("FAIL" if "FAIL" in v else "PENDING" if "PENDING" in v else "BLOCKED" if "BLOCKED" in v else
               "PASS" if (g44 and r.returncode == 0) else "BLOCKED")
    out = {"script": "scripts/g4/g4_amend_score.py", "registration": "R6 (POST-RESULT amendment of R1a/R4 G4.0b)",
           "label": "(b)", "R4_verdict_on_record": g4["verdict"], "R4_G4S_verdict_on_record": S["verdict"],
           "R4_manifest": "manifest/g4.json (unchanged)",
           "R4_null_bar_arithmetic": {"bar_abs": S["independent"]["J_ind_columns"][0]["bar"],
                                      "max_J_big": S["independent"]["J_ind_columns"][0]["bar"] / 1e-12,
                                      "fp64_spacing_in_[0.5,1)": float(np.spacing(0.5)),
                                      "needed_max_dp": {names[i]: 2 * S["G4.2"]["h_star"][i] * cj["bar"]
                                                        for i, cj in enumerate(S["independent"]["J_ind_columns"])
                                                        if cj["kind"] != "relative"}},
           "structure": {"no_coupling_between_blocks": decoupled, "start_in_1B1_1A2_block": start_ok,
                         "test": "tests/gate/test_g4s_blocks.py", "theorem": "C6 pop_indep_of_decoupled_block "
                         "(benchmark/theory/THEOREMS.md; elementary proof in R6, label (a); Lean open)"},
           "TL_null_column_max_abs": {r_: {names[i]: tl_max[r_][i] for i in range(len(names))
                                            if S["independent"]["J_ind_columns"][i]["kind"] != "relative"} for r_ in TL_RUNS},
           "scaling_iii": sc, "J_ind_columns_amended": cols,
           "G4S_amended": {"G4.0a": S["G4.0a"]["pass"], "G4.0b_amended": g40b, "G4.2": S["G4.2"]["pass"],
                           "G4.3": S["G4.3"]["pass"], "verdict": g4s},
           "G4P_verdict_R4": g4["G4P"]["verdict"], "G4.1_verdict_R4": g4["G4.1_verdict"], "G4.4_amended": g44,
           "pytest": {"returncode": r.returncode, "summary": tail}, "verdict": verdict, "manifest_provenance": PROV, "npz_sha256": SHA}
    out.update(record())
    (MAN / "g4_amended.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"G4S_amended": g4s, "verdict": verdict, "scaling": {k: (v.get("slope_log10EJ_log10h"), v["pass"])
                                                                          for k, v in sc.items()}}, indent=1))


if __name__ == "__main__":
    main()
