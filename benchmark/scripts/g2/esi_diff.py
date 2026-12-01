"""G2 pre-registration evidence: element-by-element ESI diffs and facts read off
the published MCTDH population files. No propagation happens here.

Sources (all read in this session):
  ESI PDF  c8cp05662e2_suppl.pdf   -> literature/plasser2019_esi_tables.json (transcription)
  ESI zip  c8cp05662e1_suppl.zip   -> ResearchData/Fig4/{Params_MR-CIS,Params_MR-CISD,pop_diab_*.out}
  local    molecules/so2_3state/data/{so2_3state_kdc.h5, so2_soc_mrcis.h5}   (MR-CIS, pre-existing)
  SHARC    sharc/examples/SHARC_LVC/LVC.template (software example, not literature)
Writes manifest/g2_esi_diff.json.
"""
from __future__ import annotations

import os
import hashlib
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy
import scipy.constants as sc

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
from helios_ref import sharc_lvc  # noqa: E402

DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
LIT = DATA_ROOT / "literature/plasser2019"
ZIP4 = LIT / "esi_zip/ResearchData/Fig4"
HELIOS = BENCH.parent
SHARC_EX = HELIOS / "sharc/examples/SHARC_LVC/LVC.template"

EH_EV_CODATA = sc.physical_constants["Hartree energy in eV"][0]
EH_CM_CODATA = sc.physical_constants["hartree-inverse meter relationship"][0] / 100.0
EH_EV_SHARC = 27.211396132          # sharc/bin/SHARC_LVC.py:57 (HARTREE_TO_EV)
EH_CM_SHARC = 219474.6              # sharc/bin/SHARC_LVC.py:56 (CM_TO_HARTREE = 1/219474.6)
CM_EV = sc.h * sc.c / sc.e * 100.0  # exact SI


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


ESI = json.loads((BENCH / "literature/plasser2019_esi_tables.json").read_text())
ROWS = ["1A1", "1B1", "1A2", "1B2", "3B1", "3B2", "3A2"]
ROWKEY = {"1A1": (1, 1), "1B1": (1, 2), "1A2": (1, 3), "1B2": (1, 4),
          "3B1": (3, 1), "3B2": (3, 2), "3A2": (3, 3)}          # (mult, state) in LVC.template
LAMKEY = {"1A1/1B2": (1, 1, 4), "1B1/1A2": (1, 2, 3), "3B1/3A2": (3, 1, 3)}


def lvc_dicts(t):
    eps = {(m, s): v for m, s, v in t.eps}
    kap = {(m, s, md): v for m, s, md, v in t.kappa}
    lam = {(m, a, b, md): v for m, a, b, md, v in t.lam}
    return eps, kap, lam


def diff_lvc_table(tab, t, eh_ev):
    """ESI eV table vs zip template (Hartree) converted with eh_ev."""
    eps, kap, lam = lvc_dicts(t)
    modes = t.vib_modes()                 # [7, 8, 9]
    m1a1, m2a1, mb2 = modes               # assignment checked separately (mode_character)
    out = []
    for r in ROWS:
        ms = ROWKEY[r]
        row = tab["rows"][r]
        for col, key in (("eps", ms), ("k1a1", ms + (m1a1,)), ("k2a1", ms + (m2a1,))):
            esi = row[col]
            src = (eps if col == "eps" else kap).get(key, None)
            zipv = None if src is None else src * eh_ev
            if esi is None and zipv in (None, 0.0):
                continue
            out.append({"elem": f"{col}[{r}]", "esi": esi, "zip": zipv,
                        "diff": None if (esi is None or zipv is None) else zipv - esi})
    for lk, (m, a, b) in LAMKEY.items():
        zipv = lam.get((m, a, b, mb2), None)
        zipv = None if zipv is None else zipv * eh_ev
        out.append({"elem": f"lambda_b2[{lk}]", "esi": tab["lambda_b2"][lk], "zip": zipv,
                    "diff": None if zipv is None else zipv - tab["lambda_b2"][lk]})
    # anything in the template that the table does not list
    listed_k = {ROWKEY[r] + (md,) for r in ROWS for md in (m1a1, m2a1)}
    extra = [f"kappa{k}" for k in kap if k not in listed_k and kap[k] != 0]
    extra += [f"lambda{k}" for k in lam if (k[0], k[1], k[2]) not in LAMKEY.values() or k[3] != mb2]
    extra += [f"eps{k}" for k in eps if k not in ROWKEY.values() and eps[k] != 0]
    return out, extra


def summarize(rows, half_ulp):
    d = [abs(r["diff"]) for r in rows if r["diff"] is not None]
    missing = [r["elem"] for r in rows if r["diff"] is None and not (r["esi"] in (None, 0.0) and r["zip"] in (None, 0.0))]
    return {"n_compared": len(d), "max_abs_diff": max(d) if d else None,
            "n_over_half_last_digit": int(sum(x > half_ulp * (1 + 1e-9) for x in d)),
            "half_last_digit": half_ulp, "missing_on_one_side": missing}


def diff_soc(tabm, t, eh_cm):
    S = t.soc
    nm = S.shape[0]
    tab = np.array(tabm["matrix"])                # (13, 9): rows all states, cols triplets
    zipcm = S.real[:, 4:] * eh_cm
    d = zipcm - tab
    full_sym = float(np.max(np.abs(S - S.T)))
    herm = float(np.max(np.abs(S - S.conj().T)))
    ss_block = float(np.max(np.abs(S[:4, :4])))
    return {"max_abs_diff_cm": float(np.max(np.abs(d))),
            "argmax": [int(x) for x in np.unravel_index(np.argmax(np.abs(d)), d.shape)],
            "n_over_0.005cm": int(np.sum(np.abs(d) > 0.005 * (1 + 1e-6))),
            "soc_imag_max": float(np.max(np.abs(S.imag))),
            "soc_max_asym": full_sym, "soc_max_nonherm": herm,
            "singlet_singlet_block_max": ss_block, "nmstates": nm}


def mode_character(v0_path):
    """Change of S-O bond lengths and O-S-O angle along each nonzero-frequency normal mode."""
    L = [ln for ln in Path(v0_path).read_text().splitlines() if ln.strip()]
    g = [k for k, ln in enumerate(L) if ln.strip() == "Geometry"][0]
    atoms = [L[g + 1 + a].split() for a in range(3)]
    xyz = np.array([[float(w) for w in a[2:5]] for a in atoms])
    mass = np.array([float(a[5]) for a in atoms])
    f = [k for k, ln in enumerate(L) if ln.strip() == "Frequencies"][0]
    om = np.array([float(x) for x in L[f + 1].split()])
    n = [k for k, ln in enumerate(L) if ln.strip() == "Mass-weighted normal modes"][0]
    V = np.array([[float(x) for x in L[n + 1 + i].split()] for i in range(9)])
    sqm = np.repeat(np.sqrt(mass), 3)

    def geo(x):
        x = x.reshape(3, 3)
        r1, r2 = x[1] - x[0], x[2] - x[0]
        ang = np.degrees(np.arccos(r1 @ r2 / np.linalg.norm(r1) / np.linalg.norm(r2)))
        return np.linalg.norm(r1), np.linalg.norm(r2), ang

    out = []
    for i in np.where(np.abs(om) > 1e-8)[0]:
        dx = V[:, i] / sqm * 1e-3
        a = np.array(geo(xyz.ravel() + dx)); b = np.array(geo(xyz.ravel() - dx))
        dr1, dr2, dang = (a - b) / 2
        kind = ("bend" if abs(dang) > 1e2 * max(abs(dr1), abs(dr2)) else
                "sym_stretch" if dr1 * dr2 > 0 else "antisym_stretch")
        out.append({"mode_1based": int(i + 1), "omega_cm": float(om[i] * EH_CM_SHARC),
                    "d_r1": float(dr1), "d_r2": float(dr2), "d_angle_deg": float(dang), "kind": kind})
    return out


def published_curve(path, triplet_groups):
    # Fields are fixed-width and can run together ("0.00000-0.00000"), so parse by regex.
    rows = [[float(x) for x in re.findall(r"-?\d+\.\d+", ln)] for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: ragged rows after regex parse")
    A = np.array(rows)
    t, P = A[:, 0], A[:, 1:]
    S1, S2 = P[:, 1], P[:, 2]                          # 1B1, 1A2 (S0 = 1A1 is column 1)
    Y = P[:, 4:].sum(1)
    i = int(np.argmax(S2 > S1))
    tc = t[i - 1] + (t[i] - t[i - 1]) * (S1[i - 1] - S2[i - 1]) / ((S1[i - 1] - S2[i - 1]) - (S1[i] - S2[i]))
    w = lambda a, b: (t >= a) & (t <= b)
    return {"md5": md5(path), "n_rows": int(len(t)), "dt_out_fs": float(np.median(np.diff(t))),
            "t_end": float(t[-1]), "print_decimals": 5,
            "first_sample_P1A2_gt_P1B1_fs": float(t[i]),
            "linear_interp_crossing_fs": float(tc),
            "P1B1_P1A2_at_samples_around": [[float(t[i - 1]), float(S1[i - 1]), float(S2[i - 1])],
                                            [float(t[i]), float(S1[i]), float(S2[i])]],
            "triplet_sum_at_700": float(Y[-1]),
            "triplet_sum_range_690_700": [float(Y[w(690, 700)].min()), float(Y[w(690, 700)].max())],
            "triplet_sum_range_650_700": [float(Y[w(650, 700)].min()), float(Y[w(650, 700)].max())],
            "triplet_sum_mean_650_700": float(Y[w(650, 700)].mean()),
            "per_multiplet_at_700_README_order": {k: float(P[-1, idx].sum()) for k, idx in triplet_groups.items()},
            "singlets_at_700": [float(x) for x in P[-1, :4]],
            "norm_min_max": [float(P.sum(1).min()), float(P.sum(1).max())],
            "S0_max": float(P[:, 0].max()), "S3_max": float(P[:, 3].max())}


def main():
    res = {"script": "scripts/g2/esi_diff.py", "scipy": scipy.__version__,
           "constants": {"Eh_eV_scipy_CODATA": EH_EV_CODATA, "Eh_cm_scipy_CODATA": EH_CM_CODATA,
                         "Eh_eV_SHARC_LVC_py": EH_EV_SHARC, "Eh_cm_SHARC_LVC_py": EH_CM_SHARC,
                         "cm_to_eV_exact_SI": CM_EV},
           "files": {p.name: md5(p) for p in [LIT / "c8cp05662e1_suppl.zip", LIT / "c8cp05662e2_suppl.pdf",
                                               ZIP4 / "Params_MR-CISD/LVC.template", ZIP4 / "Params_MR-CISD/V0.txt",
                                               ZIP4 / "Params_MR-CIS/LVC.template", ZIP4 / "Params_MR-CIS/V0.txt"]}}
    T = {"MR-CISD": sharc_lvc.read(ZIP4 / "Params_MR-CISD/LVC.template"),
         "MR-CIS": sharc_lvc.read(ZIP4 / "Params_MR-CIS/LVC.template")}
    for lvl, tab, soc in (("MR-CISD", "S2_MRCISD", "S4_MRCISD_cm"), ("MR-CIS", "S1_MRCIS", "S3_MRCIS_cm")):
        t = T[lvl]
        r = {"states": t.states, "vib_modes": t.vib_modes(),
             "omega_cm_zip_x_SHARC": [float(t.omega_all[m - 1] * EH_CM_SHARC) for m in t.vib_modes()],
             "omega_cm_zip_x_CODATA": [float(t.omega_all[m - 1] * EH_CM_CODATA) for m in t.vib_modes()],
             "omega_cm_esi": ESI["omega_cm"]}
        for name, c in (("CODATA", EH_EV_CODATA), ("SHARC", EH_EV_SHARC)):
            rows, extra = diff_lvc_table(ESI[tab], t, c)
            r[f"lvc_vs_{tab}_conv_{name}"] = summarize(rows, 5e-7)
            if name == "CODATA":
                r[f"lvc_rows_{tab}"] = rows
                r["template_terms_not_in_table"] = extra
        for name, c in (("CODATA", EH_CM_CODATA), ("SHARC", EH_CM_SHARC)):
            r[f"soc_vs_{soc}_conv_{name}"] = diff_soc(ESI[soc], t, c)
        r["zpe_eV"] = float(0.5 * sum(t.omega_all) * EH_EV_CODATA)
        res[lvl] = r
    res["zpe_paper_p62_eV"] = 0.1915
    res["mode_character_MR-CISD_V0"] = mode_character(ZIP4 / "Params_MR-CISD/V0.txt")
    res["V0_files_identical_CIS_CISD"] = md5(ZIP4 / "Params_MR-CISD/V0.txt") == md5(ZIP4 / "Params_MR-CIS/V0.txt")

    # local h5 files vs ESI Table S1 / S3
    loc = {}
    with h5py.File(HELIOS / "molecules/so2_3state/data/so2_3state_kdc.h5") as h:
        E, K, L, wcm = h["E_s"][()], h["kappa"][()], h["lambda"][()], h["omega_cm"][()]
        loc["kdc_attrs_mode_labels"] = h.attrs["mode_labels"]
        tab = ESI["S1_MRCIS"]["rows"]
        d = []
        for k, r in enumerate(["1B1", "1A2", "1B2"]):
            d += [E[k] - tab[r]["eps"], K[0, k] - tab[r]["k1a1"], K[1, k] - tab[r]["k2a1"]]
        d += [L[2, 0, 1] - ESI["S1_MRCIS"]["lambda_b2"]["1B1/1A2"]]
        loc["kdc_vs_S1_max_abs_diff_eV"] = float(np.max(np.abs(d)))
        loc["kdc_vs_S1_n_compared"] = len(d)
        loc["kdc_omega_vs_esi_max_abs_cm"] = float(np.max(np.abs(wcm - ESI["omega_cm"])))
        loc["kdc_lambda_nonzero"] = [[int(i) for i in ix] + [float(L[tuple(ix)])] for ix in np.argwhere(L != 0)]
    with h5py.File(HELIOS / "molecules/so2_3state/data/so2_soc_mrcis.h5") as h:
        labs = [x.decode() for x in h["coupling_labels"][()]]
        vals = h["soc_cm"][()]
        ev = h["soc_ev"][()]
    S3 = np.array(ESI["S3_MRCIS_cm"]["matrix"])
    rl, cl = ESI["soc_row_labels"], ESI["soc_col_labels"]
    per = []
    for lab, v, e in zip(labs, vals, ev):
        a, b = lab.split("_")
        esi = S3[rl.index(a), cl.index(b)]
        per.append({"elem": lab, "local_cm": float(v), "esi_cm": float(esi), "diff": float(v - esi),
                    "local_ev_over_cm": float(e / v)})
    have = {tuple(lab.split("_")) for lab in labs}
    absent = [[rl[i], cl[j], float(S3[i, j])] for i in range(13) for j in range(9)
              if S3[i, j] != 0 and (rl[i], cl[j]) not in have]
    loc["soc_mrcis_elementwise"] = per
    loc["soc_mrcis_max_abs_diff_cm"] = float(max(abs(p["diff"]) for p in per))
    loc["esi_S3_nonzero_absent_from_local"] = absent
    loc["n_esi_S3_nonzero"] = int(np.count_nonzero(S3))
    res["local_files"] = loc

    # SHARC software example vs ESI zip MR-CISD (both in Hartree)
    ex = sharc_lvc.read(SHARC_EX)
    z = T["MR-CISD"]
    o1, W01, W11 = ex.W_hartree(); o2, W02, W12 = z.W_hartree()
    res["sharc_example_vs_zip_MRCISD"] = {
        "states_equal": ex.states == z.states,
        "max_abs_diff_omega_Eh": float(np.max(np.abs(o1 - o2))),
        "max_abs_diff_W0_Eh": float(np.max(np.abs(W01 - W02))),
        "max_abs_diff_W1_Eh": float(np.max(np.abs(W11 - W12))),
        "template_md5": md5(SHARC_EX)}

    trip_mctdh = {"T1": [4, 5, 6], "T2": [7, 8, 9], "T3": [10, 11, 12]}     # README '**' order
    res["published_MCTDH_MRCISD_fig4f"] = published_curve(ZIP4 / "pop_diab_MCTDH-SD.out", trip_mctdh)
    res["published_MCTDH_MRCIS_fig4c"] = published_curve(ZIP4 / "pop_diab_MCTDH.out", trip_mctdh)

    out = BENCH / "manifest/g2_esi_diff.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
