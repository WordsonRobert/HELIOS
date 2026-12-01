"""G6 generator check (REGISTRATION.md R1 §G6 step 1, set-up R7): dH/dgamma at gamma = 0 in
  (i)   the current core/hamiltonian.py (source, read with ast; never imported for physics);
  (ii)  the old 30 May hamiltonian.py bytecode (_ham30.pyc, run in an isolated subprocess): H(gamma) at random Q
        for gamma = +-d, central difference, compared with Q_j^2 on the off-diagonal;
  (iii) the published pyrazine and butatriene-cation models (fixed text with citations; symmetry selection rule);
  (iv)  the G6 model itself (helios_ref/g6ext.py): dH/dgamma = sigma_x (x) Q_10a^2, checked against fock.py.
Writes manifest/g6_generator.json. Rule (R1): dH/dgamma == 0 in an implementation -> "parameterisation artefact".
"""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6common as g  # noqa: E402

from helios_ref.provenance import record, require_helios  # noqa: E402

REPO = g.BENCH.parent
OLD = g.BENCH / "evidence" / "old_pyc"

_OLD_SCRIPT = r"""
import sys, json, importlib
sys.path.insert(0, sys.argv[1])
import numpy as np
H = importlib.import_module('core._ham30')
f = H.build_H_KDC_general
rng = np.random.default_rng(20261201)
N, M = 2, 4
E = [0.0, 0.9]; om = [0.0936, 0.074, 0.1273, 0.1568]
kap = [list(rng.standard_normal(M) * 0.1) for _ in range(N)]
lam = [[list(np.zeros(M)), list(rng.standard_normal(M) * 0.1)], [None, list(np.zeros(M))]]
lam[1][0] = lam[0][1]
res = []
d = 1e-3
for trial in range(5):
    Q = rng.standard_normal(M) * 1.5
    def Hg(gv):
        gam = [[list(np.zeros(M)), list(gv)], [list(gv), list(np.zeros(M))]]
        return np.asarray(f(np.array(E), np.array(om), np.array(kap), np.array(lam), np.array(gam), Q))
    for j in range(M):
        e = np.zeros(M); e[j] = d
        dH = (Hg(e) - Hg(-e)) / (2 * d)
        res.append({'Q': Q.tolist(), 'j': j, 'dH_offdiag': float(np.real(dH[0, 1])), 'Q_j_sq': float(Q[j] ** 2),
                    'dH_diag_max': float(np.max(np.abs(np.real(np.diag(dH)))))})
    H0 = Hg(np.zeros(M))
    res.append({'Q': [0.0] * M, 'check': 'Q = 0', 'dH_offdiag_at_Q0': float(np.real(
        (np.asarray(f(np.array(E), np.array(om), np.array(kap), np.array(lam),
                      np.array([[list(np.zeros(M)), [d] * M], [[d] * M, list(np.zeros(M))]]), np.zeros(M)))
         - np.asarray(f(np.array(E), np.array(om), np.array(kap), np.array(lam),
                        np.array([[list(np.zeros(M)), [-d] * M], [[-d] * M, list(np.zeros(M))]]), np.zeros(M))))[0, 1]) / (2 * d))})
import inspect
print(json.dumps({'signature': str(inspect.signature(f)), 'rows': res}))
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def current_code():
    p = REPO / "core" / "hamiltonian.py"
    tree = ast.parse(p.read_text())
    fn = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    bh = fn["build_H"]
    args = [a.arg for a in bh.args.args]
    names = {n.id for n in ast.walk(bh) if isinstance(n, ast.Name)}
    loads_gamma = "gamma" in {n.id for n in ast.walk(fn["load_params"]) if isinstance(n, ast.Name)}
    git = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", "core/hamiltonian.py"],
                         capture_output=True, text=True).stdout.strip()
    zero = ("gamma" not in args) and ("gamma" not in names)
    return {"file": "core/hamiltonian.py", "sha256": sha(p), "last_commit": git,
            "build_H_arguments": args, "gamma_referenced_in_build_H": "gamma" in names,
            "load_params_loads_gamma": loads_gamma,
            "statement": "H_ij(Q) = delta_ij [E_i + sum_m kappa_mi Q_m] + sum_m lam_mij Q_m (docstring and body). "
                         "gamma is read from the h5 file by load_params but is not an argument of build_H and never "
                         "enters H.",
            "dH_dgamma": "identically 0" if zero else "not identically 0",
            "label": "PARAMETERISATION ARTEFACT (R1): any I_gg = 0 from this code is trivial" if zero else "",
            "evidence_label": "(a) by inspection of the source (ast)"}


def old_bytecode():
    out = subprocess.run([sys.executable, "-I", "-B", "-c", _OLD_SCRIPT, str(OLD)], capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr[-2000:]}
    r = json.loads(out.stdout.strip().splitlines()[-1])
    rows = [x for x in r["rows"] if "j" in x]
    err = max(abs(x["dH_offdiag"] - x["Q_j_sq"]) for x in rows)
    q0 = [x for x in r["rows"] if x.get("check") == "Q = 0"][0]["dH_offdiag_at_Q0"]
    return {"file": "benchmark/evidence/old_pyc/core/_ham30.pyc (30 May core/hamiltonian.py, line 54)",
            "sha256": sha(OLD / "core" / "_ham30.pyc"), "function": "build_H_KDC_general" + r["signature"],
            "statement": "off-diagonal coupling_nm(Q) = sum_j lambda_nm,j Q_j + sum_j gamma_nm,j Q_j^2 (disassembly "
                         "lines 52-56); gamma enters linearly, not as gamma^2.",
            "n_checks": len(rows), "max_abs_dH_dgamma_minus_Qj2": err,
            "max_abs_diag_dH": max(x["dH_diag_max"] for x in rows),
            "dH_dgamma_at_Q0": q0,
            "dH_dgamma": "Q_j^2 (x) sigma_x (nonzero at gamma = 0)" if err <= 1e-9 else "UNEXPECTED",
            "note": "As a function of the nuclear coordinate this is not 0. The old frozen-nuclei propagators evaluate "
                    "H at fixed sampled Q; at Q = 0 the off-diagonal term vanishes (G1 root cause).",
            "label": "not a parameterisation artefact (dH/dgamma != 0)", "evidence_label": "(a) reproduced by running "
            "the bytecode", "rows": r["rows"]}


def published():
    return {
        "pyrazine": [
            {"source": "Worth, Meyer & Cederbaum, J. Chem. Phys. 105, 4412 (1996), doi:10.1063/1.472327, Eq. (10) and "
                       "Table I (the G3a/G4P model)",
             "gamma": "no quadratic term of any kind: H = H0 + diag(-D, D) + lambda Q_10a sigma_x + sum_T kappa Q_T. "
                      "An off-diagonal gamma Q_10a^2 sigma_x is absent (its value is 0 by omission)."},
            {"source": "Schneider & Domcke, Chem. Phys. Lett. 150, 235 (1988), doi:10.1016/0009-2614(88)80034-4, "
                       "Eq. (1a,b)",
             "gamma": "no quadratic term; off-diagonal lambda Q_10a only."},
            {"source": "Hahn & Stock, Phys. Chem. Chem. Phys. 3, 2331 (2001), doi:10.1039/b100168j, Eqs. (15)-(19) "
                       "and Table 1",
             "gamma": "quadratic terms only on the diagonal: h_nn = E_n + h0 + sum_j kappa_j^(n) q_j + gamma_j^(n) q_j^2 "
                      "(Eq. 17), with gamma_10a^(1) = gamma_10a^(2) = -0.0180 eV (S1, S2); the S1-S2 coupling is "
                      "h_12 = lambda q_10a only (Eq. 18). No off-diagonal q_10a^2 term."}],
        "butatriene_cation": [
            {"source": "Cattarius, Worth, Meyer & Cederbaum, J. Chem. Phys. 115, 2088 (2001), doi:10.1063/1.1384872",
             "gamma": "linear, quadratic and bilinear vibronic coupling (abstract). Whether any off-diagonal "
                      "quadratic term on the torsion appears in their tables was not verified here from the full text: "
                      "label (c)."}],
        "selection_rule": "S1 (B3u) x S2 (B2u) = B1g in D2h pyrazine; Q_10a is b1g, so Q_10a^2 is ag and "
                          "<S1| d2H/dQ_10a^2 |S2> must transform as B1g: it vanishes by symmetry. The same holds for "
                          "X 2B2g / A 2B2u of the butatriene cation with the au torsion (Q^2 is ag, B2g x B2u = Au). "
                          "Label (a) given the point-group assignments.",
        "conclusion": "In the published models gamma (off-diagonal Q_c^2 sigma_x) is a symmetry-forbidden term with "
                      "value 0; it is not a parameter of those models. Added as a parameter (as here), "
                      "dH/dgamma = Q_c^2 sigma_x != 0 at gamma = 0, so I_gg = 0 there is not a parameterisation "
                      "artefact; the published diagonal gamma (Hahn & Stock) commutes with Pi and is a different "
                      "parameter."}


def g6_model():
    from helios_ref.fock import FockBasis
    from helios_ref.g6ext import SIGMA_X, FockMFG
    f, params, theta, dH = g.family()
    nb = (6, 4, 3, 3)
    fb = FockBasis(f.model(f.theta_star), nb)
    V = fb.dH("W2", (g.CMODE, g.CMODE, 0, 1))
    rng = np.random.default_rng(3)
    v = rng.standard_normal((2, *nb)) + 1j * rng.standard_normal((2, *nb))
    fm = FockMFG(f.model(f.theta_star), nb)
    q = np.empty_like(v)
    fm._Q2(v, g.CMODE, q)
    err = float(np.max(np.abs(np.tensordot(SIGMA_X, q, axes=(1, 0)).ravel() - V @ v.ravel())))
    return {"file": "helios_ref/g6ext.py", "dH_dgamma": "sigma_x (x) Q_10a^2 (exact single-mode Q^2), for every gamma",
            "check_vs_fock_dH_W2_maxabs": err, "nonzero": bool(V.nnz > 0), "parameter_list": params,
            "gamma_star": float(theta[-1])}


def main():
    require_helios()
    out = {"script": "scripts/g6/generator_check.py", "registration": "R1 §G6, set-up R7",
           "current_code": current_code(), "old_30May_bytecode": old_bytecode(), "published": published(),
           "g6_model": g6_model()}
    out.update(record())
    (g.MAN / "g6_generator.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v.get("dH_dgamma") if isinstance(v, dict) else None) for k, v in out.items()}, indent=1))
    print(out["old_30May_bytecode"].get("max_abs_dH_dgamma_minus_Qj2"), out["old_30May_bytecode"].get("error"))


if __name__ == "__main__":
    main()
