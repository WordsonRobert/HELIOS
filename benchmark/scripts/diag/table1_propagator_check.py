"""Diagnostic (not a gate score): does the surviving 29 May wavepacket3d bytecode
reproduce Table 1's stored D_dyn (data_gen/pyrazine/pyrazine_FRHM_results.h5,
written 28 May 21:32 by core/frhm.py)?  Rebuilds the perturbation grid with the
old frhm.build_perturbation_grid, propagates a few points with the old
propagate_wavepacket_3D using frhm.py's own arguments (lines 142-143, 153-154:
200.0 fs, 0.5 fs, N=32, Q_max=5.0) and recomputes D_dyn with frhm.compute_all_metrics.
Run in the Python 3.11 env; cwd is set to a scratch dir so no relative path in
the old code can touch data_gen/."""
import io, contextlib, json, os, sys, tempfile
from pathlib import Path
import h5py, numpy as np

HELIOS = Path(__file__).resolve().parents[3]
BENCH = HELIOS / "benchmark"
sys.path.insert(0, str(BENCH / "evidence" / "old_pyc"))
v1 = h5py.File(HELIOS / "data_gen/pyrazine/pyrazine_FRHM_results.h5", "r")
fimf = h5py.File(HELIOS / "data_gen/pyrazine/pyrazine_FIM.h5", "r")
theta_star, FIM_v1, FIM_file = v1["theta_star"][()], v1["FIM"][()], fimf["FIM"][()]
os.chdir(tempfile.mkdtemp())
import core.frhm as F
from core.wavepacket3d import propagate_wavepacket_3D as W
q = lambda f, *a, **k: (lambda b: (f(*a, **k)))(contextlib.redirect_stdout(io.StringIO()).__enter__())
out = {"FIM_v1_vs_FIM_h5_maxabs": float(np.max(np.abs(FIM_v1 - FIM_file)))}
all_theta, labels = F.build_perturbation_grid(theta_star, FIM_file)
all_theta = np.asarray(all_theta)
idx = [0, 1, 50, 100, 150, 199]
with contextlib.redirect_stdout(io.StringIO()):
    t_ref, p_ref = W(theta_star, 200.0, 0.5, N_grid=32, Q_max=5.0)
rows = []
for i in idx:
    with contextlib.redirect_stdout(io.StringIO()):
        t_a, p_a = W(all_theta[i], 200.0, 0.5, N_grid=32, Q_max=5.0)
    m = F.compute_all_metrics(all_theta[i], theta_star, FIM_file, p_ref, p_a, t_ref)
    rows.append({"idx": i, "stratum": str(labels[i]),
                 "d_dyn_stored": float(v1["d_dyn"][i]), "d_dyn_recomputed": float(m["d_dyn"]),
                 "frhm_stored": float(v1["frhm"][i]), "frhm_recomputed": float(m["frhm"])})
    r = rows[-1]
    print(f"idx {i:3d} {r['stratum']}: D_dyn stored {r['d_dyn_stored']:.12e} recomputed {r['d_dyn_recomputed']:.12e} "
          f"rel {abs(r['d_dyn_recomputed']/r['d_dyn_stored']-1):.2e} | FRHM rel {abs(r['frhm_recomputed']/r['frhm_stored']-1):.2e}")
out["rows"] = rows
out["P_S2_ref_at_50_200"] = [float(np.real(p_ref)[100, 1]), float(np.real(p_ref)[400, 1])]
print("FIM v1 vs pyrazine_FIM.h5:", out["FIM_v1_vs_FIM_h5_maxabs"], "| 3D ref P_S2(50,200):", out["P_S2_ref_at_50_200"])
(BENCH / "manifest/diag_table1_propagator.json").write_text(json.dumps(out, indent=1))
