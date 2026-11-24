"""Diagnostic (not a gate score): which propagator could have produced the
reference trajectory printed in logs/window_analysis.log?  Runs each surviving
old candidate on the stored pyrazine theta_star and prints the quantities the
log prints (P_S2 at 0, 50, 200 fs; first S2 minimum; first recurrence peak)."""
import json, sys
from pathlib import Path
import h5py, numpy as np
from scipy.signal import argrelmin, argrelmax, find_peaks
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from helios_ref.old_code import run_old

ROOT = Path(__file__).resolve().parents[3]
th = h5py.File(ROOT / "data_gen/pyrazine/pyrazine_FRHM_results_v3.h5")["theta_star"][()]
out = {"theta_star": th.tolist()}
cands = {
    "propagator.propagate_kdc (Q=0 default)": dict(which="propagator", theta=th.tolist(), psi0_re=[0.0, 1.0], t_end=200.0, dt=0.5),
    "wavepacket3d (29 May pyc, N=32, Qmax=5)": dict(which="wavepacket3d", theta=th.tolist(), t_end=200.0, dt=0.5, N_grid=32, Q_max=5.0, elec=1),
}
for name, kw in cands.items():
    r = run_old(**kw)
    t, p = r["t"], r["pops"]
    s2 = p[:, 1]
    i50, i200 = int(np.argmin(abs(t - 50))), int(np.argmin(abs(t - 200)))
    rec = {"P_S2(0)": s2[0], "P_S2(50)": s2[i50], "P_S2(200)": s2[i200],
           "max|dP|": float(np.max(np.abs(p - p[0]))),
           "argrelmin_first_t": (float(t[argrelmin(s2)[0][0]]) if len(argrelmin(s2)[0]) else None),
           "argrelmax_first_t": (float(t[argrelmax(s2)[0][0]]) if len(argrelmax(s2)[0]) else None),
           "find_peaks(-s2)_first_t": (float(t[find_peaks(-s2)[0][0]]) if len(find_peaks(-s2)[0]) else None),
           "find_peaks(s2)_first_t": (float(t[find_peaks(s2)[0][0]]) if len(find_peaks(s2)[0]) else None),
           "argmin_t": float(t[np.argmin(s2)])}
    out[name] = {k: (float(v) if v is not None else None) for k, v in rec.items()}
    print(name); [print(f"   {k}: {v}") for k, v in out[name].items()]
Path(__file__).resolve().parents[2].joinpath("manifest/diag_window_analysis.json").write_text(json.dumps(out, indent=1))
