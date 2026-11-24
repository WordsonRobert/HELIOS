"""Diagnostic (not a gate score): characterise the old wavepacket3d.pyc vs the
converged reference on SYNTHETIC M1 (REGISTRATION.md R1), and test the G1
conjecture that the gap is Strang time-step error, by varying dt and the grid
of the OLD code only.  Metric: P_S1(t) on the 0.5 fs output grid, 0-200 fs."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from helios_ref.fock import FockBasis, propagate
from helios_ref.model import lvc_two_state
from helios_ref.old_code import run_old

T = np.round(np.arange(0, 401) * 0.5, 10)
M1 = lvc_two_state(0.116370886464, (0.0, 0.2), 0.0, 0.0, 0.1)
fb = FockBasis(M1, 64)
H, psi0 = fb.hamiltonian(), fb.initial_state((0, 1))
theta_M1 = [0.0, 0.2, 0, 0, 0, 0, 0.1, 0.0]
out = {"metric": "P_S1(t), |S2,0> start, t in [0,200] fs on 0.5 fs grid", "runs": []}
for N, Qmax, dt in [(32, 5.0, 0.5), (32, 5.0, 0.25), (32, 5.0, 0.125), (32, 5.0, 0.0625), (48, 7.0, 0.5), (48, 7.0, 0.0625)]:
    t0 = time.time()
    r = run_old("wavepacket3d", theta=theta_M1, t_end=200.0, dt=dt, N_grid=N, Q_max=Qmax, elec=1)
    t, p = r["t"], r["pops"][:, 0]
    # The old code labels its output times itself (for dt < 0.5 they are not k*0.5);
    # compare against the reference evaluated at the old code's own labels, and at
    # labels shifted by +-dt to detect a labelling offset.
    def gap(shift):
        tt = np.clip(t + shift, 0, None)
        rr = fb.populations(propagate(H, psi0, tt, method="eig"))[:, 0]
        return p - rr
    d = gap(0.0)
    i = int(np.argmax(np.abs(d)))
    row = dict(N_grid=N, Q_max=Qmax, dt=dt, n_out=len(t), first_labels=[float(x) for x in t[:4]],
               max_abs_dP_S1=float(abs(d[i])), t_of_max=float(t[i]), rms_dP_S1=float(np.sqrt(np.mean(d ** 2))),
               dP_S1_at_last=float(d[-1]),
               max_abs_dP_S1_if_label_plus_dt=float(np.max(np.abs(gap(+dt)))),
               max_abs_dP_S1_if_label_minus_dt=float(np.max(np.abs(gap(-dt)))),
               seconds=round(time.time() - t0, 1))
    out["runs"].append(row); print(row, flush=True)
(Path(__file__).resolve().parents[2] / "manifest/diag_old3d_discrepancy.json").write_text(json.dumps(out, indent=1))
