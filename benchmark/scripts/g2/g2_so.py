"""G2 independent integrator: Strang split-operator FFT (REGISTRATION.md R2)."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, BOX, BOX_R2A, DATA, T_END, T_FINE, DT_COARSE, load_model, t_inv, yield_at  # noqa

sys.path.insert(0, str(BENCH))
from helios_ref.grid_so import GridSO  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--npts", type=str, required=True, help="N or n7,n8,n9")
ap.add_argument("--dt", type=float, required=True)
ap.add_argument("--reg", choices=["R2", "R2a"], default="R2")
ap.add_argument("--box", type=str, default=None,
                help="DIAGNOSTIC ONLY: override the registered box, 'lo,hi;lo,hi;lo,hi'")
a = ap.parse_args()
require_helios()
box = (BOX if a.reg == "R2" else BOX_R2A) if a.box is None else [tuple(float(x) for x in b.split(",")) for b in a.box.split(";")]
diag = a.box is not None
npts = [int(x) for x in a.npts.split(",")] * (3 if "," not in a.npts else 1)
model = load_model()
t0 = time.time()
g = GridSO(model, npts, box=box, lean=True)
psi0 = g.gaussian_state(np.eye(model.n_states)[1])
print(f"grid {npts} dt {a.dt} setup {time.time()-t0:.0f} s, maxrss "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB", flush=True)
last = [time.time()]


def mon(t, p):
    if time.time() - last[0] > 60 or abs(t - T_END) < 1e-9:
        last[0] = time.time()
        print(f"  t={t:7.3f} fs  P1B1={p[1]:.5f} P1A2={p[2]:.5f} Y={p[4:].sum():.5f} norm-1={p.sum()-1:.1e}"
              f"  wall {time.time()-t0:.0f} s", flush=True)


tag = ("R2a_" if (a.reg == "R2a" and not diag) else "") + f"so_n{a.npts.replace(',', 'x')}_dt{a.dt}" + ("_DIAG_box" + a.box.replace(",", "_").replace(";", "__") if diag else "")
times, pops, edge, _ = g.propagate_lean(
    psi0, [(T_FINE, a.dt, 1), (T_END, a.dt, int(round(DT_COARSE / a.dt)))], edge=4, monitor=mon)
np.savez_compressed(DATA / f"{tag}.npz", times=times, pops=pops)
res = {"script": "scripts/g2/g2_so.py", "npts": npts, "dt": a.dt, "box": box,
       "DIAGNOSTIC_not_registered": diag, "registration": a.reg, "edge_by_end": g.edge_by_end,
       "marginal_max": {f"mode{j}": {"Q": g.axes[j].tolist(), "rho": g.marginal_max[j].tolist()} for j in range(3)},
       "t_inv": t_inv(times, pops), "Y700": yield_at(times, pops, T_END),
       "pops_700": pops[-1].tolist(), "edge_norm_max": edge,
       "max_norm_dev": float(np.max(np.abs(pops.sum(1) - 1))),
       "wall_s": time.time() - t0, "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
       "data": str(DATA / f"{tag}.npz")}
res.update(record())
(BENCH / f"manifest/g2_{tag}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1), flush=True)
