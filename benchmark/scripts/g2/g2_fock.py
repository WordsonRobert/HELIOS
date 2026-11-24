"""G2 reference run: Fock basis rung k (REGISTRATION.md R2), Chebyshev propagation.
Output 0.025 fs on [0, 30] fs (0.05 fs ref grid is a subsample), 0.5 fs to 700 fs."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, DATA, LADDER, T_END, T_FINE, DT_COARSE, load_model, t_inv, subsample, yield_at  # noqa

sys.path.insert(0, str(BENCH))
from helios_ref.cheb import FockMF, propagate_segments  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rung", type=int, required=True)
a = ap.parse_args()
require_helios()
nb = LADDER[a.rung]
model = load_model()
mf = FockMF(model, nb)
t0 = time.time()
lo, hi = mf.spectral_bounds()
print(f"rung {a.rung} nbasis {nb} dim {mf.dim} bounds [{lo:.4f}, {hi:.4f}] eV ({time.time()-t0:.0f} s)", flush=True)
last = [time.time()]


def mon(t, p):
    if time.time() - last[0] > 60 or abs(t - T_END) < 1e-9:
        last[0] = time.time()
        print(f"  t={t:7.3f} fs  P1B1={p[1]:.5f} P1A2={p[2]:.5f} Y={p[4:].sum():.5f} norm-1={p.sum()-1:.1e}"
              f"  wall {time.time()-t0:.0f} s", flush=True)


times, pops, topw, psi, info = propagate_segments(
    mf, mf.initial_state(1), [(T_FINE, 0.025), (T_END, DT_COARSE)], bounds=(lo, hi), monitor=mon)
wall = time.time() - t0
np.savez_compressed(DATA / f"fock_L{a.rung}.npz", times=times, pops=pops)
t05, p05 = subsample(times, pops, 0.05)
res = {"script": "scripts/g2/g2_fock.py", "rung": a.rung, "nbasis": nb, "dim": mf.dim,
       "t_inv_out0.025": t_inv(times, pops), "t_inv_out0.05": t_inv(t05, p05),
       "Y700": yield_at(times, pops, T_END),
       "pops_700": pops[-1].tolist(), "max_P_S0": float(pops[:, 0].max()), "max_P_S3": float(pops[:, 3].max()),
       "top2_level_weight_max_per_mode": [float(x) for x in topw], "cheb": info,
       "wall_s": wall, "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
       "data": str(DATA / f"fock_L{a.rung}.npz")}
res.update(record())
(BENCH / f"manifest/g2_fock_L{a.rung}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1), flush=True)
