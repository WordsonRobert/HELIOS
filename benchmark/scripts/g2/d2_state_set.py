"""R2a diagnostic D2 (never scored): Y(700) with states removed from the LVC(MR-CISD) model.
Fock basis L3, Chebyshev, 0-700 fs at 0.5 fs. The reference model is not modified (a copy is reduced)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, DATA, LADDER, T_END, DT_COARSE, I_1B1, TRIPLETS, load_model  # noqa

sys.path.insert(0, str(BENCH))
from helios_ref.cheb import FockMF, propagate_segments  # noqa: E402
from helios_ref.model import VibronicModel  # noqa: E402

VARIANTS = {"D2a": [0], "D2b": [3], "D2c": [0, 3]}       # 0 = 1A1 (S0), 3 = 1B2 (highest singlet)
ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=list(VARIANTS), required=True)
a = ap.parse_args()
full = load_model()
keep = [i for i in range(full.n_states) if i not in VARIANTS[a.variant]]
m = VibronicModel(omega=full.omega.copy(), W0=full.W0[np.ix_(keep, keep)].copy(),
                  W1=full.W1[:, keep][:, :, keep].copy(),
                  state_labels=[full.state_labels[i] for i in keep], note=f"{a.variant}: removed {VARIANTS[a.variant]}")
mf = FockMF(m, LADDER[3])
t0 = time.time()
lo, hi = mf.spectral_bounds()
last = [time.time()]


def mon(t, p):
    if time.time() - last[0] > 120 or abs(t - T_END) < 1e-9:
        last[0] = time.time()
        print(f"  t={t:7.3f} fs  wall {time.time()-t0:.0f} s", flush=True)


times, pops, topw, psi, info = propagate_segments(mf, mf.initial_state(keep.index(I_1B1)),
                                                  [(T_END, DT_COARSE)], bounds=(lo, hi), monitor=mon)
P = np.zeros((len(times), full.n_states)); P[:, keep] = pops
Y = P[:, TRIPLETS].sum(1)
ref = json.loads((BENCH / "manifest/g2_fock_L3.json").read_text())
res = {"script": "scripts/g2/d2_state_set.py", "diagnostic": a.variant, "removed_state_indices": VARIANTS[a.variant],
       "removed_labels": [full.state_labels[i] for i in VARIANTS[a.variant]], "nbasis": LADDER[3],
       "Y700": float(Y[-1]), "Y700_full_L3": ref["Y700"], "dY": float(Y[-1] - ref["Y700"]),
       "registered_prediction": "|dY| <= 1e-3", "prediction_holds": bool(abs(Y[-1] - ref["Y700"]) <= 1e-3),
       "top2": [float(x) for x in topw], "cheb": info, "wall_s": time.time() - t0}
np.savez_compressed(DATA / f"d2_{a.variant}.npz", times=times, pops=P)
(BENCH / f"manifest/g2_{a.variant}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1), flush=True)
