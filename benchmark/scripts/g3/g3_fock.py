"""G3 reference propagator run (REGISTRATION.md R3): Fock basis, matrix-free H, Chebyshev.
One rung per call, output every DT_REF/2 so the run serves both as s_ref (subsampled
to DT_REF) and as s_big for the rung below. Usage: g3_fock.py --model G3a|G3b --rung k"""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, DATA, DT_REF, LADDER, S2, T_END, load_model, on_grid, quantities  # noqa: E402

sys.path.insert(0, str(BENCH))
from helios_ref.cheb import FockMF, propagate_segments  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["G3a", "G3b"])
    ap.add_argument("--rung", type=int, required=True)
    a = ap.parse_args()
    require_helios()
    nb = LADDER[a.model][a.rung]
    m = load_model(a.model)
    t0 = time.time()
    mf = FockMF(m, nb)
    lo, hi = mf.spectral_bounds()
    dt = DT_REF[a.model] / 2
    print(f"{a.model} L{a.rung} nbasis {nb} dim {mf.dim} bounds ({lo:.4f}, {hi:.4f}) dt_out {dt}", flush=True)
    last = [time.time()]

    def mon(t, p):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"  t={t:8.2f} fs  P2={p[S2]:.5f}  norm-1={p.sum()-1:.1e}  wall {time.time()-t0:.0f} s", flush=True)

    tt, pops, topw, psi, info = propagate_segments(mf, mf.initial_state(S2), [(T_END[a.model], dt)],
                                                   bounds=(lo, hi), monitor=mon)
    DATA.mkdir(parents=True, exist_ok=True)
    npz = DATA / f"{a.model}_fock_L{a.rung}.npz"
    np.savez(npz, times=tt, pops=pops)
    tr, pr = on_grid(tt, pops, DT_REF[a.model])
    out = {"script": "scripts/g3/g3_fock.py", "model": a.model, "rung": a.rung, "nbasis": list(nb),
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH, capture_output=True,
                                        text=True).stdout.strip(),
           "dt_out_run": dt, "dt_ref": DT_REF[a.model], "t_end": T_END[a.model],
           f"X_out{DT_REF[a.model]}": quantities(a.model, tr, pr[:, S2]),
           f"X_out{dt}": quantities(a.model, tt, pops[:, S2]),
           "top2_level_weight_max_per_mode": [float(x) for x in topw], "cheb": info,
           "wall_s": time.time() - t0,
           "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "data": str(npz)}
    out.update(record())
    (BENCH / f"manifest/g3_{a.model}_fock_L{a.rung}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
