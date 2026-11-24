"""G3 independent integrator (REGISTRATION.md R3): lean Strang split-operator on the
box/grid fixed by scripts/g3/box_rule.py. Usage: g3_so.py --model G3a|G3b [--check]
X_ind: registered grid, Delta t = SO_DT[model][0]; --check: 1.25x grid, Delta t / 2.
Output on the Fock s_ref grid (DT_REF)."""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, DATA, DT_REF, S2, SO_DT, T_END, load_model, quantities  # noqa: E402

sys.path.insert(0, str(BENCH))
from helios_ref.grid_so import GridSO  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["G3a", "G3b"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reg", default="R3", choices=["R3", "R3a"], help="R3a: G3b box with tail margin 5")
    a = ap.parse_args()
    require_helios()
    if a.reg == "R3a" and a.model != "G3b":
        raise SystemExit("R3a changes the G3b box only")
    rule_file = "g3_box_rule_R3a.json" if a.reg == "R3a" else "g3_box_rule.json"
    rule = json.loads((BENCH / "manifest" / rule_file).read_text())[a.model]
    npts = rule["npts_big"] if a.check else rule["npts"]
    box = [tuple(v["box"]) for v in rule["modes"].values()]
    dt = SO_DT[a.model][1 if a.check else 0]
    every = int(round(DT_REF[a.model] / dt))
    m = load_model(a.model)
    t0 = time.time()
    lowmem = a.model == "G3a"                 # 4-mode grids: equal-arithmetic low-memory path (pytest)
    g = GridSO(m, npts, box=box, lean=True, lowmem=lowmem)
    psi0 = g.gaussian_state(np.eye(2)[S2])
    print(f"{a.model} SO grid {npts} box {box} dt {dt} out every {every} setup {time.time()-t0:.0f} s, "
          f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB", flush=True)
    last = [time.time()]

    def mon(t, p):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"  t={t:8.2f} fs  P2={p[S2]:.5f}  norm-1={p.sum()-1:.1e}  wall {time.time()-t0:.0f} s", flush=True)

    prop = g.propagate_lowmem if lowmem else g.propagate_lean
    tt, pops, edge, _ = prop(psi0, [(T_END[a.model], dt, every)], monitor=mon)
    tag = f"{a.model}{'_R3a' if a.reg == 'R3a' else ''}_so_{'check' if a.check else 'ind'}"
    npz = DATA / f"{tag}.npz"
    np.savez(npz, times=tt, pops=pops)
    out = {"script": "scripts/g3/g3_so.py", "model": a.model, "role": "check" if a.check else "X_ind", "registration": a.reg,
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH, capture_output=True,
                                        text=True).stdout.strip(),
           "npts": npts, "box": box, "lowmem_path": lowmem, "dt": dt, "dt_out": DT_REF[a.model],
           "X": quantities(a.model, tt, pops[:, S2]),
           "edge_norm_max": edge, "edge_by_end": g.edge_by_end,
           "max_norm_dev": float(np.max(np.abs(pops.sum(1) - 1))),
           "wall_s": time.time() - t0,
           "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "data": str(npz)}
    out.update(record())
    (BENCH / f"manifest/g3_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("X", "edge_norm_max", "max_norm_dev", "wall_s", "maxrss_MB")}, indent=1))


if __name__ == "__main__":
    main()
