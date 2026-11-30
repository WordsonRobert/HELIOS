"""Local CPU-JAX validation of the G5 GPU path (REGISTRATION.md R5, V1-V3). Run in ~/venvs/helios-jax, limited
to one core (taskset + XLA single-thread flags), so it takes no CPU from Stage A.

  jax_validate.py run       propagate the 9 validation points one at a time (resumable: one npz per point)
                            -> benchmark_data/g5/jax_cpu/<label>.npz
  jax_validate.py compare   V1-V3 against manifest/g5_gpu_ref.npz -> manifest/g5_jax_validation_cpu.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402
import gpu_path as gp  # noqa: E402

OUT = g.DATA / "jax_cpu"


def fname(label):
    return OUT / (label.replace(":", "_") + ".npz")


def run():
    if g.sha256_file(g.DIR_FILE) != gp.DIRECTIONS_SHA256:
        sys.exit("direction file sha256 differs from R5")
    OUT.mkdir(parents=True, exist_ok=True)
    env = gp.env_record()
    prop = gp.Propagator(1)
    print(f"compile {prop.compile():.1f} s; {prop.info}; env {env['jax']} {env['backend']}", flush=True)
    for label, th in gp.val_points():
        p = fname(label)
        if p.exists():
            print(f"{label}: done earlier", flush=True)
            continue
        t0 = time.time()
        P = prop.propagate([th])[0]
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez(tmp, pops=P, theta=th, label=label, wall_s=time.time() - t0, info=json.dumps(prop.info),
                 env=json.dumps(env))
        tmp.replace(p)
        print(f"{label}: {time.time() - t0:.0f} s, P_S1(120) = {P[-1, 0]:.10f}", flush=True)


def compare():
    yj, walls = {}, {}
    for label, th in gp.val_points():
        z = np.load(fname(label))
        if not np.array_equal(z["theta"], th):
            sys.exit(f"{label}: theta differs from the registered point")
        yj[label] = z["pops"]
        walls[label] = float(z["wall_s"])
        env = json.loads(str(z["env"]))
    res = gp.compare(yj)
    res.update({"script": "scripts/g5/jax_validate.py compare", "registration": "R5", "device": "CPU (1 core)",
                "env_of_runs": env, "wall_s": walls, "points": [l for l, _ in gp.val_points()],
                "data": {l: str(fname(l)) for l in yj}, "data_sha256": {l: g.sha256_file(fname(l)) for l in yj}})
    (g.MAN / "g5_jax_validation_cpu.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("V1", "V2", "V3", "pass")}, indent=1))


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]]()
