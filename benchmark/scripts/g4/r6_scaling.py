"""R6 (post-result G4 amendment) criterion (iii): split-operator FD residue of a G4S column that is null by
structure, at absolute steps h in {1e-4, 1e-5, 1e-6, 1e-7} eV. One propagation per call:

  r6_scaling.py --param i --h H --sign s      G4S split-operator (R4 X_ind setting) at theta* + s*H*e_i

Same integrator, box, grid and step as R4's sofd runs (scripts/g4/runs.py _so), same checkpointing.
Writes benchmark_data/g4/<tag>.npz and manifest/g4_<tag>.json, tag G4S_r6so_p<i>_h<H>_<p|m>.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import runs  # noqa: E402

from helios_ref.provenance import require_helios  # noqa: E402

H_R6 = [1e-4, 1e-5, 1e-6, 1e-7]
PARAMS_R6 = [0, 4]                       # eps_1A1 (W0 generator), kappa_1A1_mode7 (W1 generator)


def tag_of(param, h, sign):
    return f"G4S_r6so_p{param}_h{h:.0e}_{'p' if sign > 0 else 'm'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", type=int, choices=PARAMS_R6, required=True)
    ap.add_argument("--h", type=float, choices=H_R6, required=True)
    ap.add_argument("--sign", type=int, choices=[1, -1], required=True)
    ap.add_argument("--ckpt-every-s", type=float, default=1800.0)
    a = ap.parse_args()
    require_helios()
    tag = tag_of(a.param, a.h, a.sign)
    if (runs.MAN / f"g4_{tag}.json").exists():
        print(f"{tag} already done")
        return
    ck_args = argparse.Namespace(job="r6so", param=a.param, h=a.h, sign=a.sign, proof=False,
                                 ckpt_every_s=a.ckpt_every_s, ckpt_every_steps=None, abort_after_step=None)
    ck = runs.make_ckpt(ck_args, tag)
    f = c.g4s()
    th = f.theta_star.copy()
    th[a.param] += a.sign * a.h
    t0 = time.time()
    tt, pops, edge, g, npts, dt = runs._so(f, th, False, t0, ck)
    runs.save(tag, {"script": "scripts/g4/r6_scaling.py", "registration": "R6 (post-result), criterion (iii)",
                    "param": a.param, "param_label": f.params[a.param][2], "sign": a.sign, "h": a.h,
                    "npts": npts, "dt": dt, "edge_norm_max": edge, "wall_s_this_process": time.time() - t0},
              ck, times=tt, pops=pops)


if __name__ == "__main__":
    main()
