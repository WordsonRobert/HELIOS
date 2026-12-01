"""R5a parity check (STOP rule), run on the laptop after scripts/g5/param/fetch.sh.

PARAM Rudra recomputations against their laptop values, max abs over all 121 x 2 populations <= 1e-12:
  G5_cheb0 (cluster, manifest/g5_param/)   vs laptop G5_cheb0 (manifest/g5_G5_cheb0.json, R5 run)
  G4P_fd_L3_r0_p0_p, G4P_fd_L3_r4_p4_m     vs the G4 laptop npz (manifest/g4_<tag>.json)
Also records, descriptively, G5_cheb0_rep vs G5_cheb0 on the cluster (noise floor (a)).
Writes manifest/g5_param_parity.json. Exit 1 if any comparison fails: the hardware changed the numbers.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402


def npz_pops(path):
    with np.load(path) as z:
        return z["pops"]


def cluster(tag, prefix):
    m, label = load_manifest(g.PARAM_MAN / f"{prefix}{tag}.json")
    p = g.PARAM_DATA / Path(m["data"]).name
    h = g.sha256_file(p)
    if "data_sha256" in m and h != m["data_sha256"]:
        raise RuntimeError(f"{p}: sha256 differs from its manifest")
    return m, npz_pops(p), h, label


def laptop(manifest_name):
    m, label = load_manifest(g.MAN / manifest_name)
    p = Path(m["data"])
    h = g.sha256_file(p)
    if "data_sha256" in m and h != m["data_sha256"]:
        raise RuntimeError(f"{p}: sha256 differs from its manifest")
    return m, npz_pops(p), h, label


def row(name, cm, cy, ch, lm, ly, lh):
    if cy.shape != ly.shape:
        raise RuntimeError(f"{name}: shape {cy.shape} != {ly.shape}")
    th_c, th_l = np.array(cm.get("theta", [])), np.array(lm.get("theta", []))
    d = float(np.max(np.abs(cy - ly)))
    return {"run": name, "max_abs": d, "two_norm_t1_120": float(np.linalg.norm(cy[1:] - ly[1:])),
            "bit_identical": bool(np.array_equal(cy, ly)), "pass": d <= g.PARITY_BAR,
            "theta_identical": bool(th_c.size == 0 or np.array_equal(th_c, th_l)),
            "cluster": {"host": cm.get("host"), "slurm": cm.get("slurm"), "git_commit": cm.get("git_commit"),
                        "env_prefix": cm["env"]["prefix"], "npz_sha256": ch, "wall_s": cm.get("wall_s_this_process")},
            "laptop": {"git_commit": lm.get("git_commit"), "npz": lm["data"], "npz_sha256": lh}}


def main():
    require_helios()
    rows = []
    cm, y0, ch, _ = cluster(g.TAG_CHEB0, "g5_")
    lm, ly, lh, _ = laptop(f"g5_{g.TAG_CHEB0}.json")
    rows.append(row("G5_cheb0 (y(theta*), Chebyshev L3)", cm, y0, ch, lm, ly, lh))
    for t in g.PARITY_FD:
        cm, cy, ch, _ = cluster(t, "g4_")
        lm, ly, lh, _ = laptop(f"g4_{t}.json")
        rows.append(row(t, cm, cy, ch, lm, ly, lh))
    out = {"script": "scripts/g5/param_parity.py", "registration": "R5a", "bar_max_abs": g.PARITY_BAR, "rows": rows}
    rp = g.PARAM_MAN / f"g5_{g.TAG_CHEB0_REP}.json"
    if rp.exists():
        rm, ry, rh, _ = cluster(g.TAG_CHEB0_REP, "g5_")
        out["cluster_repeat"] = {"max_abs": float(np.max(np.abs(ry - y0))),
                                 "two_norm_t1_120": float(np.linalg.norm(ry[1:] - y0[1:])),
                                 "bit_identical": bool(np.array_equal(ry, y0)), "npz_sha256": rh}
    out["pass"] = all(r["pass"] and r["theta_identical"] for r in rows)
    out.update(record())
    (g.MAN / "g5_param_parity.json").write_text(json.dumps(out, indent=1, default=str))
    for r in rows:
        print(f"{r['run']:40s} max abs {r['max_abs']:.3e}  bit-identical {r['bit_identical']}  "
              f"theta identical {r['theta_identical']}  {'ok' if r['pass'] else 'FAIL'}")
    if "cluster_repeat" in out:
        print(f"{'cluster repeat of y(theta*)':40s} max abs {out['cluster_repeat']['max_abs']:.3e}")
    print("PARITY", "PASS" if out["pass"] else "FAIL: the hardware changed the numbers")
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
