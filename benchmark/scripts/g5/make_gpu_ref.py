"""Write manifest/g5_gpu_ref.npz (REGISTRATION.md R5): the reference populations for the GPU-path validation
V1-V3, so the Colab run can check itself without the local data disk. Populations only, from
  cheb0            G5_cheb0 (helios_ref Chebyshev at theta*, L3)                          V1
  fd_<tag>         the 3 G4 FD runs (G4P_fd_L3_r0_p0_p, _r4_p4_m, _r8_p8_p)              V2
  expm_ystar       G4's G4P_expm_L3 (expm y(theta*), the Stage A y(theta*))               V3
  expm_dir_<d>     G5_expm_s0_d<d> for d = 0, 40, 80, 120, 160                            V3
Every source is loaded through provenance.load_manifest; the sha256 of every source npz goes in
manifest/g5_gpu_ref.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.provenance import load_manifest, record, require_helios  # noqa: E402


def main():
    require_helios()
    src = {"cheb0": f"g5_{g.TAG_CHEB0}", "expm_ystar": f"g4_{g.G4_Y0_TAG}"}
    src.update({f"fd_{t}": f"g4_{t}" for t in g.JAX_VAL_FD})
    src.update({f"expm_dir_{d}": f"g5_{g.tag_expm(0, d)}" for d in g.JAX_VAL_DIRS})
    arrays, shas = {}, {}
    for key, name in src.items():
        m, label = load_manifest(g.MAN / f"{name}.json")
        arrays[key] = np.load(m["data"])["pops"]
        shas[key] = {"manifest": f"manifest/{name}.json", "npz": m["data"], "npz_sha256": g.sha256_file(m["data"]),
                     "provenance": label}
    sha = g.write_npz_deterministic(g.MAN / "g5_gpu_ref.npz", arrays)
    out = {"script": "scripts/g5/make_gpu_ref.py", "registration": "R5", "file": "manifest/g5_gpu_ref.npz",
           "sha256": sha, "sources": shas}
    out.update(record())
    (g.MAN / "g5_gpu_ref.json").write_text(json.dumps(out, indent=1))
    print("wrote manifest/g5_gpu_ref.npz", sha)


if __name__ == "__main__":
    main()
