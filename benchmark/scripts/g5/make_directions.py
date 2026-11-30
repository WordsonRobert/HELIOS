"""Write manifest/g5_directions.npz and manifest/g5_setup.json (REGISTRATION.md R5). Run once, before any
G5 run. Refuses to overwrite a directions file whose bytes differ from a fresh regeneration."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.provenance import record, require_helios  # noqa: E402


def main():
    require_helios()
    D = g.directions()
    tmp = g.DIR_FILE.with_suffix(".regen.npz")
    sha = g.write_npz_deterministic(tmp, D)
    if g.DIR_FILE.exists() and g.sha256_file(g.DIR_FILE) != sha:
        tmp.unlink()
        sys.exit("existing g5_directions.npz differs from a regeneration; refusing to overwrite")
    tmp.replace(g.DIR_FILE)
    I = g.I_star()
    y0 = g.G4DATA / f"{g.G4_Y0_TAG}.npz"
    setup = {"script": "scripts/g5/make_directions.py", "registration": "R5",
             "directions_file": "manifest/g5_directions.npz", "directions_sha256": sha,
             "direction_arrays": {k: list(np.shape(v)) for k, v in D.items()},
             "scales": g.SCALES, "seeds": [g.SEED0 + k for k in range(len(g.SCALES))], "n_dir": g.N_DIR,
             "s": D["s"].tolist(), "theta_star": D["theta_star"].tolist(), "params": D["params"].tolist(),
             "I_source": "manifest/g4.json G4P.I_s_ref (tangent-linear, L3)",
             "I_sha256_float64": hashlib.sha256(I.tobytes()).hexdigest(),
             "g4_json_sha256": g.sha256_file(g.MAN / "g4.json"),
             "y_star_expm": {"tag": g.G4_Y0_TAG, "npz": str(y0), "npz_sha256": g.sha256_file(y0)},
             "n_boot": g.N_BOOT, "boot_seed": g.BOOT_SEED, "stage_A": g.STAGE_A, "stage_B": g.STAGE_B,
             "cheb_spot_dirs": g.CHEB_SPOT, "jax_val_dirs": g.JAX_VAL_DIRS, "jax_val_fd": g.JAX_VAL_FD}
    setup.update(record())
    g.SETUP_FILE.write_text(json.dumps(setup, indent=1))
    print(json.dumps({k: setup[k] for k in ("directions_sha256", "I_sha256_float64", "g4_json_sha256")}, indent=1))


if __name__ == "__main__":
    main()
