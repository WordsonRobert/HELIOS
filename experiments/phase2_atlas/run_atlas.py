"""Phase 2 driver.  [STUB]  python -u experiments/phase2_atlas/run_atlas.py 2>&1 | tee ...

Refuses to run until REGISTRATION.md for Phase 2 exists and G4-G6 are PASS.
"""
import json
import sys
from itertools import product
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from helios.atlas import AtlasCell, run_cell  # noqa: E402

if not (HERE / "REGISTRATION.md").exists():
    sys.exit("Phase 2 is not registered yet: write experiments/phase2_atlas/REGISTRATION.md first.")
gate = json.loads((HERE.parents[1] / "benchmark/manifest/g4.json").read_text())
cfg = yaml.safe_load((HERE / "config.yaml").read_text())
for mol, obs, init, win, noise in product(cfg["molecules"], cfg["observables"], cfg["initial_states"],
                                          cfg["windows_fs"], cfg["noise"]):
    cell = AtlasCell(mol, obs, init, tuple(win), noise)
    print("cell", cell.key(), flush=True)
    run_cell(cell, basis={}, dt_fs=0.1)     # raises NotImplementedError today
