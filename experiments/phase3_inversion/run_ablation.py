"""Phase 3 driver.  [STUB]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from helios.inversion import METHODS, invert  # noqa: E402

if not (HERE / "REGISTRATION.md").exists():
    sys.exit("Phase 3 is not registered yet.")
for m in METHODS:
    invert(m, model_key="pyrazine_3mode_sd1988", data=None, prior_box=None, budget={}, seed=0)
