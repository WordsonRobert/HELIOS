"""Phase 4 driver.  [STUB]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from helios.design import rank_candidates  # noqa: E402

if not (HERE / "REGISTRATION.md").exists():
    sys.exit("Phase 4 is not registered yet.")
rank_candidates("pyrazine_4mode_wmc1996", ["lambda_nu10a"], [])
