"""Bridge to the Phase-1 reference code without copying it.

benchmark/helios_ref is the code every gate verdict was produced with. We import it
from its original location so there is exactly one copy of the validated propagator.
"""
import sys
from pathlib import Path

_BENCH = Path(__file__).resolve().parent.parent / "benchmark"
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

import helios_ref  # noqa: E402,F401
