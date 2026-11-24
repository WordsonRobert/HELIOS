import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helios_ref.provenance import current_env, env_mismatch  # noqa: E402


def pytest_sessionstart(session):
    bad = env_mismatch(current_env())
    if bad:                                    # R3b: every test runs in the helios env
        pytest.exit("R3b: run the suite with the helios env "
                    "(/home/wordson22/miniconda3/envs/helios/bin/python -m pytest). Mismatch: "
                    + "; ".join(bad), returncode=3)
