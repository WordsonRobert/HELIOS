"""R6 criterion (i): the G4S model is block-diagonal, {1A1, 1B2} (+) {1B1, 1A2}, the start lies in the
{1B1, 1A2} block, and the 7 near-null parameters act only inside {1A1, 1B2} (theorem C6 applies)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("g4_common", BENCH / "scripts" / "g4" / "common.py")
g4 = sys.modules.setdefault("g4_common", importlib.util.module_from_spec(_spec))
if not hasattr(g4, "g4s"):
    _spec.loader.exec_module(g4)

NULL_COLUMNS = ["eps_1A1", "eps_1B2", "kappa_1A1_mode7", "kappa_1B2_mode7", "kappa_1A1_mode8",
                "kappa_1B2_mode8", "lambda_1A1_1B2_mode9"]


def blocks(f):
    lab = f.base.state_labels
    return [lab.index("1A1"), lab.index("1B2")], [lab.index("1B1"), lab.index("1A2")]


def test_g4s_no_coupling_between_blocks():
    f = g4.g4s()
    AB, BA = blocks(f)
    for th in (f.theta_star, f.theta_star + 0.01):        # also away from theta*: structural, not accidental
        m = f.model(th)
        assert np.all(m.W0[np.ix_(AB, BA)] == 0) and np.all(m.W0[np.ix_(BA, AB)] == 0)
        assert np.all(m.W1[:, AB][:, :, BA] == 0) and np.all(m.W1[:, BA][:, :, AB] == 0)
        assert np.all(m.W2 == 0)


def test_g4s_start_in_other_block():
    f = g4.g4s()
    AB, BA = blocks(f)
    assert f.init_state in BA


def test_g4s_null_columns_act_inside_A1_B2_block():
    f = g4.g4s()
    AB, BA = blocks(f)
    labels = [p[2] for p in f.params]
    inside = []
    for i, lab in enumerate(labels):
        _, _, E = f.dH_elec(i)
        nz = {int(x) for x in np.argwhere(E != 0).ravel()}
        if nz <= set(AB):
            inside.append(lab)
        else:
            assert nz <= set(BA), lab                       # every generator lies in one block or the other
    assert inside == NULL_COLUMNS
