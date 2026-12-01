"""Shared G2 definitions (REGISTRATION.md R2). Nothing here depends on a result."""
import os
from pathlib import Path

import numpy as np
import scipy.constants as sc

BENCH = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
DATA = DATA_ROOT / "g2"
ZIP4 = DATA_ROOT / "literature/plasser2019/esi_zip/ResearchData/Fig4"
TEMPLATE = ZIP4 / "Params_MR-CISD/LVC.template"
EH_EV = sc.physical_constants["Hartree energy in eV"][0]     # scipy CODATA, registered in R2

I_1B1, I_1A2 = 1, 2                                           # SHARC order: 1A1, 1B1, 1A2, 1B2, triplets
TRIPLETS = list(range(4, 13))
LADDER = {1: (28, 28, 18), 2: (36, 36, 24), 3: (46, 46, 30), 4: (58, 58, 38)}
BOX = [(-6.0, 12.0), (-12.0, 6.0), (-9.0, 9.0)]          # R2 (failed its edge check)
BOX_R2A = [(-14.0, 14.0), (-12.0, 10.0), (-10.0, 10.0)]  # R2a (user-approved)
T_FINE, T_END, DT_COARSE = 30.0, 700.0, 0.5
TARGET_TINV, TOL_TINV = 11.5, 0.5
TARGET_Y, TOL_Y = 0.31, 0.015


def load_model():
    import sys
    sys.path.insert(0, str(BENCH))
    from helios_ref import sharc_lvc
    return sharc_lvc.read(TEMPLATE).to_model(EH_EV, note="LVC(MR-CISD) SO2, ESI zip Fig4/Params_MR-CISD")


def t_inv(times, pops):
    """First time D = P_1B1 - P_1A2 goes from > 0 to <= 0, linear interpolation."""
    D = pops[:, I_1B1] - pops[:, I_1A2]
    idx = np.where((D[:-1] > 0) & (D[1:] <= 0))[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    return float(times[i] + (times[i + 1] - times[i]) * D[i] / (D[i] - D[i + 1]))


def subsample(times, pops, dt_fine):
    """Keep samples on the dt_fine grid in [0, T_FINE] and the 0.5 fs grid after."""
    keep = []
    for k, t in enumerate(times):
        grid = dt_fine if t <= T_FINE + 1e-9 else DT_COARSE
        if abs(t / grid - round(t / grid)) < 1e-6:
            keep.append(k)
    return times[keep], pops[keep]


def yield_at(times, pops, t):
    k = int(np.argmin(np.abs(times - t)))
    assert abs(times[k] - t) < 1e-9
    return float(pops[k, TRIPLETS].sum())
