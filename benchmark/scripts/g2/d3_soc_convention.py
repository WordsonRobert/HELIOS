"""R2a diagnostic D3 (never scored): is the ESI SOC applied exactly as SHARC defines it?
Compares, element by element, our W0 against an independent raw parse of LVC.template,
SHARC's state order (itnmstates docstring example), Hermiticity and units."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, EH_EV, TEMPLATE, load_model  # noqa

sys.path.insert(0, str(BENCH))
from helios_ref.sharc_lvc import itnmstates  # noqa: E402

lines = TEMPLATE.read_text().splitlines()
k = lines.index("SOC R")
R = np.array([[float(x) for x in lines[k + 1 + i].split()] for i in range(13)])     # raw, Hartree
has_I = any(ln.strip() == "SOC I" for ln in lines)
eps = {}
k = lines.index("epsilon")
for ln in lines[k + 2:k + 2 + int(lines[k + 1])]:
    w = ln.split(); eps[(int(w[0]), int(w[1]))] = float(w[2])
order = itnmstates([4, 0, 3])
m = load_model()
W0 = np.asarray(m.W0)
expect = R.astype(complex) * EH_EV
for g, (mult, st, ms) in enumerate(order):
    expect[g, g] += eps[(mult, st)] * EH_EV
sharc_doc = [(1, 1, 0), (1, 2, 0), (1, 3, 0), (3, 1, -1), (3, 2, -1), (3, 3, -1),
             (3, 1, 0), (3, 2, 0), (3, 3, 0), (3, 1, 1), (3, 2, 1), (3, 3, 1)]   # SHARC_LVC.py itnmstates docstring, [3,0,3]
res = {"script": "scripts/g2/d3_soc_convention.py",
       "sources": ["SHARC manual 6.9.1 (pp. 80-81), 8.16 eqs 8.84-8.90 (p. 159)",
                   "sharc/bin/SHARC_LVC.py read_LVC_mat (R + i*I, mat[i][j] = row i, col j), itnmstates",
                   "sharc/bin/create_LVCparam.py:79,253-283 (SOC I written only if some |Im| > 1e-5 Eh)"],
       "max_abs_W0_minus_SHARC_definition_eV": float(np.max(np.abs(W0 - expect))),
       "orientation_check_row0_col7": [float(W0[0, 7].real), float(R[0, 7] * EH_EV)],
       "SOC_I_block_present": has_I,
       "imag_part_used": float(np.max(np.abs(W0.imag))) if np.iscomplexobj(W0) else 0.0,
       "W0_hermitian_max_dev": float(np.max(np.abs(W0 - W0.conj().T))),
       "state_order_matches_SHARC_docstring": itnmstates([3, 0, 3]) == [(a, b, float(c)) for a, b, c in sharc_doc],
       "omitted_imag_bound_Eh": 1e-5, "omitted_imag_bound_cm": 1e-5 * 219474.6}
res["convention_error_found"] = not (res["max_abs_W0_minus_SHARC_definition_eV"] == 0.0
                                     and res["state_order_matches_SHARC_docstring"]
                                     and res["W0_hermitian_max_dev"] == 0.0)
(BENCH / "manifest/g2_D3.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
