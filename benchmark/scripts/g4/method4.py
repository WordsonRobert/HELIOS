"""G4 method 4 (REGISTRATION.md R1, R4): the old core/fisher.py, run as it stands, documented and
compared, NOT part of the verdict.

What it computes (read from core/fisher.py and core/hamiltonian.py):
  * a 3-state electronic-only model (states 1B1, 1A2, 1B2) at FROZEN nuclear geometries Q,
    20 Q drawn from N(0, 1/2) per mode (seed 0); H(Q) = diag(E + kappa.Q) + lam.Q, exact
    propagation at fixed Q (2nd-order 'Magnus' = exact for constant H);
  * initial state 1B1; T = 2 T_Rabi with T_Rabi = 2 pi hbar / (E_1A2 - E_1B1); dt = 0.5 fs;
  * J by central FD with a fixed ABSOLUTE step 1e-4 for every parameter;
  * I = (1/n_geom) sum_Q sum_{t,s} J J dt   (no sigma, a dt weight, t = 0 included);
  * 10 parameters: E(3), kappa on the two a1 modes (3 + 3), lambda(b2) between 1B1 and 1A2.
Our G4S object is the full vibronic dynamics (nuclei quantised), 4 singlets, 14 parameters,
T = 100 fs, I = J^T J / sigma^2. The two coincide only in name.

Input here: the G4S singlet values (scripts/g4/common.py) for the three excited singlets, which is
the old code's own state layout. Writes manifest/g4_method4.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

from helios_ref.provenance import record, require_helios  # noqa: E402

HELIOS = c.BENCH.parent


def main():
    require_helios()
    sys.path.insert(0, str(HELIOS))
    import torch
    from core import fisher as F                       # the old code, unmodified
    f = c.g4s()
    m = f.base
    S = [1, 2, 3]                                       # 1B1, 1A2, 1B2 in the G4S order
    E_s = torch.tensor([m.W0[a, a].real for a in S], dtype=torch.float64)
    omega = torch.tensor(m.omega, dtype=torch.float64)
    kappa = torch.tensor([[m.W1[j, a, a].real for a in S] for j in range(3)], dtype=torch.float64)
    lam = torch.zeros(3, 3, 3, dtype=torch.float64)
    lam[2, 0, 1] = lam[2, 1, 0] = m.W1[2, 1, 2].real
    t0 = time.time()
    I, T_rabi, theta = F.compute_fisher(E_s, omega, kappa, lam, psi0_label="S1")
    w = np.linalg.eigvalsh(0.5 * (I + I.T))
    # map old parameter names onto the G4S theta labels
    ours = [p[2] for p in f.params]
    mapping = {"E_1B1": "eps_1B1", "E_1A2": "eps_1A2", "E_1B2": "eps_1B2",
               "kap_1a1_1B1": "kappa_1B1_mode7", "kap_1a1_1A2": "kappa_1A2_mode7", "kap_1a1_1B2": "kappa_1B2_mode7",
               "kap_2a1_1B1": "kappa_1B1_mode8", "kap_2a1_1A2": "kappa_1A2_mode8", "kap_2a1_1B2": "kappa_1B2_mode8",
               "lam_b2_S1S2": "lambda_1B1_1A2_mode9"}
    assert all(v in ours for v in mapping.values())
    assert np.allclose(theta, [f.theta_star[ours.index(mapping[n])] for n in F.PARAM_NAMES])
    out = {"script": "scripts/g4/method4.py", "registration": "R1, R4 (method 4, not in the verdict)",
           "old_code": ["core/fisher.py", "core/hamiltonian.py"], "param_names_old": F.PARAM_NAMES,
           "mapping_to_G4S": mapping, "theta_star": np.asarray(theta).tolist(), "T_rabi_fs": T_rabi,
           "T_fisher_fs": 2 * T_rabi, "dt_fs": 0.5, "n_geom": 20, "eps_abs": 1e-4,
           "I_old": I.tolist(), "eig_old": w.tolist(), "wall_s": time.time() - t0,
           "object": ("frozen-nuclei electronic dynamics averaged over 20 Wigner geometries, 3 states, "
                      "I = mean_Q sum_t J^T J dt (no sigma); differs from the G4 vibronic FIM")}
    out.update(record())
    (c.BENCH / "manifest/g4_method4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("T_rabi_fs", "eig_old", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
