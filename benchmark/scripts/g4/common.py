"""Shared G4 definitions (REGISTRATION.md R4). Nothing here depends on a G4 result.

Two models, each a family H(theta) = H(theta*) + sum_i (theta_i - theta*_i) dH/dtheta_i (LVC is linear
in every parameter), with theta* the published values:

  G4P  pyrazine, G3a model (Worth, Meyer & Cederbaum 1996, Table I), 4 modes (10a, 6a, 1, 9a),
       initial |S2>|0000>, T_F = 120 fs, dt_F = 1 fs.
       theta (9): E_S1, E_S2, kappa_S1(6a, 1, 9a), kappa_S2(6a, 1, 9a), lambda(10a).
  G4S  SO2 singlet subset of LVC(MR-CISD) (Plasser et al. 2019 ESI), states 1A1, 1B1, 1A2, 1B2
       (SHARC indices 0-3), singlet block of W0 and W1 exactly; triplets and singlet-triplet SOC
       removed (the singlet-singlet SOC block is zero). Initial |1B1>|000>, T_F = 100 fs, dt_F = 1 fs.
       theta (14): eps of the 4 singlets, every nonzero kappa (modes 7, 8; 8 entries), every nonzero
       lambda (mode 9: 1A1-1B2, 1B1-1A2).

A parameter is (kind, idx): kind "W0" idx (a, b); kind "W1" idx (j, a, b). For a != b the
Hermitian partner (b, a) moves with it (one real parameter per symmetric pair).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
DATA = DATA_ROOT / "g4"
sys.path.insert(0, str(BENCH))
from helios_ref.model import VibronicModel  # noqa: E402


def _load(gate):
    """scripts/<gate>/common.py under a unique module name (G4's own module is also 'common')."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"{gate}_common", BENCH / "scripts" / gate / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

SIGMA = 0.01
FD_REL = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7]
FD_ABS_ZERO = 1e-6                     # eV, for parameters whose value is 0 (every sweep point)
BAR = {"G4.0a": 1e-6, "G4.0b": 1e-5, "G4.0b_null_abs": 1e-12, "G4.0b_null_thr": 1e-6,
       "G4.1": 1e-8, "G4.2": 1e-5, "G4.3_sym": 1e-12, "G4.3_psd": 1e-10}


@dataclass
class ParamFamily:
    name: str
    base: VibronicModel
    params: list                        # [(kind, idx, label)]
    init_state: int
    T_F: float
    dt_F: float = 1.0
    source: str = ""
    ladder: dict = field(default_factory=dict)

    @property
    def theta_star(self):
        return np.array([self.get(self.base, k, i) for k, i, _ in self.params])

    @staticmethod
    def get(m, kind, idx):
        A = m.W0 if kind == "W0" else m.W1[idx[0]]
        a, b = idx[-2:]
        return float(A[a, b].real)

    def model(self, theta) -> VibronicModel:
        W0 = self.base.W0.copy()
        W1 = self.base.W1.copy()
        for (kind, idx, _), v in zip(self.params, theta):
            A = W0 if kind == "W0" else W1[idx[0]]
            a, b = idx[-2:]
            A[a, b] = v
            A[b, a] = v
        m = VibronicModel(omega=self.base.omega.copy(), W0=W0, W1=W1,
                          state_labels=list(self.base.state_labels), mode_labels=list(self.base.mode_labels),
                          note=f"{self.name} at theta")
        return m

    def dH_elec(self, i):
        """(kind, j or None, E) with E the N x N electronic matrix of dH/dtheta_i;
        dH = E (x) 1 for W0 parameters and E (x) Q_j for W1 parameters."""
        kind, idx, _ = self.params[i]
        N = self.base.n_states
        a, b = idx[-2:]
        E = np.zeros((N, N))
        E[a, b] = 1.0
        E[b, a] = 1.0
        return kind, (idx[0] if kind == "W1" else None), E

    def fd_steps(self, rel):
        th = self.theta_star
        return np.where(th == 0.0, FD_ABS_ZERO, rel * np.abs(th))

    @property
    def times(self):
        K = int(round(self.T_F / self.dt_F))
        return self.dt_F * np.arange(1, K + 1)


def g4p() -> ParamFamily:
    g3c = _load("g3")
    m = g3c.load_model("G3a")
    params = [("W0", (0, 0), "E_S1"), ("W0", (1, 1), "E_S2")]
    params += [("W1", (j, 0, 0), f"kappa_S1_{m.mode_labels[j]}") for j in (1, 2, 3)]
    params += [("W1", (j, 1, 1), f"kappa_S2_{m.mode_labels[j]}") for j in (1, 2, 3)]
    params += [("W1", (0, 0, 1), f"lambda_{m.mode_labels[0]}")]
    return ParamFamily("G4P", m, params, init_state=g3c.S2, T_F=120.0, source=g3c.MODELS["G3a"]["source"],
                       ladder={2: (26, 36, 26, 18), 3: (33, 45, 33, 23), 4: (42, 57, 42, 29)})


def g4s() -> ParamFamily:
    g2c = _load("g2")
    full = g2c.load_model()
    keep = [0, 1, 2, 3]
    W0 = full.W0[np.ix_(keep, keep)].copy()
    W1 = full.W1[:, keep][:, :, keep].copy()
    assert np.max(np.abs(W0 - np.diag(np.diag(W0)))) == 0.0          # no singlet-singlet SOC
    m = VibronicModel(omega=full.omega.copy(), W0=W0, W1=W1, state_labels=["1A1", "1B1", "1A2", "1B2"],
                      mode_labels=list(full.mode_labels), note="SO2 singlet subset of LVC(MR-CISD)")
    params = [("W0", (a, a), f"eps_{m.state_labels[a]}") for a in range(4)]
    for j in range(m.n_modes):
        for a in range(4):
            if W1[j, a, a].real != 0.0:
                params.append(("W1", (j, a, a), f"kappa_{m.state_labels[a]}_{m.mode_labels[j]}"))
    for j in range(m.n_modes):
        for a in range(4):
            for b in range(a + 1, 4):
                if W1[j, a, b].real != 0.0:
                    params.append(("W1", (j, a, b),
                                   f"lambda_{m.state_labels[a]}_{m.state_labels[b]}_{m.mode_labels[j]}"))
    return ParamFamily("G4S", m, params, init_state=g2c.I_1B1, T_F=100.0,
                       source="Plasser et al., PCCP 21, 57 (2019), doi:10.1039/C8CP05662E, ESI zip "
                              "Fig4/Params_MR-CISD (singlet block)",
                       ladder={1: (28, 28, 18), 2: (36, 36, 24), 3: (46, 46, 30), 4: (58, 58, 38),
                               5: (73, 73, 48)})


FAMILIES = {"G4P": g4p, "G4S": g4s}

# reduced models for method 3 (dense torch matrix_exp), T = 120 fs, dt = 1 fs
REDUCED = {"G4P_red": (6, 6, 4, 4), "M2": (40,)}


def m2() -> ParamFamily:
    from helios_ref.model import lvc_two_state
    m = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1, note="M2 SYNTHETIC")
    m.mode_labels = ["q"]
    params = [("W0", (0, 0), "E_S1"), ("W0", (1, 1), "E_S2"), ("W1", (0, 0, 0), "kappa_S1"),
              ("W1", (0, 1, 1), "kappa_S2"), ("W1", (0, 0, 1), "lambda")]
    return ParamFamily("M2", m, params, init_state=1, T_F=120.0, source="SYNTHETIC (REGISTRATION.md M2)")


def tangent_for(fam: ParamFamily, nbasis, theta=None):
    """(FockMF, TangentFock) for the family at theta (default theta*) on the given Fock basis."""
    from helios_ref.cheb import FockMF
    from helios_ref.tangent import TangentFock
    fmf = FockMF(fam.model(fam.theta_star if theta is None else theta), nbasis)
    return fmf, TangentFock(fmf, [fam.dH_elec(i) for i in range(len(fam.params))])


def dense_family(fam: ParamFamily, nbasis):
    """Dense H(theta*), dense V_i (fock.py sparse assembly) and psi0 for method 3."""
    from helios_ref.fock import FockBasis
    fb = FockBasis(fam.model(fam.theta_star), nbasis)
    H0 = fb.hamiltonian().toarray()
    Vs = [fb.dH(kind, idx).toarray() for kind, idx, _ in fam.params]
    psi0 = fb.initial_state(np.eye(fam.base.n_states)[fam.init_state])
    return H0, Vs, psi0
