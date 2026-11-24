"""Linear parameterisation theta <-> vibronic Hamiltonian.  [PROTOTYPE]

Every LVC/QVC/KDC parameter (E_s, kappa, lambda, gamma, mu) enters the Hamiltonian
*linearly*:

    H(theta) = H_harm + sum_i theta_i G_i

where G_i = dH/dtheta_i is a fixed sparse matrix (benchmark/helios_ref/fock.py
FockBasis.dH). That makes Jacobians exact and cheap to assemble, and it is what the
JAX propagator in helios/jaxprop.py differentiates through.

Frequencies omega_j are NOT parameters here (they enter H_harm). That matches the
gate's convention: omega is fixed from the source model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ._ref import helios_ref  # noqa: F401
from helios_ref.fock import FockBasis
from helios_ref.model import VibronicModel


@dataclass(frozen=True)
class Param:
    """One real parameter: which electronic block ('W0','W1','W2') and index tuple."""
    which: str
    idx: tuple
    name: str = ""

    def label(self) -> str:
        return self.name or f"{self.which}{self.idx}"


@dataclass
class LinearModel:
    basis: FockBasis
    params: list[Param]
    H_harm: sp.csr_matrix = field(init=False)
    G: list[sp.csr_matrix] = field(init=False)

    def __post_init__(self):
        fb = self.basis
        I_el = sp.identity(fb.model.n_states, format="csr")
        self.H_harm = sp.kron(I_el, fb.H_harmonic_vib(), format="csr")
        self.G = [fb.dH(p.which, p.idx) for p in self.params]

    def theta_of(self, model: VibronicModel) -> np.ndarray:
        """Read theta from a model (real parts). dH sets E[a,b] = E[b,a] = 1, which is a
        single entry when a == b, so theta_i is exactly the matrix element in every case
        (W2 off-diagonal-mode pairs are handled by the factor 2 inside FockBasis.dH)."""
        return np.asarray([getattr(model, p.which)[p.idx].real for p in self.params], float)

    def H(self, theta: np.ndarray) -> sp.csr_matrix:
        H = self.H_harm.copy()
        for t, g in zip(theta, self.G):
            H = H + t * g
        return H.tocsr()


def all_nonzero_params(model: VibronicModel) -> list[Param]:
    """Every symmetry-allowed (nonzero) element of W0, W1, W2, one per Hermitian pair."""
    ps: list[Param] = []
    N, M = model.n_states, model.n_modes
    for a in range(N):
        for b in range(a, N):
            if model.W0[a, b] != 0:
                ps.append(Param("W0", (a, b)))
    for j in range(M):
        for a in range(N):
            for b in range(a, N):
                if model.W1[j, a, b] != 0:
                    ps.append(Param("W1", (j, a, b)))
    for j in range(M):
        for k in range(j, M):
            for a in range(N):
                for b in range(a, N):
                    if model.W2[j, k, a, b] != 0:
                        ps.append(Param("W2", (j, k, a, b)))
    return ps
