"""Vibronic-coupling model in the single convention used by the reference code.

    H = sum_j omega_j (a_j^dag a_j + 1/2) (x) 1_el + W(Q)
    W(Q) = W0 + sum_j W1[j] Q_j + sum_{j,k} W2[j,k] Q_j Q_k     (all ordered pairs j,k)

Q_j = (a_j + a_j^dag)/sqrt(2) are dimensionless normal coordinates; every
energy is in eV. W0, W1[j] and W2[j,k] = W2[k,j] are Hermitian N x N
matrices. A literature convention (e.g. a 1/2 in front of quadratic terms) is
converted into this form where the model is defined, never here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VibronicModel:
    omega: np.ndarray                 # (M,) eV
    W0: np.ndarray                    # (N, N) eV
    W1: np.ndarray                    # (M, N, N) eV
    W2: np.ndarray | None = None      # (M, M, N, N) eV, symmetric in (j, k)
    state_labels: list[str] = field(default_factory=list)
    mode_labels: list[str] = field(default_factory=list)
    note: str = ""

    def __post_init__(self):
        self.omega = np.asarray(self.omega, dtype=float)
        self.W0 = np.asarray(self.W0, dtype=complex)
        self.W1 = np.asarray(self.W1, dtype=complex)
        M, N = self.n_modes, self.n_states
        if self.W0.shape != (N, N):
            raise ValueError(f"W0 shape {self.W0.shape} != {(N, N)}")
        if self.W1.shape != (M, N, N):
            raise ValueError(f"W1 shape {self.W1.shape} != {(M, N, N)}")
        if self.W2 is None:
            self.W2 = np.zeros((M, M, N, N), dtype=complex)
        self.W2 = np.asarray(self.W2, dtype=complex)
        if self.W2.shape != (M, M, N, N):
            raise ValueError(f"W2 shape {self.W2.shape} != {(M, M, N, N)}")
        herm = lambda A: np.max(np.abs(A - np.conj(np.swapaxes(A, -1, -2)))) if A.size else 0.0
        if max(herm(self.W0), herm(self.W1), herm(self.W2)) > 0:
            raise ValueError("electronic coupling matrices must be exactly Hermitian")
        if np.max(np.abs(self.W2 - np.swapaxes(self.W2, 0, 1)), initial=0.0) > 0:
            raise ValueError("W2[j,k] must equal W2[k,j]")

    @property
    def n_states(self) -> int:
        return self.W0.shape[0]

    @property
    def n_modes(self) -> int:
        return self.omega.shape[0]

    @property
    def is_real(self) -> bool:
        return all(np.max(np.abs(A.imag), initial=0.0) == 0 for A in (self.W0, self.W1, self.W2))

    def W_at(self, Q: np.ndarray) -> np.ndarray:
        """W evaluated at geometries Q of shape (..., M). Returns shape (..., N, N)."""
        Q = np.asarray(Q, dtype=float)
        out = np.broadcast_to(self.W0, Q.shape[:-1] + self.W0.shape).astype(complex)
        out = out + np.einsum("...j,jab->...ab", Q, self.W1)
        out = out + np.einsum("...j,...k,jkab->...ab", Q, Q, self.W2)
        return out


def lvc_two_state(omega, E, kappa1, kappa2, lam, W0_offdiag=0.0, note=""):
    """Two-state LVC: W0 = diag(E) (+ a constant coupling), W1[j] = [[k1_j, l_j], [l_j, k2_j]]."""
    omega = np.atleast_1d(np.asarray(omega, float))
    M = omega.size
    k1, k2, l = (np.broadcast_to(np.asarray(x, float), (M,)) for x in (kappa1, kappa2, lam))
    W0 = np.array([[E[0], W0_offdiag], [W0_offdiag, E[1]]], dtype=complex)
    W1 = np.zeros((M, 2, 2), dtype=complex)
    W1[:, 0, 0], W1[:, 1, 1] = k1, k2
    W1[:, 0, 1] = W1[:, 1, 0] = l
    return VibronicModel(omega=omega, W0=W0, W1=W1, state_labels=["S1", "S2"], note=note)
