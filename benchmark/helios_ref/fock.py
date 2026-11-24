"""Reference propagator: truncated harmonic-oscillator (Fock) product basis.

Basis ordering: global index = n_el * D_vib + v, where v is the row-major
multi-index over modes (mode 0 slowest), i.e. kron(electronic, mode0, mode1, ...).

Single-mode operators use *exact* matrix elements in the truncated basis:
    <m|Q|n>   = (sqrt(n) d_{m,n-1} + sqrt(n+1) d_{m,n+1}) / sqrt(2)
    <m|Q^2|n> = (n + 1/2) d_mn + (sqrt(n(n-1)) d_{m,n-2} + sqrt((n+1)(n+2)) d_{m,n+2}) / 2
(so Q^2 here is not the square of the truncated Q, which differs in the last diagonal element).

Time evolution is exact: either a dense eigendecomposition
    psi(t) = V exp(-i E t / hbar) V^dag psi0,
or scipy's expm_multiply (Al-Mohy & Higham), which is exact to double precision.
"""
from __future__ import annotations

from functools import reduce
from math import factorial

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .model import VibronicModel
from .units import HBAR_EV_FS


def q_op(n: int) -> sp.csr_matrix:
    k = np.arange(1, n)
    off = np.sqrt(k / 2.0)
    return sp.diags([off, off], [-1, 1], shape=(n, n), format="csr")


def q2_op(n: int) -> sp.csr_matrix:
    d = np.arange(n) + 0.5
    k = np.arange(n - 2)
    off = np.sqrt((k + 1) * (k + 2)) / 2.0
    return sp.diags([off, d, off], [-2, 0, 2], shape=(n, n), format="csr")


def number_op(n: int) -> sp.csr_matrix:
    return sp.diags(np.arange(n, dtype=float), 0, shape=(n, n), format="csr")


def _embed(ops_by_mode: dict[int, sp.spmatrix], nbasis: list[int]) -> sp.csr_matrix:
    mats = [ops_by_mode.get(j, sp.identity(n, format="csr")) for j, n in enumerate(nbasis)]
    return reduce(lambda a, b: sp.kron(a, b, format="csr"), mats)


class FockBasis:
    def __init__(self, model: VibronicModel, nbasis):
        nbasis = [int(nbasis)] * model.n_modes if np.isscalar(nbasis) else [int(n) for n in nbasis]
        if len(nbasis) != model.n_modes:
            raise ValueError("one basis size per mode required")
        self.model = model
        self.nbasis = nbasis
        self.D_vib = int(np.prod(nbasis))
        self.dim = model.n_states * self.D_vib

    # ---- vibrational operators on the full product space ----
    def Q(self, j):
        return _embed({j: q_op(self.nbasis[j])}, self.nbasis)

    def QQ(self, j, k):
        if j == k:
            return _embed({j: q2_op(self.nbasis[j])}, self.nbasis)
        return _embed({j: q_op(self.nbasis[j]), k: q_op(self.nbasis[k])}, self.nbasis)

    def H_harmonic_vib(self):
        out = sp.csr_matrix((self.D_vib, self.D_vib))
        for j, w in enumerate(self.model.omega):
            nj = self.nbasis[j]
            out = out + w * _embed({j: number_op(nj) + 0.5 * sp.identity(nj)}, self.nbasis)
        return out

    def hamiltonian(self) -> sp.csr_matrix:
        m = self.model
        N = m.n_states
        I_el = sp.identity(N, format="csr")
        I_vib = sp.identity(self.D_vib, format="csr")
        H = sp.kron(I_el, self.H_harmonic_vib(), format="csr")
        H = H + sp.kron(sp.csr_matrix(m.W0), I_vib, format="csr")
        for j in range(m.n_modes):
            if np.any(m.W1[j]):
                H = H + sp.kron(sp.csr_matrix(m.W1[j]), self.Q(j), format="csr")
        for j in range(m.n_modes):
            for k in range(m.n_modes):
                if np.any(m.W2[j, k]):
                    H = H + sp.kron(sp.csr_matrix(m.W2[j, k]), self.QQ(j, k), format="csr")
        if m.is_real:
            H = H.real.astype(float)
        return H.tocsr()

    def dH(self, which: str, idx) -> sp.csr_matrix:
        """Derivative of H with respect to one electronic matrix element (a, b):
        which='W0': idx=(a,b); 'W1': (j,a,b); 'W2': (j,k,a,b). The Hermitian
        partner (b,a), and for W2 the (k,j) partner, are included, matching how
        the models are parameterised (one real parameter per symmetric pair)."""
        N = self.model.n_states
        if which == "W0":
            a, b = idx
            E = np.zeros((N, N)); E[a, b] = 1; E[b, a] = 1
            return sp.kron(sp.csr_matrix(E), sp.identity(self.D_vib), format="csr")
        if which == "W1":
            j, a, b = idx
            E = np.zeros((N, N)); E[a, b] = 1; E[b, a] = 1
            return sp.kron(sp.csr_matrix(E), self.Q(j), format="csr")
        if which == "W2":
            j, k, a, b = idx
            E = np.zeros((N, N)); E[a, b] = 1; E[b, a] = 1
            op = self.QQ(j, k) if j == k else 2.0 * self.QQ(j, k)
            return sp.kron(sp.csr_matrix(E), op, format="csr")
        raise ValueError(which)

    # ---- states ----
    def vib_state(self, spec) -> np.ndarray:
        """spec: list per mode of either an int (Fock state) or ('coherent', d) with <Q> = d."""
        vecs = []
        for j, s in enumerate(spec):
            n = self.nbasis[j]
            v = np.zeros(n, dtype=complex)
            if isinstance(s, (int, np.integer)):
                v[int(s)] = 1.0
            elif s[0] == "coherent":
                alpha = s[1] / np.sqrt(2.0)          # <Q> = sqrt(2) Re(alpha)
                k = np.arange(n)
                v[:] = np.exp(-abs(alpha) ** 2 / 2) * np.array(
                    [alpha ** kk / np.sqrt(float(factorial(kk))) for kk in k], dtype=complex)
                v /= np.linalg.norm(v)               # truncation renormalisation
            else:
                raise ValueError(s)
            vecs.append(v)
        return reduce(np.kron, vecs)

    def initial_state(self, el_coeffs, vib_spec=None) -> np.ndarray:
        el = np.asarray(el_coeffs, dtype=complex)
        el = el / np.linalg.norm(el)
        vib = self.vib_state(vib_spec if vib_spec is not None else [0] * self.model.n_modes)
        return np.kron(el, vib)

    # ---- observables ----
    def populations(self, psi_t: np.ndarray) -> np.ndarray:
        """psi_t: (T, dim) -> diabatic populations (T, N)."""
        p = np.abs(psi_t.reshape(psi_t.shape[0], self.model.n_states, self.D_vib)) ** 2
        return p.sum(-1)

    def coherence(self, psi_t: np.ndarray, a=0, b=1) -> np.ndarray:
        """Reduced electronic density-matrix element rho_ab(t) = sum_v c_a,v c_b,v^*."""
        c = psi_t.reshape(psi_t.shape[0], self.model.n_states, self.D_vib)
        return np.einsum("tv,tv->t", c[:, a], np.conj(c[:, b]))


def propagate_eig(H, psi0: np.ndarray, times: np.ndarray, return_eig=False):
    Hd = H.toarray() if sp.issparse(H) else np.asarray(H)
    E, V = np.linalg.eigh(Hd)
    c0 = V.conj().T @ psi0
    phases = np.exp(-1j * np.outer(times, E) / HBAR_EV_FS)
    psi_t = (phases * c0[None, :]) @ V.T
    return (psi_t, (E, V)) if return_eig else psi_t


def propagate_expm(H, psi0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """times must be uniformly spaced and start at times[0]."""
    times = np.asarray(times, float)
    dt = np.diff(times)
    if times.size > 1 and np.max(np.abs(dt - dt[0])) > 1e-12 * max(1.0, abs(dt[0])):
        raise ValueError("propagate_expm needs a uniform time grid")
    A = (-1j / HBAR_EV_FS) * H.astype(complex)
    psi_start = expm_multiply(A * times[0], psi0) if times[0] != 0 else psi0.astype(complex)
    if times.size == 1:
        return psi_start[None, :]
    return expm_multiply(A, psi_start, start=0.0, stop=times[-1] - times[0],
                         num=times.size, endpoint=True)


def propagate(H, psi0, times, method="auto", dense_limit=4000):
    if method == "auto":
        method = "eig" if H.shape[0] <= dense_limit else "expm"
    return propagate_eig(H, psi0, times) if method == "eig" else propagate_expm(H, psi0, times)
