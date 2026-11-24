"""Method 2 of G4 (REGISTRATION.md R4): exact tangent-linear (forward-sensitivity) Jacobian of the
diabatic populations, in the matrix-free Fock basis of cheb.py.

The augmented generator acting on the block X = (psi, phi_1, ..., phi_P)
    A X = (H psi,  H phi_i + V_i psi),   V_i = dH/dtheta_i,
gives exp(-i A t / hbar) (psi0, 0, ..., 0) = (psi(t), d psi(t)/d theta_1, ...), since A is block
lower-triangular with H on the diagonal. The spectrum of A is that of H, so the Chebyshev step of
cheb.py is applied to A with the bounds of H. The phi blocks carry derivatives of the Chebyshev
polynomial (terms grow like k^2 T_k), so the series is cut only once k^2 |J_k(R)| < cutoff for k > R.

    P_n(t)              = sum_v |psi_{n,v}(t)|^2
    dP_n/dtheta_i (t)   = 2 Re sum_v conj(psi_{n,v}(t)) phi_{i,n,v}(t)

V_i is E_i (x) 1 (a W0 parameter) or E_i (x) Q_j (a W1 parameter), with E_i the N x N electronic
matrix (1 at (a,b) and (b,a)).
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv

from .cheb import FockMF
from .units import HBAR_EV_FS


class TangentFock:
    def __init__(self, fmf: FockMF, dH: list):
        """dH: list of (kind, j, E) per parameter: kind 'W0' (j None) or 'W1' (mode j)."""
        self.fmf = fmf
        self.dH = [(k, j, np.asarray(E, float)) for k, j, E in dH]
        self.P = len(self.dH)
        self.block_shape = (self.P + 1,) + fmf.shape

    def V(self, i, psi, qcache=None):
        kind, j, E = self.dH[i]
        if kind == "W1":
            if qcache is not None and j in qcache:
                q = qcache[j]
            else:
                q = np.empty_like(psi)
                self.fmf._Q(psi, j, q)
                if qcache is not None:
                    qcache[j] = q
            src = q
        else:
            src = psi
        return np.tensordot(E, src, axes=(1, 0))

    def A(self, X):
        out = np.empty_like(X)
        psi = X[0]
        out[0] = self.fmf.H(psi)
        qc = {}
        for i in range(self.P):
            out[i + 1] = self.fmf.H(X[i + 1])
            out[i + 1] += self.V(i, psi, qc)
        return out

    def initial_block(self, el_index):
        X = np.zeros(self.block_shape, complex)
        X[(0, el_index) + (0,) * self.fmf.M] = 1.0
        return X

    def populations_and_J(self, X):
        N = self.fmf.N
        psi = X[0].reshape(N, -1)
        pops = np.sum(np.abs(psi) ** 2, axis=1)
        J = np.empty((N, self.P))
        for i in range(self.P):
            J[:, i] = 2.0 * np.real(np.sum(np.conj(psi) * X[i + 1].reshape(N, -1), axis=1))
        return pops, J


class ChebyshevTL:
    """Chebyshev step for the augmented generator, k^2-weighted series cut."""

    def __init__(self, Aop, Emin, Emax, dt, cutoff=1e-15):
        self.Aop = Aop
        self.Ebar = 0.5 * (Emax + Emin)
        self.dE = 0.5 * (Emax - Emin)
        self.dt = float(dt)
        R = self.dE * self.dt / HBAR_EV_FS
        kmax = int(R + 40)
        while True:
            k = np.arange(kmax + 1)
            J = jv(k, R)
            tail = np.where((k > R) & (k.astype(float) ** 2 * np.abs(J) < cutoff))[0]
            if tail.size:
                K = int(tail[0])
                break
            kmax *= 2
        k = np.arange(K + 1)
        c = np.where(k == 0, 1.0, 2.0) * (-1j) ** k * J[:K + 1]
        self.coef = c * np.exp(-1j * self.Ebar * self.dt / HBAR_EV_FS)
        self.R, self.K = R, K

    def step(self, X):
        An = lambda v: (self.Aop(v) - self.Ebar * v) / self.dE
        p0 = X
        p1 = An(p0)
        out = self.coef[0] * p0 + self.coef[1] * p1
        for k in range(2, self.K + 1):
            p2 = An(p1)
            p2 *= 2.0
            p2 -= p0
            out += self.coef[k] * p2
            p0, p1 = p1, p2
        return out


def propagate_tl(tf: TangentFock, el_index, t_end, dt_step, dt_out, bounds, cutoff=1e-15, monitor=None, ckpt=None):
    """Returns times (K+1,), pops (K+1, N), J (K+1, N, P) at multiples of dt_out (t = 0 included).
    ckpt: optional helios_ref.checkpoint.Checkpoint; state saved after output step k (complete block X)."""
    n_sub = int(round(dt_out / dt_step))
    if abs(n_sub * dt_step - dt_out) > 1e-12:
        raise ValueError("dt_out must be a multiple of dt_step")
    K = int(round(t_end / dt_out))
    stepper = ChebyshevTL(tf.A, bounds[0], bounds[1], dt_step, cutoff)
    st = ckpt.load() if ckpt is not None else None
    if st is None:
        X = tf.initial_block(el_index)
        p, Jm = tf.populations_and_J(X)
        times, pops, J = [0.0], [p], [Jm]
        k0 = 0
    else:
        X, k0 = st["X"], st["step"]
        times, pops, J = list(st["times"]), list(st["pops"]), list(st["J"])
    for k in range(k0, K):
        for _ in range(n_sub):
            X = stepper.step(X)
        t = round((k + 1) * dt_out, 12)
        p, Jm = tf.populations_and_J(X)
        times.append(t)
        pops.append(p)
        J.append(Jm)
        if monitor is not None:
            monitor(t, p)
        if ckpt is not None and k + 1 < K:
            ckpt.maybe_save(k + 1, {"X": X, "times": np.array(times), "pops": np.array(pops), "J": np.array(J)})
    info = {"cheb_terms_tl": stepper.K, "R": stepper.R, "Emin": bounds[0], "Emax": bounds[1],
            "max_norm_dev": float(np.max(np.abs(np.array(pops).sum(1) - 1.0)))}
    return np.array(times), np.array(pops), np.array(J), info
