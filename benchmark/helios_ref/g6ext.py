"""G6 (REGISTRATION.md R7): the G4P family plus an off-diagonal quadratic coupling gamma * Q_c^2 (x) sigma_x on the
coupling mode Q_c = nu10a, matrix-free on the Fock basis of cheb.py, with its tangent-linear derivative and the
G6 observables.

    H(theta, gamma) psi = FockMF(model(theta)).H(psi) + gamma * sigma_x (Q_c^2 psi)

Q_c^2 is the exact single-mode matrix of fock.q2_op (<m|Q^2|m> = m + 1/2, <m|Q^2|m+2> = sqrt((m+1)(m+2))/2), not
the square of the truncated Q. At gamma = 0 nothing is added: the arithmetic is FockMF's own.
dH/dgamma = sigma_x (x) Q_c^2 for every gamma (gamma enters linearly).

Observables at each t_k (rho_ab = sum_v c_{a,v} conj(c_{b,v}), fock.py's convention; a = S1, b = S2):
    P_n(t)                    populations
    Re rho_12(t)              electronic coherence
    A(t) = |<psi0|psi(t)>|^2  autocorrelation
and their derivatives from the tangent block phi_i = d psi / d theta_i:
    dP_n      = 2 Re sum_v conj(psi_n,v) phi_n,v
    d Re rho  = Re sum_v (phi_1,v conj(psi_2,v) + psi_1,v conj(phi_2,v))
    dA        = 2 Re( conj(a) <psi0|phi> ),  a = <psi0|psi>
"""
from __future__ import annotations

import numpy as np

from .cheb import Chebyshev, FockMF
from .fock import FockBasis
from .tangent import ChebyshevTL, TangentFock

SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]])


class FockMFG(FockMF):
    def __init__(self, model, nbasis, gamma=0.0, cmode=0):
        super().__init__(model, nbasis)
        if self.N != 2:
            raise ValueError("G6 extension is for two electronic states")
        self.gamma = float(gamma)
        self.cmode = int(cmode)
        n = self.nbasis[self.cmode]
        self.q2d = np.arange(n) + 0.5
        self.q2o = np.sqrt((np.arange(n - 2) + 1.0) * (np.arange(n - 2) + 2.0)) / 2.0

    def _Q2(self, psi, j, out):
        """out = Q_j^2 psi (exact matrix elements) along vibrational axis j; only j = cmode is set up."""
        if j != self.cmode:
            raise ValueError("Q^2 is set up for the coupling mode only")
        ax = j + 1
        n = self.nbasis[j]
        sh = [1] * (self.M + 1); sh[ax] = n
        out[...] = self.q2d.reshape(sh) * psi
        sh2 = [1] * (self.M + 1); sh2[ax] = n - 2
        c = self.q2o.reshape(sh2)
        sl = lambda a, b: tuple(slice(a, b) if k == ax else slice(None) for k in range(self.M + 1))
        out[sl(0, n - 2)] += c * psi[sl(2, n)]      # <m|Q^2|m+2> psi[m+2]
        out[sl(2, n)] += c * psi[sl(0, n - 2)]      # <m|Q^2|m-2> psi[m-2]

    def H(self, psi):
        out = super().H(psi)
        if self.gamma != 0.0:
            p = psi.reshape(self.shape)
            q = np.empty_like(p)
            self._Q2(p, self.cmode, q)
            out += self.gamma * np.tensordot(SIGMA_X, q, axes=(1, 0))
        return out


class TangentG(TangentFock):
    """TangentFock with one more generator kind: ('Q2', j, E) meaning E (x) Q_j^2."""

    def V(self, i, psi, qcache=None):
        kind, j, E = self.dH[i]
        if kind == "Q2":
            q = np.empty_like(psi)
            self.fmf._Q2(psi, j, q)
            return np.tensordot(E, q, axes=(1, 0))
        return super().V(i, psi, qcache)


def initial_state(model, nbasis, el_coeffs, vib_spec):
    """psi0 of shape (N, n_0, ...) from fock.py's construction (kron(electronic, mode0, ...))."""
    fb = FockBasis(model, nbasis)
    return fb.initial_state(el_coeffs, vib_spec).reshape((model.n_states, *fb.nbasis))


def observe(psi, psi0):
    """(pops (N,), rho12 complex, amp complex)."""
    N = psi.shape[0]
    f = psi.reshape(N, -1)
    pops = np.sum(np.abs(f) ** 2, axis=1)
    rho12 = np.sum(f[0] * np.conj(f[1]))
    amp = np.vdot(psi0.ravel(), psi.ravel())
    return pops, rho12, amp


def observe_tl(X, psi0):
    """Derivatives (P params): dP (N, P), dRe rho12 (P,), dA (P,)."""
    psi = X[0]
    N = psi.shape[0]
    f = psi.reshape(N, -1)
    P = X.shape[0] - 1
    amp = np.vdot(psi0.ravel(), psi.ravel())
    dP, dR, dA = np.empty((N, P)), np.empty(P), np.empty(P)
    for i in range(P):
        g = X[i + 1].reshape(N, -1)
        dP[:, i] = 2.0 * np.real(np.sum(np.conj(f) * g, axis=1))
        dR[i] = np.real(np.sum(g[0] * np.conj(f[1]) + f[0] * np.conj(g[1])))
        dA[i] = 2.0 * np.real(np.conj(amp) * np.vdot(psi0.ravel(), X[i + 1].ravel()))
    return dP, dR, dA


def _sched(t_end, dt, n_sub):
    K = int(round(t_end / dt))
    if abs(K * dt - t_end) > 1e-9 or n_sub < 1:
        raise ValueError("bad output schedule")
    return K, dt / n_sub


def propagate_plain(fmf, psi0, t_end, dt, bounds, cutoff=1e-15, ckpt=None, monitor=None, n_sub=1):
    """Chebyshev with step dt/n_sub, output every dt. Returns dict of arrays at t = 0, dt, ..., t_end."""
    K, step = _sched(t_end, dt, n_sub)
    P = Chebyshev(fmf.H, bounds[0], bounds[1], step, cutoff)
    st = ckpt.load() if ckpt is not None else None
    if st is None:
        psi, k0 = psi0.copy(), 0
        o = observe(psi, psi0)
        pops, rho, amp = [o[0]], [o[1]], [o[2]]
    else:
        psi, k0 = st["psi"], st["step"]
        pops, rho, amp = list(st["pops"]), list(st["rho12"]), list(st["amp"])
    for k in range(k0, K):
        for _ in range(n_sub):
            psi = P.step(psi)
        o = observe(psi, psi0)
        pops.append(o[0]); rho.append(o[1]); amp.append(o[2])
        if monitor is not None:
            monitor((k + 1) * dt, o[0])
        if ckpt is not None and k + 1 < K:
            ckpt.maybe_save(k + 1, {"psi": psi, "pops": np.array(pops), "rho12": np.array(rho), "amp": np.array(amp)})
    pops = np.array(pops)
    return {"times": dt * np.arange(K + 1), "pops": pops, "rho12": np.array(rho), "amp": np.array(amp),
            "info": {"cheb_terms": P.K, "R": P.R, "max_norm_dev": float(np.max(np.abs(pops.sum(1) - 1.0)))}}


def propagate_tl_g(tf, psi0, t_end, dt, bounds, cutoff=1e-15, ckpt=None, monitor=None, n_sub=1):
    """Tangent-linear (augmented block, k^2-weighted cut) from a general psi0; step dt/n_sub, output every dt."""
    K, step = _sched(t_end, dt, n_sub)
    S = ChebyshevTL(tf.A, bounds[0], bounds[1], step, cutoff)
    st = ckpt.load() if ckpt is not None else None
    if st is None:
        X = np.zeros(tf.block_shape, complex)
        X[0] = psi0
        k0 = 0
        o, d = observe(X[0], psi0), observe_tl(X, psi0)
        rec = {"pops": [o[0]], "rho12": [o[1]], "amp": [o[2]], "J_pops": [d[0]], "J_rerho": [d[1]], "J_auto": [d[2]]}
    else:
        X, k0 = st["X"], st["step"]
        rec = {k: list(st[k]) for k in ("pops", "rho12", "amp", "J_pops", "J_rerho", "J_auto")}
    for k in range(k0, K):
        for _ in range(n_sub):
            X = S.step(X)
        o, d = observe(X[0], psi0), observe_tl(X, psi0)
        for key, v in zip(("pops", "rho12", "amp", "J_pops", "J_rerho", "J_auto"), (*o, *d)):
            rec[key].append(v)
        if monitor is not None:
            monitor((k + 1) * dt, o[0])
        if ckpt is not None and k + 1 < K:
            ckpt.maybe_save(k + 1, {"X": X, **{key: np.array(v) for key, v in rec.items()}})
    out = {key: np.array(v) for key, v in rec.items()}
    out["times"] = dt * np.arange(K + 1)
    out["info"] = {"cheb_terms_tl": S.K, "R": S.R, "max_norm_dev": float(np.max(np.abs(out["pops"].sum(1) - 1.0)))}
    return out
