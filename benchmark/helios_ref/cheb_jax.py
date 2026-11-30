"""JAX FP64 port of cheb.py's matrix-free Fock-basis H*psi and Chebyshev propagator (REGISTRATION.md R5,
GPU path for G5 Stage B). Batched over parameter points with a leading batch axis.

Same arithmetic definition as cheb.py:
  * psi has shape (B, N, n_0, ..., n_{M-1}); per batch member b,
        H psi = sum_j omega_j (n_j + 1/2) psi + [W0 | W1[0] | ... | W1[M-1]] @ [psi; Q_0 psi; ...; Q_{M-1} psi]
    with Q_j the exact single-mode matrix <m-1|Q|m> = sqrt(m/2) on vibrational axis j; the electronic
    matrices differ per batch member, omega and the basis are shared (theta never contains omega).
  * Chebyshev coefficients, Ebar, dE and the term count K come from cheb.Chebyshev itself (same numpy/scipy
    code, same cut |J_k(R)| < cutoff for k > R), and the step is the same three-term recurrence
        p0 = psi, p1 = Hn p0, out = c0 p0 + c1 p1, p_k = 2 Hn p_{k-1} - p_{k-2}, out += c_k p_k.
  * populations after every step, P[t, n] = sum_v |psi[n, v]|^2.
W2 terms are not implemented (as cheb.py). Every number this module produces is used only after the R5
validation (V1-V3) has passed on the same device type.
"""
from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from .cheb import Chebyshev  # noqa: E402


class FockJaxBatch:
    def __init__(self, models, nbasis):
        m0 = models[0]
        for m in models:
            if np.any(m.W2 != 0):
                raise NotImplementedError("W2 terms are not implemented in the matrix-free path")
            if not (np.array_equal(m.omega, m0.omega) and m.n_states == m0.n_states and m.n_modes == m0.n_modes):
                raise ValueError("batch members must share omega, states and modes")
            if not m.is_real:
                raise ValueError("real models only (G4P)")
        M, N = m0.n_modes, m0.n_states
        self.M, self.N, self.B = M, N, len(models)
        self.nbasis = [int(nbasis)] * M if np.isscalar(nbasis) else [int(n) for n in nbasis]
        self.shape = (N, *self.nbasis)
        self.dim = N * int(np.prod(self.nbasis))
        Wcat = np.stack([np.concatenate([m.W0] + [m.W1[j] for j in range(M)], axis=1).real for m in models])
        self.Wcat = jnp.asarray(Wcat, dtype=jnp.float64)                    # (B, N, (M+1) N)
        h = np.zeros(self.nbasis)
        for j, (w, n) in enumerate(zip(m0.omega, self.nbasis)):
            sh = [1] * M
            sh[j] = n
            h = h + w * (np.arange(n) + 0.5).reshape(sh)
        self.harm = jnp.asarray(h[None, None], dtype=jnp.float64)          # (1, 1, n0, ...)
        self.qoff = [jnp.asarray(np.sqrt(np.arange(1, n) / 2.0)) for n in self.nbasis]

    def _Q(self, psi, j):
        ax = j + 2                                                          # (B, N, modes...)
        n = self.nbasis[j]
        sh = [1] * psi.ndim
        sh[ax] = n - 1
        c = self.qoff[j].reshape(sh)
        lo = jax.lax.slice_in_dim(psi, 0, n - 1, axis=ax)
        hi = jax.lax.slice_in_dim(psi, 1, n, axis=ax)
        pad_end = [(0, 0)] * psi.ndim
        pad_end[ax] = (0, 1)
        pad_front = [(0, 0)] * psi.ndim
        pad_front[ax] = (1, 0)
        # (Q psi)[m] = sqrt((m+1)/2) psi[m+1] + sqrt(m/2) psi[m-1], summed in cheb.py's order
        return jnp.pad(c * hi, pad_end) + jnp.pad(c * lo, pad_front)

    def H(self, psi, Wcat):
        B, N = psi.shape[0], self.N
        parts = [psi.reshape(B, N, -1)] + [self._Q(psi, j).reshape(B, N, -1) for j in range(self.M)]
        stack = jnp.concatenate(parts, axis=1)                              # (B, (M+1) N, D_vib)
        out = jnp.einsum("bij,bjv->biv", Wcat.astype(stack.dtype), stack).reshape(psi.shape)
        return out + self.harm * psi

    def initial_state(self, el_index):
        psi = np.zeros((self.B, *self.shape), complex)
        psi[(slice(None), el_index) + (0,) * self.M] = 1.0
        return jnp.asarray(psi)

    @staticmethod
    def populations(psi):
        B, N = psi.shape[:2]
        return jnp.sum(jnp.abs(psi.reshape(B, N, -1)) ** 2, axis=2)


def make_propagator(fj: FockJaxBatch, bounds, dt, n_steps, cutoff=1e-15):
    """Returns (jitted f(Wcat, psi0) -> pops (n_steps+1, B, N), info). Coefficients from cheb.Chebyshev."""
    ch = Chebyshev(None, bounds[0], bounds[1], dt, cutoff)
    coef = jnp.asarray(ch.coef)
    Ebar, dE, K = float(ch.Ebar), float(ch.dE), int(ch.K)

    def step(psi, Wcat):
        Hn = lambda v: (fj.H(v, Wcat) - Ebar * v) / dE
        p0 = psi
        p1 = Hn(p0)
        out = coef[0] * p0 + coef[1] * p1

        def body(k, carry):
            p0, p1, out = carry
            p2 = 2.0 * Hn(p1) - p0
            return p1, p2, out + coef[k] * p2
        _, _, out = jax.lax.fori_loop(2, K + 1, body, (p0, p1, out))
        return out

    def run(Wcat, psi0):
        def scan_body(psi, _):
            psi = step(psi, Wcat)
            return psi, fj.populations(psi)
        _, P = jax.lax.scan(scan_body, psi0, None, length=n_steps)
        return jnp.concatenate([fj.populations(psi0)[None], P], axis=0)

    return jax.jit(run), {"Ebar": Ebar, "dE": dE, "cheb_terms": K, "R": float(ch.R)}


def bytes_per_member(dim):
    """Working-set estimate per batch member: about 14 complex128 states (psi, p0, p1, out, p2, the
    (M+1)-block stack for M = 4, H output and temporaries)."""
    return 14 * dim * 16


def populations_batch(models, nbasis, el_index, bounds, dt, n_steps, cutoff=1e-15):
    """Populations (B, n_steps+1, N) for a batch of models; numpy out."""
    fj = FockJaxBatch(models, nbasis)
    f, info = make_propagator(fj, bounds, dt, n_steps, cutoff)
    P = f(fj.Wcat, fj.initial_state(el_index))
    return np.transpose(np.asarray(P), (1, 0, 2)), info
