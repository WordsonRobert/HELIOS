"""Matrix-free Fock-basis H*psi and a Chebyshev propagator.

Same basis and convention as fock.py (kron(electronic, mode0, mode1, ...),
exact single-mode Q matrix elements), but the Hamiltonian is never assembled:
psi is held as an array of shape (N, n_0, ..., n_{M-1}) and

    H psi = sum_j omega_j (n_j + 1/2) psi  +  W0 psi  +  sum_j W1[j] (Q_j psi)

where W0 and W1[j] act on the electronic index and Q_j on vibrational axis j.
All electronic products are done as one matrix product
    [W0 | W1[0] | ... | W1[M-1]]  @  [psi ; Q_0 psi ; ... ; Q_{M-1} psi].
W2 terms are not implemented (raise), since no model that uses this module has them.

Chebyshev step (Tal-Ezer & Kosloff):
    exp(-i H dt / hbar) = exp(-i Ebar dt/hbar) sum_k c_k J_k(R) T_k(Hn),
    Hn = (H - Ebar) / dE,  R = dE dt / hbar,  c_0 = 1, c_k = 2 (-i)^k,
with [Ebar - dE, Ebar + dE] enclosing the spectrum of the truncated H. The
series is cut when |J_k(R)| < cutoff for k > R.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import jv

from .model import VibronicModel
from .units import HBAR_EV_FS


class FockMF:
    def __init__(self, model: VibronicModel, nbasis):
        if np.any(model.W2 != 0):
            raise NotImplementedError("W2 terms are not implemented in the matrix-free path")
        M, N = model.n_modes, model.n_states
        self.nbasis = [int(nbasis)] * M if np.isscalar(nbasis) else [int(n) for n in nbasis]
        self.model, self.M, self.N = model, M, N
        self.shape = (N, *self.nbasis)
        self.D_vib = int(np.prod(self.nbasis))
        self.dim = N * self.D_vib
        self.real = model.is_real
        self.Wcat = np.concatenate([model.W0] + [model.W1[j] for j in range(M)], axis=1).astype(
            complex)                                               # (N, (M+1) N)
        if self.real:
            self.Wcat = self.Wcat.real.copy()
        # harmonic diagonal, shape (1, n0, n1, ...)
        h = np.zeros(self.nbasis)
        for j, (w, n) in enumerate(zip(model.omega, self.nbasis)):
            sh = [1] * M; sh[j] = n
            h = h + w * (np.arange(n) + 0.5).reshape(sh)
        self.harm = h[None]
        self.qoff = [np.sqrt(np.arange(1, n) / 2.0) for n in self.nbasis]   # <m-1|Q|m> = sqrt(m/2)
        self._buf = None

    def _Q(self, psi, j, out):
        """out = Q_j psi along vibrational axis j (array axis j+1)."""
        ax = j + 1
        n = self.nbasis[j]
        sh = [1] * (self.M + 1); sh[ax] = n - 1
        c = self.qoff[j].reshape(sh)
        out[...] = 0
        sl = lambda a, b: tuple(slice(a, b) if k == ax else slice(None) for k in range(self.M + 1))
        out[sl(0, n - 1)] += c * psi[sl(1, n)]      # (Q psi)[m] += sqrt((m+1)/2) psi[m+1]
        out[sl(1, n)] += c * psi[sl(0, n - 1)]      # (Q psi)[m] += sqrt(m/2)     psi[m-1]

    def H(self, psi):
        psi = psi.reshape(self.shape)
        N, M = self.N, self.M
        if self._buf is None or self._buf.dtype != psi.dtype:
            self._buf = np.empty(((M + 1) * N, self.D_vib), dtype=psi.dtype)
        B = self._buf
        B[:N] = psi.reshape(N, -1)
        for j in range(M):
            self._Q(psi, j, B[(j + 1) * N:(j + 2) * N].reshape(self.shape))
        out = (self.Wcat @ B).reshape(self.shape)
        out += self.harm * psi
        return out

    def initial_state(self, el_index: int):
        psi = np.zeros(self.shape, complex)
        psi[(el_index,) + (0,) * self.M] = 1.0
        return psi

    def spectral_bounds(self, pad_frac=0.02, seed=0):
        op = LinearOperator((self.dim, self.dim), dtype=float if self.real else complex,
                            matvec=lambda v: self.H(v.astype(float if self.real else complex)).ravel())
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(self.dim)
        lo = eigsh(op, k=1, which="SA", tol=1e-8, v0=v0, return_eigenvectors=False)[0]
        hi = eigsh(op, k=1, which="LA", tol=1e-8, v0=v0, return_eigenvectors=False)[0]
        pad = pad_frac * (hi - lo) + 1e-3
        return float(lo - pad), float(hi + pad)

    def populations(self, psi):
        return np.sum(np.abs(psi.reshape(self.N, -1)) ** 2, axis=1)

    def top_level_weight(self, psi, k=2):
        """Per mode: norm in the top k Fock levels."""
        p = np.abs(psi) ** 2
        out = []
        for j in range(self.M):
            ax = j + 1
            sl = tuple(slice(self.nbasis[j] - k, None) if a == ax else slice(None) for a in range(self.M + 1))
            out.append(float(p[sl].sum()))
        return out


class Chebyshev:
    def __init__(self, Hop, Emin, Emax, dt, cutoff=1e-15):
        self.Hop = Hop
        self.Ebar = 0.5 * (Emax + Emin)
        self.dE = 0.5 * (Emax - Emin)
        self.dt = float(dt)
        R = self.dE * self.dt / HBAR_EV_FS
        kmax = int(R + 30)
        while True:
            J = jv(np.arange(kmax + 1), R)
            tail = np.where((np.arange(kmax + 1) > R) & (np.abs(J) < cutoff))[0]
            if tail.size:
                K = int(tail[0])
                break
            kmax *= 2
        k = np.arange(K + 1)
        c = np.where(k == 0, 1.0, 2.0) * (-1j) ** k * J[:K + 1]
        self.coef = c * np.exp(-1j * self.Ebar * self.dt / HBAR_EV_FS)
        self.R, self.K = R, K

    def step(self, psi):
        Hn = lambda v: (self.Hop(v) - self.Ebar * v) / self.dE
        p0 = psi
        p1 = Hn(p0)
        out = self.coef[0] * p0 + self.coef[1] * p1
        for k in range(2, self.K + 1):
            p2 = 2.0 * Hn(p1) - p0
            out += self.coef[k] * p2
            p0, p1 = p1, p2
        return out


def propagate_segments(fmf: FockMF, psi0, segments, bounds=None, cutoff=1e-15, monitor=None, ckpt=None):
    """segments: list of (t_end, dt_out); propagate from 0 with output every dt_out.
    Returns times, populations (T, N), max top-level weights per mode, norm drift, info.
    ckpt: optional helios_ref.checkpoint.Checkpoint (state saved after a complete step)."""
    Emin, Emax = bounds if bounds is not None else fmf.spectral_bounds()
    # step schedule: the same t bookkeeping as before checkpointing existed (round(t + dt, 12) per step)
    sched, t_sim = [], 0.0
    for t_end, dt in segments:
        n = int(round((t_end - t_sim) / dt))
        if abs(t_sim + n * dt - t_end) > 1e-9:
            raise ValueError("segment end not a multiple of dt")
        sched.append((dt, n))
        for _ in range(n):
            t_sim = round(t_sim + dt, 12)
    st = ckpt.load() if ckpt is not None else None
    if st is None:
        t, psi = 0.0, psi0.copy()
        times, pops = [0.0], [fmf.populations(psi)]
        topw = np.array(fmf.top_level_weight(psi))
        g0 = 0
    else:
        psi, t, g0 = st["psi"], float(st["t"]), st["step"]
        times, pops, topw = list(st["times"]), list(st["pops"]), st["topw"]
    props = {}
    g = 0                                                    # global step index over all segments
    for dt, n in sched:
        if dt not in props:
            props[dt] = Chebyshev(fmf.H, Emin, Emax, dt, cutoff)
        P = props[dt]
        for s in range(n):
            g += 1
            if g <= g0:
                continue                                     # done before the checkpoint
            psi = P.step(psi)
            t = round(t + dt, 12)
            times.append(t)
            pops.append(fmf.populations(psi))
            topw = np.maximum(topw, fmf.top_level_weight(psi))
            if monitor is not None:
                monitor(t, pops[-1])
            if ckpt is not None and g < sum(x[1] for x in sched):
                ckpt.maybe_save(g, {"psi": psi, "t": t, "times": np.array(times), "pops": np.array(pops),
                                    "topw": topw})
    pops = np.array(pops)
    info = {"Emin": Emin, "Emax": Emax,
            "cheb_terms": {str(k): v.K for k, v in props.items()},
            "max_norm_dev": float(np.max(np.abs(pops.sum(1) - 1.0)))}
    return np.array(times), pops, topw, psi, info
