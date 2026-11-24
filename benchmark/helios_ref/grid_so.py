"""Independent check: split-operator FFT propagation on a uniform position grid.

Shares no operator-assembly code with fock.py: the potential is evaluated
pointwise from the model arrays, the kinetic energy is applied in k-space.

In dimensionless normal coordinates the vibrational Hamiltonian of mode j is
    h_j = (omega_j / 2) (p_j^2 + Q_j^2),   p_j = -i d/dQ_j,
so the kinetic factor is exp(-i omega_j k^2 dt / (2 hbar)), and the harmonic
potential omega_j Q_j^2 / 2 is added to the diagonal of W(Q).
Strang splitting: exp(-iV dt/2h) exp(-iT dt/h) exp(-iV dt/2h), error O(dt^2).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft as sfft

from .model import VibronicModel
from .units import HBAR_EV_FS


class GridSO:
    def __init__(self, model: VibronicModel, npts, qmax=None, box=None, lean=False, lowmem=False):
        """Symmetric boxes [-qmax, qmax) per mode, or explicit box = [(lo, hi), ...].
        lean=True: never hold W or exp(-iV dt) on the full grid; diagonalise W(Q)
        chunk by chunk and keep only eigenvalues and eigenvectors (for propagate_lean).
        lowmem=True (implies lean): also skip the full-grid kinetic array T; use
        propagate_lowmem."""
        lean = lean or lowmem
        self.lowmem = lowmem
        M = model.n_modes
        self.model = model
        self.npts = [int(npts)] * M if np.isscalar(npts) else list(npts)
        if box is None:
            qm = [float(qmax)] * M if np.isscalar(qmax) else list(qmax)
            box = [(-L, L) for L in qm]
        self.box = [(float(a), float(b)) for a, b in box]
        self.qmax = [b for _, b in self.box]
        self.axes = [np.linspace(a, b, n, endpoint=False) for n, (a, b) in zip(self.npts, self.box)]
        self.dQ = [a[1] - a[0] for a in self.axes]
        ks = [2 * np.pi * np.fft.fftfreq(n, d=d) for n, d in zip(self.npts, self.dQ)]
        self.ks = ks
        if not lowmem:
            kmesh = np.meshgrid(*ks, indexing="ij")
            self.T = sum(0.5 * w * k ** 2 for w, k in zip(model.omega, kmesh))
        self.dV = float(np.prod(self.dQ))
        if lean:
            self._eig_chunked()
            self.W = None
            return
        mesh = np.meshgrid(*self.axes, indexing="ij")
        self.Qgrid = np.stack(mesh, axis=-1)                       # (*npts, M)
        W = model.W_at(self.Qgrid)                                 # (*npts, N, N)
        if model.is_real:
            W = W.real
        harm = 0.5 * np.einsum("...j,j->...", self.Qgrid ** 2, model.omega)
        W = W + harm[..., None, None] * np.eye(model.n_states)
        self.W = W

    def gaussian_state(self, el_coeffs, vib_spec=None):
        """Ground state pi^-1/4 exp(-Q^2/2) per mode, or a Fock-1 state Q*sqrt(2)*g, or
        a coherent state ('coherent', d) = g(Q-d)."""
        M = self.model.n_modes
        vib_spec = vib_spec if vib_spec is not None else [0] * M
        chi = np.ones(self.npts, dtype=complex)
        for j, s in enumerate(vib_spec):
            q = self.axes[j]
            if isinstance(s, (int, np.integer)) and s == 0:
                f = np.pi ** -0.25 * np.exp(-q ** 2 / 2)
            elif isinstance(s, (int, np.integer)) and s == 1:
                f = np.pi ** -0.25 * np.sqrt(2.0) * q * np.exp(-q ** 2 / 2)
            elif s[0] == "coherent":
                f = np.pi ** -0.25 * np.exp(-(q - s[1]) ** 2 / 2)
            else:
                raise ValueError(s)
            shape = [1] * M; shape[j] = -1
            chi = chi * f.reshape(shape)
        chi /= np.sqrt(np.sum(np.abs(chi) ** 2) * self.dV)
        el = np.asarray(el_coeffs, dtype=complex)
        el = el / np.linalg.norm(el)
        return chi[..., None] * el                                  # (*npts, N)

    def propagate(self, psi0, t_end, dt, out_every):
        """Returns times and diabatic populations every `out_every` steps."""
        nsteps = int(round(t_end / dt))
        if abs(nsteps * dt - t_end) > 1e-9:
            raise ValueError("t_end must be a multiple of dt")
        ev, U = np.linalg.eigh(self.W)                              # batched over the grid
        half = np.exp(-1j * ev * dt / (2 * HBAR_EV_FS))
        expV = np.einsum("...ab,...b,...cb->...ac", U, half, np.conj(U))
        N = self.model.n_states
        eV = [[np.ascontiguousarray(expV[..., a, b]) for b in range(N)] for a in range(N)]
        expT = np.exp(-1j * self.T * dt / HBAR_EV_FS)
        axes = tuple(range(self.model.n_modes))

        def apply_V(comp):
            return [sum(eV[a][b] * comp[b] for b in range(N)) for a in range(N)]

        comp = [np.ascontiguousarray(psi0[..., a]) for a in range(N)]
        times, pops = [0.0], [self._pops(np.stack(comp, -1))]
        for s in range(1, nsteps + 1):
            comp = apply_V(comp)
            comp = [sfft.ifftn(expT * sfft.fftn(c, axes=axes, workers=-1), axes=axes, workers=-1)
                    for c in comp]
            comp = apply_V(comp)
            if s % out_every == 0:
                times.append(s * dt)
                pops.append(np.array([np.sum(np.abs(c) ** 2) * self.dV for c in comp]))
        return np.array(times), np.array(pops)

    def _pops(self, psi):
        M = self.model.n_modes
        return (np.abs(psi) ** 2).sum(axis=tuple(range(M))) * self.dV

    def _eig_chunked(self):
        """Eigen-decomposition of W(Q) + harmonic, one slab of the first axis at a time."""
        m, N, M = self.model, self.model.n_states, self.model.n_modes
        P = int(np.prod(self.npts))
        real = m.is_real
        self._ev = np.empty((P, N))
        self._U = np.empty((P, N, N), float if real else complex)
        rest = [a for a in self.axes[1:]]
        sub = np.stack(np.meshgrid(*rest, indexing="ij"), -1).reshape(-1, M - 1) if M > 1 else np.zeros((1, 0))
        n_sub = sub.shape[0]
        for i, q0 in enumerate(self.axes[0]):
            Q = np.concatenate([np.full((n_sub, 1), q0), sub], axis=1)          # (n_sub, M)
            W = np.broadcast_to(m.W0, (n_sub, N, N)) + np.einsum("pj,jab->pab", Q, m.W1)
            if np.any(m.W2 != 0):
                W = W + np.einsum("pj,pk,jkab->pab", Q, Q, m.W2)
            W = W + (0.5 * (Q ** 2) @ m.omega)[:, None, None] * np.eye(N)
            if real:
                W = W.real
            ev, U = np.linalg.eigh(W)
            self._ev[i * n_sub:(i + 1) * n_sub] = ev
            self._U[i * n_sub:(i + 1) * n_sub] = U

    # ------------------------------------------------------------------
    # Memory-lean path for many states / large grids. Same Strang splitting,
    # with consecutive half potential steps merged (exp(-iV dt/2)^2 = exp(-iV dt)).
    def propagate_lean(self, psi0, segments, edge=4, monitor=None, threads=8, ckpt=None):
        """segments: list of (t_end, dt, out_every). psi0 as from gaussian_state.
        Returns times, populations (T, N), max edge norm over t, final psi (N, *npts).
        ckpt: optional helios_ref.checkpoint.Checkpoint. The state is saved right after an output
        half-step (psi synchronised at an output time, s % out_every == 0, s < n); a resume applies the
        same next half-step and continues, so the arithmetic is that of an uninterrupted run."""
        N, M = self.model.n_states, self.model.n_modes
        P = int(np.prod(self.npts))
        if getattr(self, "_U", None) is None:
            ev, U = np.linalg.eigh(self.W.reshape(P, N, N))
            self.W = None                                          # free
        else:
            ev, U = self._ev, self._U
        UT = np.ascontiguousarray(np.swapaxes(U, 1, 2).conj())
        axes = tuple(range(1, M + 1))
        psi = np.ascontiguousarray(np.moveaxis(psi0, -1, 0))       # (N, *npts)
        edge_mask = np.zeros(self.npts, bool)
        for j, n in enumerate(self.npts):
            sl = [slice(None)] * M; sl[j] = np.r_[0:edge, n - edge:n]
            edge_mask[tuple(sl)] = True

        # Diagnostics: per axis, the marginal density maximised over output times, and the
        # norm in the outer `edge` points at each end (max over t). Available after the run as
        # self.edge_by_end and self.marginal_max.
        self.marginal_max = [np.zeros(n) for n in self.npts]
        self.edge_by_end = {}

        def track(psi):
            rho = np.sum(np.abs(psi) ** 2, axis=0) * self.dV        # (*npts)
            for j in range(M):
                mj = rho.sum(axis=tuple(k for k in range(M) if k != j))
                self.marginal_max[j] = np.maximum(self.marginal_max[j], mj)
                for end, val in (("lo", mj[:edge].sum()), ("hi", mj[-edge:].sum())):
                    key = f"mode{j}_{end}"
                    self.edge_by_end[key] = max(self.edge_by_end.get(key, 0.0), float(val))

        def make(dt):
            return np.exp(-1j * ev * dt / HBAR_EV_FS)              # (P, N) phases

        def mm(A, x):                                              # (P,N,N) @ (P,N) complex
            if np.isrealobj(A):
                return (np.matmul(A, x.real[:, :, None])[:, :, 0]
                        + 1j * np.matmul(A, x.imag[:, :, None])[:, :, 0])
            return np.matmul(A, x[:, :, None])[:, :, 0]

        # The per-point N x N products are independent: run them on slabs in threads
        # (numpy releases the GIL in matmul). Same arithmetic as the serial form.
        nthr = max(1, min(threads, P))
        edges = np.linspace(0, P, 4 * nthr + 1).astype(int)
        pool = ThreadPoolExecutor(nthr)

        def apply(ph, psi):
            src = psi.reshape(N, P)
            dst = np.empty_like(src)

            def job(i):
                sl = slice(edges[i], edges[i + 1])
                c = mm(UT[sl], src[:, sl].T) * ph[sl]
                dst[:, sl] = mm(U[sl], c).T
            list(pool.map(job, range(len(edges) - 1)))
            return dst.reshape(psi.shape)

        t = 0.0
        times, pops = [0.0], [np.sum(np.abs(psi.reshape(N, -1)) ** 2, 1) * self.dV]
        edge_max = float(np.sum(np.abs(psi[:, edge_mask]) ** 2) * self.dV)
        track(psi)
        st = ckpt.load() if ckpt is not None else None
        g0, s0 = (int(st["seg"]), int(st["s"])) if st is not None else (-1, 0)
        if st is not None:
            psi = np.ascontiguousarray(st["psi"])
            times, pops, edge_max = list(st["times"]), list(st["pops"]), float(st["edge_max"])
            self.marginal_max = [st[f"marginal_{j}"] for j in range(M)]
            self.edge_by_end = {str(k): float(v) for k, v in zip(st["ebe_keys"], st["ebe_vals"])}
        for gi, (t_end, dt, out_every) in enumerate(segments):
            n = int(round((t_end - t) / dt))
            if abs(t + n * dt - t_end) > 1e-9:
                raise ValueError("segment end not a multiple of dt")
            if gi < g0:                                       # segment finished before the checkpoint
                t = round(t + n * dt, 12)
                continue
            Eh, Ef = make(dt / 2), make(dt)
            expT = np.exp(-1j * self.T * dt / HBAR_EV_FS)[None]
            psi = apply(Eh, psi)                              # segment start, or the half-step after the checkpoint
            for s in range(s0 + 1 if gi == g0 else 1, n + 1):
                psi = sfft.ifftn(expT * sfft.fftn(psi, axes=axes, workers=-1), axes=axes, workers=-1)
                if s % out_every == 0 or s == n:
                    psi = apply(Eh, psi)
                    if s % out_every == 0:
                        t_now = round(t + s * dt, 12)
                        times.append(t_now)
                        pops.append(np.sum(np.abs(psi.reshape(N, -1)) ** 2, 1) * self.dV)
                        edge_max = max(edge_max, float(np.sum(np.abs(psi[:, edge_mask]) ** 2) * self.dV))
                        track(psi)
                        if monitor is not None:
                            monitor(t_now, pops[-1])
                        if ckpt is not None and s != n:
                            keys = sorted(self.edge_by_end)
                            ckpt.maybe_save(len(times) - 1, {
                                "psi": psi, "seg": gi, "s": s, "times": np.array(times), "pops": np.array(pops),
                                "edge_max": edge_max, "ebe_keys": np.array(keys),
                                "ebe_vals": np.array([self.edge_by_end[k] for k in keys]),
                                **{f"marginal_{j}": self.marginal_max[j] for j in range(M)}})
                    if s != n:
                        psi = apply(Eh, psi)
                else:
                    psi = apply(Ef, psi)
            t = round(t + n * dt, 12)
            del Eh, Ef
        pool.shutdown()
        return np.array(times), np.array(pops), edge_max, psi

    # ------------------------------------------------------------------
    def propagate_lowmem(self, psi0, segments, edge=4, monitor=None, threads=8):
        """Same Strang scheme, schedule and per-point arithmetic as propagate_lean, with
        fewer full-grid arrays (for 4-mode grids of ~2e7 points):
          * no conjugate-transposed copy of U (real models only: U^T is used as a view);
          * no full-grid exp(-iV dt) tables: phases are computed per slab from the eigenvalues;
          * the kinetic factor is applied as a product of per-axis 1D factors
            (exp(-i sum_j a_j) = prod_j exp(-i a_j), equal to rounding);
          * FFTs in place, potential step written back slab by slab.
        Returns times, populations (T, N), max edge norm over t, final psi (N, *npts)."""
        N, M = self.model.n_states, self.model.n_modes
        if not self.model.is_real:
            raise NotImplementedError("propagate_lowmem needs a real model")
        if getattr(self, "_U", None) is None:
            self._eig_chunked()
        P = int(np.prod(self.npts))
        ev, U = self._ev, self._U
        axes = tuple(range(1, M + 1))
        psi = np.ascontiguousarray(np.moveaxis(psi0, -1, 0))       # (N, *npts)
        edge_mask = np.zeros(self.npts, bool)
        for j, n in enumerate(self.npts):
            sl = [slice(None)] * M; sl[j] = np.r_[0:edge, n - edge:n]
            edge_mask[tuple(sl)] = True
        self.marginal_max = [np.zeros(n) for n in self.npts]
        self.edge_by_end = {}

        def track(psi):
            rho = np.sum(np.abs(psi) ** 2, axis=0) * self.dV
            for j in range(M):
                mj = rho.sum(axis=tuple(k for k in range(M) if k != j))
                self.marginal_max[j] = np.maximum(self.marginal_max[j], mj)
                for end, val in (("lo", mj[:edge].sum()), ("hi", mj[-edge:].sum())):
                    key = f"mode{j}_{end}"
                    self.edge_by_end[key] = max(self.edge_by_end.get(key, 0.0), float(val))

        def mm(A, x):                                              # real (S,N,N) @ complex (S,N)
            return (np.matmul(A, x.real[:, :, None])[:, :, 0]
                    + 1j * np.matmul(A, x.imag[:, :, None])[:, :, 0])

        nthr = max(1, min(threads, P))
        edges = np.linspace(0, P, 4 * nthr + 1).astype(int)
        pool = ThreadPoolExecutor(nthr)
        flat = psi.reshape(N, P)                                   # view

        def apply(dtv):
            def job(i):
                sl = slice(edges[i], edges[i + 1])
                ph = np.exp(-1j * ev[sl] * dtv / HBAR_EV_FS)
                c = mm(np.swapaxes(U[sl], 1, 2), flat[:, sl].T) * ph
                flat[:, sl] = mm(U[sl], c).T
            list(pool.map(job, range(len(edges) - 1)))

        def kin_factors(dt):
            out = []
            for j, (w, k) in enumerate(zip(self.model.omega, self.ks)):
                sh = [1] * (M + 1); sh[j + 1] = -1
                out.append(np.exp(-1j * (0.5 * w * k ** 2) * dt / HBAR_EV_FS).reshape(sh))
            return out

        def kinetic(fac):
            nonlocal psi, flat
            psi = sfft.fftn(psi, axes=axes, workers=-1, overwrite_x=True)
            for f in fac:
                psi *= f
            psi = sfft.ifftn(psi, axes=axes, workers=-1, overwrite_x=True)
            flat = psi.reshape(N, P)

        t = 0.0
        times, pops = [0.0], [np.sum(np.abs(flat) ** 2, 1) * self.dV]
        edge_max = float(np.sum(np.abs(psi[:, edge_mask]) ** 2) * self.dV)
        track(psi)
        for t_end, dt, out_every in segments:
            n = int(round((t_end - t) / dt))
            if abs(t + n * dt - t_end) > 1e-9:
                raise ValueError("segment end not a multiple of dt")
            fac = kin_factors(dt)
            apply(dt / 2)
            for s in range(1, n + 1):
                kinetic(fac)
                if s % out_every == 0 or s == n:
                    apply(dt / 2)
                    if s % out_every == 0:
                        t_now = round(t + s * dt, 12)
                        times.append(t_now)
                        pops.append(np.sum(np.abs(flat) ** 2, 1) * self.dV)
                        edge_max = max(edge_max, float(np.sum(np.abs(psi[:, edge_mask]) ** 2) * self.dV))
                        track(psi)
                        if monitor is not None:
                            monitor(t_now, pops[-1])
                    if s != n:
                        apply(dt / 2)
                else:
                    apply(dt)
            t = round(t + n * dt, 12)
        pool.shutdown()
        return np.array(times), np.array(pops), edge_max, psi
