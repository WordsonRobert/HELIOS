"""JAX propagator + exact Jacobian for small vibronic models.  [PROTOTYPE]

Why this exists: Phase 2 needs hundreds of Fisher matrices. Finite differences on
CPU (what G4 uses to *validate*) are far too slow for that. Because H is linear in
theta (helios/linear_param.py), forward-mode autodiff through a fixed-step exact
propagator gives the Jacobian dP(t)/dtheta in one pass per parameter.

Method: dense H(theta) (fine up to dim ~ few thousand; use a GPU with good FP64 for
larger), one-step propagator U = expm(-i H dt / hbar), repeated application.
expm is differentiable in JAX; eigh is avoided because harmonic-ladder degeneracies
make eigh-gradients NaN.

Status: tests/test_jaxprop.py checks populations against benchmark/helios_ref (the
gate reference) and the Jacobian against central finite differences on a SYNTHETIC
model. That is a sandbox check, NOT a registered gate result. Before Phase 2 uses
this, register and run it as a gate against G4's validated FD Jacobians.
"""
from __future__ import annotations

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import expm
    jax.config.update("jax_enable_x64", True)     # FP64 is mandatory for this project
except ImportError as e:  # pragma: no cover
    raise ImportError("helios.jaxprop needs JAX: pip install -r requirements-jax.txt") from e

from ._ref import helios_ref  # noqa: F401
from helios_ref.units import HBAR_EV_FS

from .linear_param import LinearModel


class JaxPropagator:
    def __init__(self, lm: LinearModel, psi0: np.ndarray, dt_fs: float, n_steps: int):
        self.lm = lm
        self.H_harm = jnp.asarray(lm.H_harm.toarray(), dtype=jnp.complex128)
        self.G = jnp.asarray(np.stack([g.toarray() for g in lm.G]), dtype=jnp.complex128)
        self.psi0 = jnp.asarray(psi0, dtype=jnp.complex128)
        self.dt = float(dt_fs)
        self.n_steps = int(n_steps)
        self.N = lm.basis.model.n_states
        self.D_vib = lm.basis.D_vib
        self._pops = jax.jit(self._populations)
        self._jac = jax.jit(jax.jacfwd(self._populations))

    def _H(self, theta):
        return self.H_harm + jnp.tensordot(theta.astype(jnp.complex128), self.G, axes=1)

    def _populations(self, theta):
        U = expm((-1j * self.dt / HBAR_EV_FS) * self._H(theta))

        def step(psi, _):
            psi = U @ psi
            return psi, psi

        _, traj = jax.lax.scan(step, self.psi0, None, length=self.n_steps)
        traj = jnp.concatenate([self.psi0[None, :], traj], axis=0)
        p = jnp.abs(traj.reshape(traj.shape[0], self.N, self.D_vib)) ** 2
        return p.sum(-1)                                    # (T, N)

    def times(self) -> np.ndarray:
        return np.arange(self.n_steps + 1) * self.dt

    def populations(self, theta) -> np.ndarray:
        return np.asarray(self._pops(jnp.asarray(theta, dtype=jnp.float64)))

    def jacobian(self, theta) -> np.ndarray:
        """dP[t, state] / dtheta[i], shape (T, N, P)."""
        return np.asarray(self._jac(jnp.asarray(theta, dtype=jnp.float64)))
