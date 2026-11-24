"""Sandbox checks for the JAX prototype against the Phase-1 reference propagator.

SYNTHETIC models only (same as the gate's M2). These tests are NOT a registered gate;
they only show the prototype is worth registering one for.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from helios._ref import helios_ref  # noqa: F401,E402
from helios_ref.fock import FockBasis, propagate  # noqa: E402
from helios_ref.model import lvc_two_state  # noqa: E402

from helios.fisher import fim_from_jacobian, identifiability_rank  # noqa: E402
from helios.jaxprop import JaxPropagator  # noqa: E402
from helios.linear_param import LinearModel, Param, all_nonzero_params  # noqa: E402

DT, NSTEP, NB = 0.5, 200, 24                       # 0-100 fs
M2 = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1)  # SYNTHETIC, = gate model M2


def _setup(model=M2, with_energies=False):
    fb = FockBasis(model, NB)
    params = all_nonzero_params(model)
    if with_energies:   # include both diagonal energies even if one is exactly 0
        params = [Param("W0", (0, 0)), Param("W0", (1, 1))] + [p for p in params if p.which != "W0"]
    lm = LinearModel(fb, params)
    psi0 = fb.initial_state((0, 1))
    return fb, lm, psi0, JaxPropagator(lm, psi0, DT, NSTEP)


def test_linear_param_reproduces_hamiltonian():
    fb, lm, _, _ = _setup()
    th = lm.theta_of(M2)
    d = (lm.H(th) - fb.hamiltonian()).toarray()
    assert np.max(np.abs(d)) < 1e-13


def test_populations_match_gate_reference():
    fb, lm, psi0, jp = _setup()
    t = jp.times()
    ref = fb.populations(propagate(fb.hamiltonian(), psi0, t))
    got = jp.populations(lm.theta_of(M2))
    assert np.max(np.abs(got - ref)) < 1e-10
    assert np.max(np.abs(got[:, 0])) > 0.01          # not frozen


def test_jacobian_matches_central_fd():
    """Central FD error must shrink as h^2 (x100 per decade) toward the autodiff value,
    and be < 1e-7 relative to max|J| at h = 1e-6. Sandbox run: O(h^2) seen down to a
    round-off plateau ~5e-9 relative near h = 1e-7."""
    _, lm, _, jp = _setup()
    th = lm.theta_of(M2)
    J = jp.jacobian(th)
    scale = np.abs(J).max()

    def err(h):
        out = 0.0
        for i in range(th.size):
            e = np.zeros_like(th); e[i] = h
            fd = (jp.populations(th + e) - jp.populations(th - e)) / (2 * h)
            out = max(out, np.abs(J[..., i] - fd).max())
        return out

    e5, e6 = err(1e-5), err(1e-6)
    assert 50 < e5 / e6 < 200            # second-order convergence onto the autodiff Jacobian
    assert e6 / scale < 1e-7


def test_energy_shift_is_a_null_direction():
    """Adding c*I to H never changes populations: theta direction (dE1, dE2) = (1, 1)
    must be (numerically) null. This is the content of the Lean theorems."""
    _, lm, _, jp = _setup(with_energies=True)
    th = lm.theta_of(M2)
    J = jp.jacobian(th)
    names = [p.idx for p in lm.params]
    i1, i2 = names.index((0, 0)), names.index((1, 1))
    v = np.zeros(th.size); v[i1] = v[i2] = 1.0
    I = fim_from_jacobian(J, 0.01)
    assert v @ I @ v < 1e-12 * np.trace(I)
    assert identifiability_rank(I) < th.size
