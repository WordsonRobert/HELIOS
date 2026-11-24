"""G4 pre-run checks registered in R4: theta round trip, matrix-free dH, tangent-linear against a dense
block exponential and against FD, torch reverse mode against TL, expm_multiply against Chebyshev."""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

BENCH = Path(__file__).resolve().parents[2]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("g4_common", BENCH / "scripts" / "g4" / "common.py")
g4 = sys.modules["g4_common"] = importlib.util.module_from_spec(_spec)   # unique name (g2/g3 tests import "common")
_spec.loader.exec_module(g4)

from helios_ref.cheb import propagate_segments  # noqa: E402
from helios_ref.expm_ind import populations_expm  # noqa: E402
from helios_ref.fock import FockBasis, propagate_eig  # noqa: E402
from helios_ref.tangent import propagate_tl  # noqa: E402
from helios_ref.units import HBAR_EV_FS  # noqa: E402

SMALL = {"G4P": (4, 4, 3, 3), "G4S": (5, 5, 4), "M2": (20,)}
FAM = {"G4P": g4.g4p, "G4S": g4.g4s, "M2": g4.m2}


@pytest.mark.parametrize("name", list(FAM))
def test_theta_star_round_trip(name):
    f = FAM[name]()
    m = f.model(f.theta_star)
    assert np.array_equal(m.W0, f.base.W0) and np.array_equal(m.W1, f.base.W1)


@pytest.mark.parametrize("name", ["G4P", "G4S"])
def test_matrix_free_dH_equals_fock(name):
    f = FAM[name]()
    fmf, tf = g4.tangent_for(f, SMALL[name])
    fb = FockBasis(f.model(f.theta_star), SMALL[name])
    rng = np.random.default_rng(1)
    v = rng.standard_normal(fmf.dim) + 1j * rng.standard_normal(fmf.dim)
    for i, (kind, idx, _) in enumerate(f.params):
        ref = fb.dH(kind, idx) @ v
        got = tf.V(i, v.reshape(fmf.shape)).ravel()
        assert np.max(np.abs(got - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))


def _tl(f, nb, K, dt=1.0):
    fmf, tf = g4.tangent_for(f, nb)
    return propagate_tl(tf, f.init_state, K * dt, dt, dt, fmf.spectral_bounds())


def test_tl_equals_dense_block_exponential():
    f = g4.g4p()
    nb, K = SMALL["G4P"], 30
    t, pops, J, _ = _tl(f, nb, K)
    fb = FockBasis(f.model(f.theta_star), nb)
    H = fb.hamiltonian().toarray()
    n = H.shape[0]
    psi0 = fb.initial_state(np.eye(2)[f.init_state])
    for i in (0, 2, 8):                                     # E_S1, a kappa, lambda
        kind, idx, _ = f.params[i]
        V = fb.dH(kind, idx).toarray()
        A = np.block([[H, np.zeros_like(H)], [V, H]])
        U = sla.expm((-1j / HBAR_EV_FS) * A)
        X = np.concatenate([psi0, np.zeros(n, complex)])
        for k in range(1, K + 1):
            X = U @ X
            psi, phi = X[:n].reshape(2, -1), X[n:].reshape(2, -1)
            Jref = 2 * np.real(np.sum(np.conj(psi) * phi, axis=1))
            assert np.max(np.abs(J[k, :, i] - Jref)) <= 1e-10 * max(1.0, np.max(np.abs(J[:, :, i])))
            assert np.max(np.abs(pops[k] - np.sum(np.abs(psi) ** 2, axis=1))) <= 1e-12


def test_tl_agrees_with_fd_of_dense_eig():
    f = g4.m2()
    nb, K = SMALL["M2"], 40
    t, pops, J, _ = _tl(f, nb, K)
    times = np.arange(K + 1) * 1.0
    th = f.theta_star
    h = np.where(th == 0, 1e-6, 1e-5 * np.abs(th))
    for i in range(len(th)):
        ys = []
        for s in (+1, -1):
            tt = th.copy(); tt[i] += s * h[i]
            fb = FockBasis(f.model(tt), nb)
            psi = propagate_eig(fb.hamiltonian(), fb.initial_state(np.eye(2)[f.init_state]), times)
            ys.append(fb.populations(psi))
        Jfd = (ys[0] - ys[1]) / (2 * h[i])
        assert np.max(np.abs(Jfd - J[:, :, i])) <= 1e-6 * np.max(np.abs(J[:, :, i]))


def test_torch_reverse_mode_equals_tl():
    from helios_ref.jac_torch import jacobian_dense
    f = g4.m2()
    nb, K = SMALL["M2"], 20
    t, pops, J2, _ = _tl(f, nb, K)
    H0, Vs, psi0 = g4.dense_family(f, nb)
    y3, J3 = jacobian_dense(H0, Vs, f.theta_star, psi0, 2, 1.0, K)
    assert np.max(np.abs(y3 - pops[1:])) <= 1e-12
    assert np.max(np.abs(J3 - J2[1:])) <= 1e-8 * np.max(np.abs(J3))


def test_expm_multiply_equals_chebyshev():
    f = g4.g4s()
    nb, K = SMALL["G4S"], 20
    m = f.model(f.theta_star)
    pe, _ = populations_expm(m, nb, f.init_state, 1.0, K)
    fmf, _ = g4.tangent_for(f, nb)
    _, pc, _, _, _ = propagate_segments(fmf, fmf.initial_state(f.init_state), [(K * 1.0, 1.0)])
    assert np.max(np.abs(pe - pc)) <= 1e-10
