"""G6 pre-run checks registered in R7 (small basis): explicit 10-parameter enumeration with gamma = 0; the
matrix-free gamma Q_c^2 sigma_x term against fock.py's sparse W2 assembly; gamma = 0 adds nothing; the tangent-linear
derivatives of all G6 observables against a dense augmented exponential and against FD; the Pi symmetry of H at
gamma = 0 and of the starts; the spectral-bound union rule."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

BENCH = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("g6common_test", BENCH / "scripts" / "g6" / "g6common.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

from helios_ref.cheb import FockMF  # noqa: E402
from helios_ref.fock import FockBasis  # noqa: E402
from helios_ref.g6ext import SIGMA_X, FockMFG, TangentG, initial_state, observe, observe_tl  # noqa: E402
from helios_ref.model import VibronicModel  # noqa: E402
from helios_ref.units import HBAR_EV_FS  # noqa: E402

NB = (5, 4, 3, 3)


def model_w2(f, gamma):
    m = f.model(f.theta_star)
    W2 = np.zeros((m.n_modes, m.n_modes, 2, 2), complex)
    W2[g.CMODE, g.CMODE] = gamma * SIGMA_X
    return VibronicModel(omega=m.omega, W0=m.W0, W1=m.W1, W2=W2, state_labels=m.state_labels, mode_labels=m.mode_labels)


def test_parameter_enumeration_includes_zero_gamma():
    f, params, theta, dH = g.family()
    assert len(params) == 10 and params[-1] == g.GAMMA_LABEL and theta[-1] == 0.0
    assert params[:9] == [p[2] for p in f.params] and np.array_equal(theta[:9], f.theta_star)
    assert dH[-1][0] == "Q2" and dH[-1][1] == g.CMODE and np.array_equal(dH[-1][2], SIGMA_X)
    assert f.base.mode_labels[g.CMODE] == "nu10a" and params[g.lambda_index(params)] == "lambda_nu10a"
    assert np.all(f.base.W2 == 0)                      # the published G3a model has no quadratic term


def test_matrix_free_gamma_term_matches_fock_w2():
    f, *_ = g.family()
    rng = np.random.default_rng(1)
    v = rng.standard_normal((2, *NB)) + 1j * rng.standard_normal((2, *NB))
    for gam in (0.07, -0.03):
        H = FockBasis(model_w2(f, gam), NB).hamiltonian()
        got = FockMFG(f.model(f.theta_star), NB, gamma=gam).H(v.copy()).ravel()
        assert np.max(np.abs(got - H @ v.ravel())) <= 1e-12 * np.max(np.abs(H @ v.ravel()))
    # dH/dgamma = sigma_x (x) Q_c^2 = fock.py dH('W2', (c, c, 0, 1))
    fb = FockBasis(f.model(f.theta_star), NB)
    V = fb.dH("W2", (g.CMODE, g.CMODE, 0, 1))
    q = np.empty_like(v)
    fm = FockMFG(f.model(f.theta_star), NB)
    fm._Q2(v, g.CMODE, q)
    assert np.max(np.abs(np.tensordot(SIGMA_X, q, axes=(1, 0)).ravel() - V @ v.ravel())) <= 1e-13


def test_gamma_zero_adds_nothing():
    f, *_ = g.family()
    rng = np.random.default_rng(2)
    v = rng.standard_normal((2, *NB)) + 1j * rng.standard_normal((2, *NB))
    a = FockMF(f.model(f.theta_star), NB).H(v.copy())
    b = FockMFG(f.model(f.theta_star), NB, gamma=0.0).H(v.copy())
    assert np.array_equal(a, b)


def _dense(f, gam):
    return FockBasis(model_w2(f, gam), NB).hamiltonian().toarray()


@pytest.mark.parametrize("start", list(g.STARTS))
def test_tl_all_observables_vs_dense_and_fd(start):
    f, params, theta, dH = g.family()
    el, vib = g.STARTS[start]
    psi0 = initial_state(f.model(f.theta_star), NB, el, vib)
    cols = [params.index(g.GAMMA_LABEL), g.lambda_index(params), 0]
    fm = FockMFG(f.model(f.theta_star), NB, gamma=0.0)
    tf = TangentG(fm, [dH[i] for i in cols])
    H0 = _dense(f, 0.0)
    fb = FockBasis(f.model(f.theta_star), NB)
    Vs = [fb.dH("W2", (g.CMODE, g.CMODE, 0, 1)).toarray(), fb.dH("W1", (0, 0, 1)).toarray(), fb.dH("W0", (0, 0)).toarray()]
    t = 7.0
    n = H0.shape[0]
    for i, V in enumerate(Vs):
        # matrix-free generator equals the dense V_i
        x = psi0.copy()
        assert np.max(np.abs(tf.V(i, x).ravel() - V @ psi0.ravel())) <= 1e-13
    # dense augmented exponential for each column
    X = np.zeros((len(cols) + 1, *psi0.shape), complex)
    for i, V in enumerate(Vs):
        A = np.block([[H0, np.zeros((n, n))], [V, H0]])
        z = sla.expm(-1j * A * t / HBAR_EV_FS) @ np.concatenate([psi0.ravel(), np.zeros(n)])
        X[0] = z[:n].reshape(psi0.shape)
        X[i + 1] = z[n:].reshape(psi0.shape)
    dP, dR, dA = observe_tl(X, psi0)
    # FD of dense propagation for the gamma column (and lambda, E_S1)
    h = 1e-6
    for i, V in enumerate(Vs):
        ys = []
        for s in (1, -1):
            psi = (sla.expm(-1j * (H0 + s * h * V) * t / HBAR_EV_FS) @ psi0.ravel()).reshape(psi0.shape)
            p, r, a = observe(psi, psi0)
            ys.append(np.concatenate([p, [r.real, abs(a) ** 2]]))
        fd = (ys[0] - ys[1]) / (2 * h)
        tl = np.concatenate([dP[:, i], [dR[i], dA[i]]])
        assert np.max(np.abs(fd - tl)) <= 1e-7 * max(1.0, np.max(np.abs(tl))), (start, i, fd, tl)


@pytest.mark.parametrize("start", list(g.STARTS))
def test_tl_propagator_matches_dense_block_exponential(start):
    from helios_ref.g6ext import propagate_tl_g
    f, params, theta, dH = g.family()
    el, vib = g.STARTS[start]
    psi0 = initial_state(f.model(f.theta_star), NB, el, vib)
    ig = params.index(g.GAMMA_LABEL)
    fm = FockMFG(f.model(f.theta_star), NB, gamma=0.0)
    tf = TangentG(fm, [dH[ig]])
    b = fm.spectral_bounds()
    r = propagate_tl_g(tf, psi0, 5.0, 1.0, b)
    H0 = _dense(f, 0.0)
    V = FockBasis(f.model(f.theta_star), NB).dH("W2", (g.CMODE, g.CMODE, 0, 1)).toarray()
    n = H0.shape[0]
    A = np.block([[H0, np.zeros((n, n))], [V, H0]])
    z = sla.expm(-1j * A * 5.0 / HBAR_EV_FS) @ np.concatenate([psi0.ravel(), np.zeros(n)])
    X = np.stack([z[:n].reshape(psi0.shape), z[n:].reshape(psi0.shape)])
    dP, dR, dA = observe_tl(X, psi0)
    assert np.max(np.abs(r["J_pops"][-1][:, 0] - dP[:, 0])) <= 1e-10
    assert abs(r["J_rerho"][-1][0] - dR[0]) <= 1e-10 and abs(r["J_auto"][-1][0] - dA[0]) <= 1e-10


def _Pi(nb):
    """Pi = sigma_z (x) parity(Q_c) (x) 1 on the fock.py basis."""
    par = np.diag((-1.0) ** np.arange(nb[g.CMODE]))
    mats = [np.diag([1.0, -1.0])] + [par if j == g.CMODE else np.eye(n) for j, n in enumerate(nb)]
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def test_pi_symmetry_of_H_and_starts():
    f, *_ = g.family()
    Pi = _Pi(NB)
    for gam in (0.0, 0.05):
        assert np.array_equal(Pi @ _dense(f, gam) @ Pi, _dense(f, -gam))        # Pi H(gamma) Pi = H(-gamma), exactly
    for start, expect in {"S2": True, "S1": True, "S2n1": True, "SUP": False, "S2coh": False}.items():
        el, vib = g.STARTS[start]
        p = initial_state(f.model(f.theta_star), NB, el, vib).ravel()
        is_eig = np.allclose(Pi @ p, p, atol=0) or np.allclose(Pi @ p, -p, atol=0)
        assert is_eig == expect, start


def test_bounds_union_rule_covers_intermediate_gamma():
    f, *_ = g.family()
    lo, hi = np.inf, -np.inf
    for gam in g.GAMMA_BOUNDS:
        w = np.linalg.eigvalsh(_dense(f, gam))
        lo, hi = min(lo, w[0]), max(hi, w[-1])
    for gam in np.linspace(-3e-2, 3e-2, 13):
        w = np.linalg.eigvalsh(_dense(f, gam))
        assert w[0] >= lo - 1e-12 and w[-1] <= hi + 1e-12
