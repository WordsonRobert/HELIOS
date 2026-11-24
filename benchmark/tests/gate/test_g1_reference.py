"""G1 regression tests: the reference propagator must move population, and must
agree with exact limits. Bars are those of REGISTRATION.md §G1 (R1)."""
import numpy as np
import pytest

from helios_ref.checks import FrozenDynamicsError, assert_not_frozen, max_population_change
from helios_ref.fock import FockBasis, propagate, propagate_eig, propagate_expm, q2_op, q_op
from helios_ref.grid_so import GridSO
from helios_ref.model import lvc_two_state
from helios_ref.old_code import OLD_PYC_DIR, run_old
from helios_ref.units import HBAR_EV_FS

T = np.round(np.arange(0, 401) * 0.5, 10)
M1 = lvc_two_state(0.116370886464, (0.0, 0.2), 0.0, 0.0, 0.1)
M2 = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1)


def pops(model, n, times=T, el=(0, 1), vib=None):
    fb = FockBasis(model, n)
    return fb.populations(propagate(fb.hamiltonian(), fb.initial_state(el, vib), times))


def test_hbar_from_si():
    assert HBAR_EV_FS == pytest.approx(0.6582119569, rel=1e-9)


def test_single_mode_operators_exact_elements():
    n = 12
    q, q2 = q_op(n).toarray(), q2_op(n).toarray()
    # exact Q^2 equals (truncated Q)^2 everywhere except the last diagonal element
    diff = q2 - q @ q
    diff[-1, -1] = 0
    assert np.max(np.abs(diff)) < 1e-14
    assert q2[-1, -1] == pytest.approx(n - 0.5)


@pytest.mark.parametrize("model", [M1, M2], ids=["M1", "M2"])
def test_regression_population_transfer(model):
    """Any future freeze fails CI: coupled models must transfer >= 1 % from |S2,0>."""
    p = pops(model, 48)
    assert p[:, 0].max() >= 0.01
    assert_not_frozen(p, has_coupling=True, label="reference")


def test_freeze_detector_trips_on_frozen_trajectory():
    frozen = np.tile([0.0, 1.0], (50, 1))
    with pytest.raises(FrozenDynamicsError):
        assert_not_frozen(frozen, has_coupling=True)


def test_lambda_zero_no_transfer():
    M0 = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.0)
    assert max_population_change(pops(M0, 32)) <= 1e-12


def test_constant_coupling_rabi_closed_form():
    D, eps = 0.05, 0.2
    MR = lvc_two_state(0.1, (0.0, 0.2), 0.0, 0.0, 0.0, W0_offdiag=D)
    Om = np.sqrt(eps ** 2 + 4 * D ** 2)
    cf = 4 * D ** 2 / Om ** 2 * np.sin(Om * T / (2 * HBAR_EV_FS)) ** 2
    assert np.max(np.abs(pops(MR, 8)[:, 0] - cf)) <= 1e-10


def test_hermitian_norm_time_reversal():
    fb = FockBasis(M2, 32)
    H = fb.hamiltonian()
    assert abs(H - H.conj().T).max() <= 1e-14
    p0 = fb.initial_state((0, 1))
    psi = propagate(H, p0, T)
    assert np.max(np.abs(np.sum(np.abs(psi) ** 2, 1) - 1)) <= 1e-10
    assert np.linalg.norm(propagate(-H, psi[-1], T)[-1] - p0) <= 1e-10
    assert np.max(np.abs(fb.populations(propagate(-H, p0, T)) - fb.populations(psi))) <= 1e-12


def test_eig_matches_expm_multiply():
    fb = FockBasis(M2, 24)
    H, p0 = fb.hamiltonian(), fb.initial_state((0, 1))
    assert np.max(np.abs(propagate_eig(H, p0, T) - propagate_expm(H, p0, T))) <= 1e-10


def test_split_operator_agrees_with_reference_coarse():
    t = np.round(np.arange(0, 101) * 0.5, 10)
    ref = pops(M2, 48, t)
    g = GridSO(M2, 128, 10.0)
    ts, p = g.propagate(g.gaussian_state((0, 1)), 50.0, 0.01, 50)
    assert np.max(np.abs(p - ref)) <= 1e-5


def test_three_mode_model_transfers_and_converges():
    M3 = lvc_two_state([0.08, 0.13, 0.11], (0.0, 0.4), [-0.05, 0.05, 0.0], [0.10, -0.10, 0.0], [0.0, 0.0, 0.15])
    t = np.round(np.arange(0, 41) * 0.5, 10)
    a, b = pops(M3, 18, t), pops(M3, 22, t)   # sizes from the measured G1.2 table
    assert b[:, 0].max() >= 0.01
    assert np.max(np.abs(a - b)) <= 1e-4


@pytest.mark.skipif(not (OLD_PYC_DIR / "core" / "propagator.pyc").exists(), reason="evidence bytecode absent")
def test_old_electronic_only_path_is_frozen_on_M1():
    """Documents the G1 root cause: the old fixed-geometry propagator at its default
    Q = 0 cannot move population, while the reference on the same H does."""
    old = run_old("propagator", theta=[0.0, 0.2, 0, 0, 0, 0, 0.1, 0.0], psi0_re=[0.0, 1.0], t_end=200.0, dt=0.5)
    assert max_population_change(old["pops"]) <= 1e-12
    assert old["defaults"][2:] == ["0.0", "0.0", "0.0"]
    assert pops(M1, 48)[:, 0].max() >= 0.01
