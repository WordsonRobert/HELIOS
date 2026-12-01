"""G2 pre-propagation checks (REGISTRATION.md R2): the SHARC LVC reader, the
matrix-free Fock H*psi, the Chebyshev propagator and the lean split-operator path."""
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.constants as sc

from helios_ref import sharc_lvc
from helios_ref.cheb import Chebyshev, FockMF, propagate_segments
from helios_ref.fock import FockBasis, propagate_eig
from helios_ref.grid_so import GridSO
from helios_ref.model import lvc_two_state

DATA_ROOT = Path(os.environ.get("HELIOS_DATA", "/media/wordson22/Expansion/projects2/benchmark_data"))   # override: env HELIOS_DATA
ZIP4 = DATA_ROOT / "literature/plasser2019/esi_zip/ResearchData/Fig4"
TPL = ZIP4 / "Params_MR-CISD/LVC.template"
needs_esi = pytest.mark.skipif(not TPL.exists(), reason="ESI zip not present")
EH = sc.physical_constants["Hartree energy in eV"][0]
CM_EV = sc.h * sc.c / sc.e * 100.0


@pytest.fixture(scope="module")
def so2():
    return sharc_lvc.read(TPL).to_model(EH)


@needs_esi
def test_sharc_reader_structure(so2):
    t = sharc_lvc.read(TPL)
    assert t.states == [4, 0, 3] and t.nmstates == 13 and t.vib_modes() == [7, 8, 9]
    assert t.state_list[4] == (3, 1, -1.0) and t.state_list[7] == (3, 1, 0.0) and t.state_list[12] == (3, 3, 1.0)
    assert so2.n_states == 13 and so2.n_modes == 3 and so2.is_real
    np.testing.assert_allclose(so2.omega / CM_EV, [518.75, 1165.17, 1405.24], atol=1e-3)
    # Table S2 values (eV) to printed precision (+ constant-choice slack, see manifest/g2_esi_diff.json)
    assert abs(so2.W0[1, 1].real - 4.226686) < 5e-6
    assert abs(so2.W1[2, 1, 2].real - (-0.151271)) < 5e-6           # lambda b2 1B1/1A2
    assert abs(so2.W1[0, 0, 0].real - (-0.017641)) < 5e-6           # kappa 1a1 of 1A1
    for ms in range(3):                                              # triplet kappa on every M_s
        g = 4 + 3 * ms
        assert abs(so2.W1[1, g, g].real - 0.189128) < 5e-6
        assert abs(so2.W1[2, g, g + 2].real - (-0.099622)) < 5e-6    # 3B1/3A2 lambda per M_s block
    assert np.all(so2.W1[:, :4, 4:] == 0)                            # no singlet-triplet vibronic terms


@needs_esi
def test_matrix_free_H_equals_sparse(so2):
    nb = [5, 6, 4]
    H = FockBasis(so2, nb).hamiltonian()
    mf = FockMF(so2, nb)
    rng = np.random.default_rng(1)
    psi = rng.standard_normal(mf.dim) + 1j * rng.standard_normal(mf.dim)
    a = mf.H(psi.reshape(mf.shape)).ravel()
    b = H @ psi
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(b))


@needs_esi
def test_chebyshev_equals_eig(so2):
    nb = [5, 6, 4]
    H = FockBasis(so2, nb).hamiltonian()
    mf = FockMF(so2, nb)
    psi0 = mf.initial_state(1)
    times = np.arange(0, 50.0 + 1e-9, 0.5)
    ref = propagate_eig(H, psi0.ravel(), times)
    E = np.linalg.eigvalsh(H.toarray())
    lo, hi = mf.spectral_bounds()
    assert lo < E[0] and hi > E[-1]
    tt, pops, topw, psi, info = propagate_segments(mf, psi0, [(50.0, 0.5)], bounds=(lo, hi))
    np.testing.assert_allclose(tt, times, atol=1e-12)
    assert np.max(np.abs(psi.ravel() - ref[-1])) <= 1e-10
    ref_p = np.abs(ref.reshape(len(times), 13, -1)) ** 2
    assert np.max(np.abs(pops - ref_p.sum(-1))) <= 1e-10
    # large step (many terms) agrees too
    P = Chebyshev(mf.H, lo, hi, 25.0)
    out = P.step(P.step(psi0))
    assert np.max(np.abs(out.ravel() - ref[-1])) <= 1e-10


def test_chebyshev_two_state_vs_eig():
    m = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1)
    mf = FockMF(m, 30)
    H = FockBasis(m, 30).hamiltonian()
    psi0 = mf.initial_state(1)
    ref = propagate_eig(H, psi0.ravel(), np.array([0.0, 37.3]))
    lo, hi = mf.spectral_bounds()
    out = Chebyshev(mf.H, lo, hi, 37.3).step(psi0)
    assert np.max(np.abs(out.ravel() - ref[-1])) <= 1e-10


def test_lean_split_operator_equals_original():
    m = lvc_two_state([0.1, 0.13], (0.0, 0.2), [-0.1, 0.05], [0.1, -0.05], [0.1, 0.0])
    g = GridSO(m, [32, 32], qmax=7.0)
    psi0 = g.gaussian_state([0, 1])
    t1, p1 = g.propagate(psi0, 20.0, 0.05, 10)
    for lean in (False, True):
        g2 = GridSO(m, [32, 32], box=[(-7.0, 7.0), (-7.0, 7.0)], lean=lean)
        t2, p2, edge, _ = g2.propagate_lean(g.gaussian_state([0, 1]), [(20.0, 0.05, 10)])
        np.testing.assert_allclose(t1, t2, atol=1e-12)
        assert np.max(np.abs(p1 - p2)) <= 1e-12


def test_lean_split_operator_edge_monitor():
    """The edge-norm monitor is ~0 for a centred Gaussian and ~0.5 for one centred on the box edge."""
    m = lvc_two_state(0.1, (0.0, 0.2), 0.0, 0.0, 0.0)
    g = GridSO(m, 64, box=[(-8.0, 8.0)])
    _, _, e0, _ = g.propagate_lean(g.gaussian_state([0, 1]), [(0.1, 0.1, 1)])
    g = GridSO(m, 64, box=[(-8.0, 8.0)])
    _, _, e1, _ = g.propagate_lean(g.gaussian_state([0, 1], [("coherent", -8.0)]), [(0.1, 0.1, 1)])
    assert e0 < 1e-12 and e1 > 0.3


def test_lean_split_operator_segments_and_box():
    """Two segments with different dt and an off-centre box reproduce a single-dt run
    to the expected Strang error, and a shifted box gives the same physics."""
    m = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1)
    gA = GridSO(m, 64, box=[(-8.0, 8.0)])
    gB = GridSO(m, 64, box=[(-7.0, 9.0)])
    tA, pA, _, _ = gA.propagate_lean(gA.gaussian_state([0, 1]), [(10.0, 0.01, 50), (20.0, 0.02, 25)])
    tB, pB, _, _ = gB.propagate_lean(gB.gaussian_state([0, 1]), [(10.0, 0.01, 50), (20.0, 0.02, 25)])
    np.testing.assert_allclose(tA, np.arange(0, 20.0 + 1e-9, 0.5), atol=1e-12)
    assert np.max(np.abs(pA - pB)) < 1e-8
    mf = FockMF(m, 40)
    lo, hi = mf.spectral_bounds()
    _, pF, _, _, _ = propagate_segments(mf, mf.initial_state(1), [(20.0, 0.5)], bounds=(lo, hi))
    assert np.max(np.abs(pA - pF)) < 1e-4


@needs_esi
def test_lean_chunked_W_equals_W_at_for_13_states(so2):
    """Chunked W(Q) construction (lean=True) gives the same dynamics as the full-grid
    W_at path on the 13-state SO2 model (coarse grid, 2 fs; a code check, not physics)."""
    box = [(-6.0, 12.0), (-12.0, 6.0), (-9.0, 9.0)]
    gA = GridSO(so2, [8, 10, 6], box=box)
    gB = GridSO(so2, [8, 10, 6], box=box, lean=True)
    psi0 = gA.gaussian_state(np.eye(13)[1])
    tA, pA, _, _ = gA.propagate_lean(psi0, [(2.0, 0.05, 4)])
    tB, pB, _, _ = gB.propagate_lean(psi0, [(2.0, 0.05, 4)])
    assert np.max(np.abs(pA - pB)) <= 1e-12
