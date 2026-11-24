"""G3 pre-propagation checks (REGISTRATION.md R3): the model definitions equal the
transcribed literature tables, and the reference propagators agree on a small
truncation of the G3b model (a code check, not physics)."""
import json
import sys
from pathlib import Path

import numpy as np

from helios_ref.cheb import FockMF, propagate_segments
from helios_ref.fock import FockBasis, propagate_eig

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH / "scripts/g3"))
import common as g3  # noqa: E402

LIT = json.loads((BENCH / "literature/pyrazine_g3_tables.json").read_text())


def test_g3a_equals_worth1996_table1():
    t, m = LIT["G3a"], g3.load_model("G3a")
    rows = [t["rows"]["nu" + s] for s in ("10a", "6a", "1", "9a")]
    np.testing.assert_array_equal(m.omega, [r["omega"] for r in rows])
    np.testing.assert_array_equal(m.W1[:, 0, 0].real, [r["kappa1"] or 0.0 for r in rows])
    np.testing.assert_array_equal(m.W1[:, 1, 1].real, [r["kappa2"] or 0.0 for r in rows])
    np.testing.assert_array_equal(m.W1[:, 0, 1].real, [t["lambda"], 0, 0, 0])
    np.testing.assert_array_equal(np.diag(m.W0).real, [-t["Delta"], t["Delta"]])
    assert m.W0[0, 1] == 0 and np.all(m.W2 == 0) and m.is_real


def test_g3b_equals_schneider1988_table1():
    t, m = LIT["G3b"], g3.load_model("G3b")
    r = t["rows"]
    np.testing.assert_array_equal(m.omega, [r["nu10a"]["omega"], r["nu1"]["omega"], r["nu6a"]["omega"]])
    np.testing.assert_array_equal(m.W1[:, 0, 0].real, [0, r["nu1"]["kappa1"], r["nu6a"]["kappa1"]])
    np.testing.assert_array_equal(m.W1[:, 1, 1].real, [0, r["nu1"]["kappa2"], r["nu6a"]["kappa2"]])
    np.testing.assert_array_equal(m.W1[:, 0, 1].real, [r["nu10a"]["lambda"], 0, 0])
    np.testing.assert_array_equal(np.diag(m.W0).real, [t["E"]["S1_1B3u"], t["E"]["S2_1B2u"]])
    assert abs(t["E"]["S2_1B2u"] - t["E"]["S1_1B3u"] - t["E"]["E2_minus_E1"]) < 1e-12


def test_g3_chebyshev_equals_eig_small_basis():
    m = g3.load_model("G3b")
    nb = [6, 5, 7]
    H = FockBasis(m, nb).hamiltonian()
    mf = FockMF(m, nb)
    psi0 = mf.initial_state(g3.S2)
    times = np.arange(0, 40.0 + 1e-9, 0.5)
    ref = propagate_eig(H, psi0.ravel(), times)
    tt, pops, _, _, _ = propagate_segments(mf, psi0, [(40.0, 0.5)], bounds=mf.spectral_bounds())
    ref_p = (np.abs(ref.reshape(len(times), 2, -1)) ** 2).sum(-1)
    assert np.max(np.abs(pops - ref_p)) <= 1e-10
    assert pops[0, g3.S2] == 1.0


def test_lowmem_split_operator_equals_lean():
    """propagate_lowmem reproduces propagate_lean (same scheme, fewer full-grid arrays),
    with two segments and output on a coarser grid, on the G3a model (4 modes, coarse grid)."""
    from helios_ref.grid_so import GridSO
    m = g3.load_model("G3a")
    box = [(-11.0, 11.0), (-11.0, 11.0), (-10.0, 8.0), (-9.0, 7.0)]
    npts = [12, 14, 10, 8]
    gA = GridSO(m, npts, box=box, lean=True)
    gB = GridSO(m, npts, box=box, lowmem=True)
    assert not hasattr(gB, "T")
    psi0 = gA.gaussian_state(np.eye(2)[g3.S2])
    seg = [(1.0, 0.1, 2), (2.0, 0.05, 4)]
    tA, pA, eA, fA = gA.propagate_lean(psi0, seg)
    tB, pB, eB, fB = gB.propagate_lowmem(psi0, seg)
    np.testing.assert_allclose(tA, tB, atol=1e-12)
    assert np.max(np.abs(pA - pB)) <= 1e-12
    assert np.max(np.abs(fA - fB)) <= 1e-12
    assert abs(eA - eB) <= 1e-12 * max(eA, 1e-300) + 1e-15
    assert gA.edge_by_end.keys() == gB.edge_by_end.keys()
    for k in gA.edge_by_end:
        assert abs(gA.edge_by_end[k] - gB.edge_by_end[k]) <= 1e-12
