"""Checkpoint/resume (user requirement 2026-11-24): an interrupted-then-resumed run reproduces an
uninterrupted run bit for bit, for every propagator used by G4. Interrupts are simulated at a save
step and between saves (so some steps are redone). A changed setting refuses to resume."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("g4_common", BENCH / "scripts" / "g4" / "common.py")
g4 = sys.modules["g4_common"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g4)

from helios_ref.checkpoint import Checkpoint, CheckpointMismatch, SimulatedInterrupt  # noqa: E402
from helios_ref.cheb import propagate_segments  # noqa: E402
from helios_ref.expm_ind import populations_expm  # noqa: E402
from helios_ref.grid_so import GridSO  # noqa: E402
from helios_ref.tangent import propagate_tl  # noqa: E402

FP = {"job": "test", "x": 1}


def _interrupted(tmp_path, run, every, abort):
    """Run until a simulated interrupt after step `abort`, then resume to the end."""
    path = tmp_path / "ck.npz"
    with pytest.raises(SimulatedInterrupt):
        run(Checkpoint(path, FP, every_steps=every, abort_after_step=abort))
    ck = Checkpoint(path, FP, every_steps=every)
    out = run(ck)
    assert ck.resumed is not None
    return out


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, dict):
            assert x == y
        elif isinstance(x, list):
            assert all(np.array_equal(u, v) for u, v in zip(x, y))
        else:
            assert np.array_equal(np.asarray(x), np.asarray(y))


def test_tl_resume_bit_for_bit(tmp_path):
    f = g4.g4p()
    fmf, tf = g4.tangent_for(f, (4, 4, 3, 3))
    b = fmf.spectral_bounds()
    run = lambda ck: propagate_tl(tf, f.init_state, 12.0, 0.5, 1.0, b, ckpt=ck)[:3]
    ref = run(None)
    _same(ref, _interrupted(tmp_path, run, 3, 6))
    (tmp_path / "ck.npz").unlink()
    _same(ref, _interrupted(tmp_path, run, 3, 7))


def test_chebyshev_segments_resume_bit_for_bit(tmp_path):
    f = g4.g4s()
    fmf, _ = g4.tangent_for(f, (5, 5, 4))
    b = fmf.spectral_bounds()
    segs = [(5.0, 0.5), (12.0, 1.0)]
    run = lambda ck: propagate_segments(fmf, fmf.initial_state(f.init_state), segs, bounds=b, ckpt=ck)[:4]
    ref = run(None)
    _same(ref, _interrupted(tmp_path, run, 4, 8))      # resume inside segment 1
    (tmp_path / "ck.npz").unlink()
    _same(ref, _interrupted(tmp_path, run, 4, 13))     # resume inside segment 2, steps redone


def test_split_operator_resume_bit_for_bit(tmp_path):
    f = g4.g4s()
    m = f.model(f.theta_star)
    segs = [(3.0, 0.05, 10), (6.0, 0.1, 5)]

    def run(ck):
        g = GridSO(m, [16, 16, 12], box=[(-8, 8), (-8, 8), (-7, 7)], lean=True)
        psi0 = g.gaussian_state(np.eye(4)[f.init_state])
        tt, pops, edge, psi = g.propagate_lean(psi0, segs, ckpt=ck)
        return [tt, pops, edge, psi, g.edge_by_end, g.marginal_max]
    ref = run(None)
    _same(ref, _interrupted(tmp_path, run, 2, 4))      # inside segment 1
    (tmp_path / "ck.npz").unlink()
    _same(ref, _interrupted(tmp_path, run, 2, 7))      # inside segment 2, outputs redone


def test_expm_resume_bit_for_bit(tmp_path):
    f = g4.g4s()
    m = f.model(f.theta_star)
    run = lambda ck: populations_expm(m, (5, 5, 4), f.init_state, 1.0, 10, ckpt=ck)[0]
    ref = run(None)
    _same([ref], [_interrupted(tmp_path, run, 3, 5)])


def test_changed_settings_refuse_resume(tmp_path):
    path = tmp_path / "ck.npz"
    Checkpoint(path, FP).save(3, {"psi": np.zeros(4)})
    with pytest.raises(CheckpointMismatch):
        Checkpoint(path, {**FP, "x": 2}).load()
    assert Checkpoint(path, FP).load()["step"] == 3


def test_expm_multiply_is_deterministic_within_a_process():
    """expm_multiply's onenormest uses numpy's global RNG; expm_ind reseeds it before every call."""
    f = g4.g4s()
    m = f.model(f.theta_star)
    np.random.seed(None)
    runs = [populations_expm(m, (5, 5, 4), f.init_state, 1.0, 8)[0] for _ in range(4)]
    assert all(np.array_equal(runs[0], r) for r in runs[1:])
