"""G5 set-up (REGISTRATION.md R5): the direction file regenerates byte-identically from the registered seeds,
its sha256 is the one registered, and the registered direction rule holds."""
import json
import re
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH / "scripts" / "g5"))
import g5common as g  # noqa: E402


def test_directions_regenerate_byte_identically(tmp_path):
    p = tmp_path / "regen.npz"
    sha = g.write_npz_deterministic(p, g.directions())
    assert p.read_bytes() == g.DIR_FILE.read_bytes()
    assert sha == json.loads(g.SETUP_FILE.read_text())["directions_sha256"]


def test_directions_sha_is_the_registered_one():
    reg = (BENCH / "REGISTRATION.md").read_text()
    m = re.search(r"g5_directions\.npz sha256 `([0-9a-f]{64})`", reg)
    assert m, "R5 must state the directions sha256"
    assert g.sha256_file(g.DIR_FILE) == m.group(1)


def test_direction_rule():
    D = g.load_directions()
    th = g.fam().theta_star
    assert np.array_equal(D["theta_star"], th)
    assert np.array_equal(D["s"], np.abs(th))                      # no G4P parameter is 0
    assert D["u"].shape == (8, 200, 9)
    assert np.allclose(np.linalg.norm(D["u"], axis=2), 1.0, atol=1e-14)
    for k, eps in enumerate(g.SCALES):
        rng = np.random.default_rng(20261120 + k)
        gg = rng.standard_normal((200, 9))
        assert np.array_equal(D["u"][k], gg / np.linalg.norm(gg, axis=1, keepdims=True))
        assert np.array_equal(D["dtheta"][k], eps * D["s"] * D["u"][k])


def test_I_star_sha():
    I = g.I_star()
    assert I.shape == (9, 9)


def test_scale_stats_on_exact_data():
    import g5_score as sc
    F = np.linspace(1, 2, 200)
    st = sc.scale_stats(F, F)
    assert st["spearman_rho"] == 1.0 and st["median_ratio"] == 1.0
    assert np.allclose(st["rho_ci95"], [1.0, 1.0], rtol=0, atol=1e-15)
    assert sc.scored_pass(st)[1]
