"""The scaffold must import, the registry must refuse un-sourced models, and the
Fisher math must satisfy its definitions."""
import numpy as np
import pytest

from helios import fisher
from helios.models import REGISTRY, load


def test_registry_refuses_untranscribed_models():
    todo = [k for k, e in REGISTRY.items() if e.status == "todo"]
    assert todo
    with pytest.raises(RuntimeError):
        load(todo[0])


def test_gate_validated_pyrazine_models_load():
    for k in ("pyrazine_4mode_wmc1996", "pyrazine_3mode_sd1988"):
        m = load(k)
        assert m.n_states == 2


def test_fim_definition_and_frhm_quadratic_form():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(50, 4))
    I = fisher.fim_from_jacobian(J, 0.1)
    assert np.allclose(I, J.T @ J / 0.01)
    d = rng.normal(size=4)
    assert fisher.frhm(d, I) == pytest.approx(np.linalg.norm(J @ d) / 0.1)


def test_ds_information_is_schur_complement():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6)); I = A @ A.T
    S = fisher.ds_information(I, [0, 1])
    full_inv = np.linalg.inv(I)[:2, :2]
    assert np.allclose(np.linalg.inv(S), full_inv)


@pytest.mark.parametrize("call", [
    lambda: __import__("helios.atlas", fromlist=["run_cell"]).run_cell(None, basis={}, dt_fs=0.1),
    lambda: __import__("helios.inversion", fromlist=["invert"]).invert(
        "adam", model_key="x", data=None, prior_box=None, budget={}, seed=0),
    lambda: __import__("helios.design", fromlist=["rank_candidates"]).rank_candidates("x", [], []),
])
def test_unstarted_phases_are_explicit_stubs(call):
    with pytest.raises(NotImplementedError):
        call()
