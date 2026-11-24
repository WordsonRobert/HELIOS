"""R3b environment rule: scorers refuse manifests without the helios env record."""
import json

import pytest

from helios_ref.provenance import BENCH, PRE_LIST, EnvError, current_env, env_mismatch, load_manifest, record


def test_suite_runs_in_helios_env():
    assert env_mismatch(current_env()) == []


def test_record_has_required_fields():
    r = record()
    assert set(r["env"]) >= {"sys_executable", "python", "numpy", "scipy", "prefix"}
    assert len(r["git_commit"]) == 40


def test_helios_manifest_accepted(tmp_path):
    p = tmp_path / "probe.json"
    p.write_text(json.dumps({"x": 1, **record()}))
    assert load_manifest(p)[1] == "helios env recorded"


@pytest.mark.parametrize("field,value", [("numpy", "2.4.6"), ("python", "3.13.11"),
                                         ("prefix", "/home/wordson22/miniconda3")])
def test_foreign_env_refused(tmp_path, field, value):
    r = record()
    r["env"][field] = value
    p = tmp_path / "probe.json"
    p.write_text(json.dumps({"x": 1, **r}))
    with pytest.raises(EnvError):
        load_manifest(p)


def test_missing_env_refused(tmp_path):
    p = tmp_path / "probe.json"
    p.write_text(json.dumps({"x": 1, "git_commit": "0" * 40}))
    with pytest.raises(EnvError):
        load_manifest(p)


def test_pre_r3b_manifest_accepted_only_unchanged(tmp_path):
    names = json.loads(PRE_LIST.read_text())["manifests"]
    name = "g3_G3a_fock_L1.json"
    assert name in names
    assert load_manifest(BENCH / "manifest" / name)[1] == "env provenance unrecorded (pre-R3b)"
    p = tmp_path / name                                   # same name, altered bytes
    p.write_text((BENCH / "manifest" / name).read_text() + " ")
    with pytest.raises(EnvError):
        load_manifest(p)
