"""Environment provenance (REGISTRATION.md R3b, user-approved 2026-11-24).

Every gate run and test uses the helios conda env. Every manifest written from R3b on
carries an "env" record (sys.executable, Python, numpy, scipy versions, sys.prefix) and a
"git_commit". A scorer loads manifests only through `load_manifest`, which refuses a
manifest that lacks the record or was made under a different env. Manifests written
before R3b carry no env record; they are accepted only if their exact bytes (sha256) are
listed in manifest/pre_R3b_env_unrecorded.json, and are then flagged
"env provenance unrecorded (pre-R3b)".
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
HELIOS_PREFIX = "/home/wordson22/miniconda3/envs/helios"
PARAM_PREFIX = "/home/param_user/wordson/env"      # R5a: the helios env on PARAM Rudra (same pins)
PREFIXES = (HELIOS_PREFIX, PARAM_PREFIX)
EXPECTED = {"python": "3.11.15", "numpy": "1.26.4", "scipy": "1.17.1", "prefix": HELIOS_PREFIX}
PRE_LIST = BENCH / "manifest" / "pre_R3b_env_unrecorded.json"


class EnvError(RuntimeError):
    pass


def current_env() -> dict:
    import numpy
    import scipy
    return {"sys_executable": sys.executable, "python": sys.version.split()[0],
            "numpy": numpy.__version__, "scipy": scipy.__version__, "prefix": sys.prefix}


def env_mismatch(env: dict) -> list[str]:
    bad = [f"{k}: {env.get(k)!r} != {v!r}" for k, v in EXPECTED.items() if k != "prefix" and env.get(k) != v]
    if env.get("prefix") not in PREFIXES:
        bad.append(f"prefix: {env.get('prefix')!r} not in {PREFIXES!r}")
    return bad


def require_helios():
    """Call at the top of every gate run script and scorer: refuse to run outside helios."""
    bad = env_mismatch(current_env())
    if bad:
        raise SystemExit("R3b: gate runs must use the helios env "
                         f"({HELIOS_PREFIX}/bin/python). Mismatch: " + "; ".join(bad))


ARCHIVE_COMMIT = BENCH / "GIT_COMMIT"          # R5a: a `git archive` tree (PARAM Rudra) has no .git
ARCHIVE_SUMS = BENCH / "CODE_SHA256SUMS"      # sha256 of every archived code file, written with GIT_COMMIT


def _in_git() -> bool:
    try:                                       # PARAM Rudra compute nodes have no git executable
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=BENCH, capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return r.returncode == 0 and Path(r.stdout.strip()).resolve() == BENCH.parent.resolve()


def git_commit() -> str:
    if not _in_git() and ARCHIVE_COMMIT.exists():
        return ARCHIVE_COMMIT.read_text().strip()
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH, capture_output=True,
                          text=True).stdout.strip()


def _archive_clean() -> bool:
    """Every file listed in CODE_SHA256SUMS still has its archived sha256."""
    for line in ARCHIVE_SUMS.read_text().splitlines():
        h, rel = line.split(None, 1)
        f = BENCH / rel.strip()
        if not f.exists() or _sha(f) != h:
            return False
    return True


def worktree_clean() -> bool:
    """True if tracked CODE under benchmark/ matches HEAD (untracked files ignored). Outputs that change
    while runs are going (logs/, manifest/, figures/, GATE_REPORT.md) are not code and are excluded;
    before 2026-11-24 15:30 they were included, so a live, tracked log made this False. In a `git archive`
    tree (R5a, PARAM Rudra) it is the check of CODE_SHA256SUMS instead."""
    if not _in_git() and ARCHIVE_SUMS.exists():
        return _archive_clean()
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!logs", ":!manifest",
                        ":!figures", ":!GATE_REPORT.md"], cwd=BENCH, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


def record() -> dict:
    """{"env": ..., "git_commit": ..., "git_worktree_clean": ...} to merge into a manifest."""
    return {"env": current_env(), "git_commit": git_commit(), "git_worktree_clean": worktree_clean()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_manifest(path, required=True):
    """Load a manifest for scoring. Returns (dict, provenance_label) or (None, None) if absent
    and not required. Raises EnvError on a missing/foreign env record."""
    p = Path(path)
    if not p.is_absolute():
        p = BENCH / "manifest" / p
    if not p.exists():
        if required:
            raise FileNotFoundError(p)
        return None, None
    d = json.loads(p.read_text())
    if "env" in d:
        bad = env_mismatch(d["env"])
        if bad:
            raise EnvError(f"{p.name} was made under a different env: " + "; ".join(bad))
        if not d.get("git_commit"):
            raise EnvError(f"{p.name} has no git_commit")
        return d, "helios env recorded"
    pre = json.loads(PRE_LIST.read_text())["manifests"] if PRE_LIST.exists() else {}
    if pre.get(p.name, {}).get("sha256") == _sha(p):
        return d, "env provenance unrecorded (pre-R3b)"
    raise EnvError(f"{p.name} has no env record and is not a listed pre-R3b manifest")
