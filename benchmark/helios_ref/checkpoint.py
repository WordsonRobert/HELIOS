"""Resumable checkpoints for long propagations (user requirement 2026-11-24; REGISTRATION.md R4
execution).

A propagator calls `ckpt.maybe_save(step, state)` at a step boundary where its state is complete, and
`ckpt.load()` at start. The state is saved atomically (temporary file + os.replace), at least every
`every_s` seconds (default 1800 s), so a kill or reboot loses at most that much work. A resumed run
continues from the saved state with the same arithmetic and reproduces an uninterrupted run bit for bit
(pytest: tests/gate/test_checkpoint.py).

Settings never change on resume: the checkpoint stores a fingerprint (job arguments, thread settings,
env, and a sha256 of every source file that affects the arithmetic), and `load` refuses a checkpoint
whose fingerprint differs from the current one.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
ARITH_SOURCES = ["helios_ref/cheb.py", "helios_ref/tangent.py", "helios_ref/grid_so.py", "helios_ref/expm_ind.py",
                 "helios_ref/fock.py", "helios_ref/model.py", "helios_ref/units.py", "helios_ref/sharc_lvc.py",
                 "helios_ref/checkpoint.py", "scripts/g4/common.py", "scripts/g4/runs.py",
                 "scripts/g2/common.py", "scripts/g3/common.py"]


class CheckpointMismatch(RuntimeError):
    pass


class SimulatedInterrupt(RuntimeError):
    """Raised by abort_after_step (tests and the one-off proof run only)."""


def source_hash(files=ARITH_SOURCES):
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update((BENCH / f).read_bytes())
    return h.hexdigest()


def thread_settings():
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


class Checkpoint:
    def __init__(self, path, fingerprint: dict, every_s=1800.0, every_steps=None, abort_after_step=None):
        self.path = Path(path)
        self.fingerprint = json.loads(json.dumps(fingerprint, sort_keys=True, default=str))
        self.every_s = float(every_s)
        self.every_steps = every_steps
        self.abort_after_step = abort_after_step
        self._last = time.time()
        self.saves = 0
        self.resumed = None                  # meta of the checkpoint resumed from, if any

    # ------------------------------------------------------------------ load
    def load(self):
        """Return the saved state dict (arrays + 'step'), or None if there is no checkpoint."""
        if not self.path.exists():
            return None
        with np.load(self.path, allow_pickle=False) as d:
            meta = json.loads(str(d["__meta__"]))
            if meta["fingerprint"] != self.fingerprint:
                diff = {k: (meta["fingerprint"].get(k), self.fingerprint.get(k))
                        for k in set(meta["fingerprint"]) | set(self.fingerprint)
                        if meta["fingerprint"].get(k) != self.fingerprint.get(k)}
                raise CheckpointMismatch(f"{self.path.name}: settings differ from the checkpoint: {diff}")
            # fresh C-contiguous copies (defensive: the uninterrupted code path always works on arrays
            # allocated by numpy itself, never on buffers read from a file)
            state = {k: np.array(d[k], copy=True, order="C") for k in d.files if k != "__meta__"}
        state["step"] = int(meta["step"])
        self.resumed = {"from_step": meta["step"], "checkpoint_saved_at": meta["saved_at"],
                        "resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "first_started_at": meta["first_started_at"],
                        "previous_resumes": meta.get("resumes", [])}
        self._history = meta.get("resumes", []) + [{k: self.resumed[k] for k in ("from_step", "checkpoint_saved_at",
                                                                               "resumed_at")}]
        self._first = meta["first_started_at"]
        return state

    # ------------------------------------------------------------------ save
    def due(self, step):
        if self.every_steps is not None:
            return step % self.every_steps == 0
        return time.time() - self._last >= self.every_s

    def maybe_save(self, step, state: dict):
        if self.due(step):
            self.save(step, state)
        if self.abort_after_step is not None and step >= self.abort_after_step:
            raise SimulatedInterrupt(f"abort after step {step}")

    def save(self, step, state: dict):
        meta = {"fingerprint": self.fingerprint, "step": int(step), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "first_started_at": getattr(self, "_first", None) or time.strftime("%Y-%m-%d %H:%M:%S"),
                "resumes": getattr(self, "_history", [])}
        self._first = meta["first_started_at"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez(tmp, __meta__=np.array(json.dumps(meta)), **{k: np.asarray(v) for k, v in state.items()})
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)
        self._last = time.time()
        self.saves += 1

    def summary(self):
        return {"path": str(self.path), "every_s": self.every_s, "every_steps": self.every_steps, "saves": self.saves,
                "resumes": getattr(self, "_history", []), "first_started_at": getattr(self, "_first", None)}

    def remove(self):
        if self.path.exists():
            self.path.unlink()
