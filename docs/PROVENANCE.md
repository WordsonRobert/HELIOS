# Provenance

* `benchmark/` is a **verbatim snapshot** of `~/projects/HELIOS/benchmark` (branch
  `gate/correctness`) refreshed with `tools/sync_gate.sh` (last: after G4 finished, 2026-11-29). Files are byte-identical to what produced
  the verdicts; that is why they still contain machine-specific absolute paths
  (`/home/wordson22/...`, `/media/wordson22/Expansion/...`). Do not "clean" them in place —
  parametrise in new code instead (`$HELIOS_DATA`).
* Refresh the snapshot with `tools/sync_gate.sh` after each gate closes.
* **Pre-registration evidence lives in git history.** In the working repo every REGISTRATION
  amendment was committed before its scoring run. That history is NOT in this snapshot. To keep it,
  either push the working repo's `gate/correctness` branch as well, or graft it in:
  `git subtree add --prefix=benchmark <path-to-working-repo> gate/correctness` (in a fresh clone).
* Environment: gate runs after R3b used the `helios` conda env (Python 3.11.15, numpy 1.26.4,
  scipy 1.17.1); the test suite refuses any other env (`benchmark/tests/conftest.py`). Runs before
  R3b have unrecorded env provenance (`manifest/pre_R3b_env_unrecorded.json`).
* Not redistributed (copyright / size): paper PDFs, the Plasser 2019 ESI zip, large wavefunction
  outputs. They live under `$HELIOS_DATA` (originally `/media/wordson22/Expansion/projects2/benchmark_data`).
* Literature parameter tables used by the gate are transcriptions with page/table references:
  `benchmark/literature/*.json`.
* `theory/` merges two Lean projects: the working copy's `benchmark/theory/` (library `HeliosTheory`)
  and the original `frhm_LEAN/` (library `HeliosLean`, source unchanged since the G7 audit). Both
  use toolchain `leanprover/lean4:v4.31.0-rc1` and the same Mathlib revision (identical
  `lake-manifest.json` entries). The repo owns `theory/lakefile.lean`; `sync_gate.sh` refreshes the sources.
* The Phase 2–4 scaffolding (helios/, experiments/, tests/, pyproject.toml) was moved off `main` to the branch
  `scaffold-phase2-4` on 2026-11-29; nothing in it produced a scored result.
