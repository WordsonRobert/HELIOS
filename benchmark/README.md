# benchmark/ — HELIOS correctness gate and benchmark work

All rigorous gate and benchmark work for HELIOS lives here.

| Path | Purpose |
|---|---|
| `REGISTRATION.md` | Pre-registered acceptance bars, committed before any scoring code |
| `GATE_REPORT.md` | One section per gate: verdict, numbers, tolerance, citations, evidence |
| `helios_ref/` | Fresh, tested reference code: units, model, Fock propagator, split-operator, FIM |
| `scripts/` | Gate scripts. Each writes a manifest JSON and a log |
| `manifest/` | Every reported number, written by a script |
| `logs/`, `figures/` | Run logs (`python -u ... \| tee`) and plots |
| `tests/gate/` | pytest regression tests (`pytest benchmark/tests`) |
| `evidence/` | Read-only copies of the orphan `.pyc` modules and their disassembly |

Bulky outputs, if any, go to `/media/wordson22/Expansion/projects2/benchmark_data/`
(the root fs is nearly full). Run Python with `PYTHONDONTWRITEBYTECODE=1`, so the
original `core/__pycache__` evidence is never overwritten.
