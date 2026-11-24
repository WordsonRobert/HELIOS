"""HELIOS library: phases 2-4 of the benchmark (atlas, inversion, design).

Status legend used in every docstring:
  [VALIDATED]   checked against the Phase-1 gate reference (benchmark/helios_ref) by a test in tests/
  [PROTOTYPE]   runs, has a test, but no registered gate has scored it yet
  [STUB]        interface only; raises NotImplementedError

Phase 1 (the correctness gate) lives in benchmark/ and is NOT a dependency-free
package: it is kept byte-identical to the registered runs for provenance.
"""
from ._ref import helios_ref  # noqa: F401  (re-export the gate reference package)

__version__ = "0.1.0.dev0"
