# Audit of the pre-gate HELIOS code (May–July 2026)

The original working directory (`~/projects/HELIOS`, not included here) contained ab initio
inputs/outputs (ORCA, PySCF, VCHAM), an SGD training stack and the first FRHM study. A 2026-11-20
audit and the Phase-1 gate found:

1. **Frozen dynamics.** `logs/training_all.log` showed final populations equal to initial ones for
   every molecule. Root cause (G1): `core/propagator.py` built a single 2×2 H at fixed Q = 0.
   The source files were lost; only `.pyc` survived (kept in `benchmark/evidence/`).
2. **Frozen-nuclei Fisher.** `core/fisher.py` averaged a fixed-geometry electronic propagation over
   20 sampled geometries — not vibronic dynamics. All results from it are unverified.
3. **FRHM Table 1 (ρ = 0.435)** came from a moving 3D split-operator (not frozen), but on an ab initio
   pyrazine Hamiltonian whose S2 population stays ≈ 0.98 at 200 fs (real pyrazine decays in ~20 fs).
4. **Pyrazine parameter sets disagree** (CASSCF λ = 0.095 eV vs NEVPT2 λ = 0.1827 eV "γ = 0 forced").
   The gate uses only published models.
5. **Lean**: in `frhm_LEAN/`, plain `lake build` built nothing (no default target). It is now merged into `theory/` as library `HeliosLean`, with a default target. See CLAIMS.md and theory/LEGACY_G7.md.
6. Stages 5–7 of the original plan (MPNN, gauge circuit, ablations) were never started.

None of the legacy code is part of this repository; the gate replaced it.
