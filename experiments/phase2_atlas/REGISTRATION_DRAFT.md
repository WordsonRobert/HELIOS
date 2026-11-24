# Phase 2 registration — DRAFT (not registered)

Rename to `REGISTRATION.md` and commit **before** writing any scoring code.

## Prerequisites (all must hold)
- G4 PASS (FIM by FD), G5 PASS (ρ → 1 at small Δθ), G6 classified.
- Gate "J-JAX": `helios.jaxprop` Jacobian equals G4's validated FD Jacobian on G3a and SO2
  singlets to the G4 Jacobian bar. Until then the JAX path is PROTOTYPE only.

## What is scored per cell
| quantity | definition | bar (to fill) |
|---|---|---|
| identifiability rank | # FIM eigenvalues above the registered noise-scaled threshold | — |
| named null directions | eigenvectors with eigval below threshold, mapped to parameters | — |
| CRB SD per parameter | sqrt(diag(I⁺)) at θ* | — |
| convergence | basis + dt error of I (relative, Frobenius) on s_ref vs larger | — |

## Hypotheses (predictions to be tested, NOT results)
- H2.1 The global energy shift (E1+E2) is null for every population observable
  (exact; matches the Lean theorems and G4's descriptive finding).
- H2.2 Single-initial-state populations constrain κ only through state differences
  (κ2 − κ1 per tuning mode), not κ1 and κ2 separately.
- H2.3 Whether γ is identifiable at γ* = 0 depends on G6's classification; no prediction
  until G6 is scored.
- H2.4 Identifiability rank is non-decreasing in window length until recurrences, then may
  saturate (old T-ablation claim; old evidence is VOID, so this is a fresh hypothesis).
