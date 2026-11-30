# Roadmap (benchmark first)

| step | deliverable | status |
|---|---|---|
| G1–G3 | verified reference propagator, published dynamics reproduced | done (G1 FAIL, bad bar, accepted; G2 FAIL, real converged discrepancy; G3 PASS) |
| G4 | validated FIM | BLOCKED (G4P PASS; G4S on one FP64-unattainable bar). Next: a post-result amendment with the 1/h-scaling check, both verdicts reported |
| G5 | FRHM vs dynamical distance as ε → 0, plus the breakdown scale and the directions that break first | next. Scored scales locally (expm, about 2 days), the rest on an A100 after a registered GPU-vs-reference check |
| G6 | I_γγ at γ* = 0, the mechanism, and **symmetry-breaking controls** showing the zero disappears and by how much | after G5 |
| Theory | clean `lake build` + `#print axioms`; D-block instantiation (D2–D7); `so2_singlet_block_null`; G3–G6 statements | in progress (117 complete / 13 open) |
| Panel | more published LVC models through G3/G4-style validation (sourced parameters only) | after G6 |
| Paper | benchmark + theory (`paper/outline.md`) | outline |

## Library and Phases 2–4 (branch `scaffold-phase2-4`)

These come back to `main` only once each item below is fixed and passes a registered gate:
1. `helios/jaxprop.py` densifies H. At the gate's own reference basis (26,36,26,18) × 2 states, that is dim 876,096, so a single dense complex128 H would be about 12 TB. It must become matrix-free (Chebyshev or Krylov action, tangent-linear sensitivities, JAX custom JVP) and be validated against the G4 manifests.
2. `linear_param.all_nonzero_params()` drops parameters whose reference value is zero, which is exactly the case G6 needs (γ* = 0). It needs an explicit parameter schema: allowed parameters, symmetry restrictions, indices, units, reference value.
3. `fisher.crb` uses a pseudo-inverse, which reports finite "standard deviations" on null directions. It must report rank and null-space projections, and mark unbounded parameters.
4. `fim_from_jacobian` supports scalar and diagonal noise only; it needs a general covariance.
5. Packaging: the wheel does not ship `helios_ref`, so a clean install fails to import. A clean-wheel install must be a CI test.
6. `run_atlas.py`'s G4–G6 guard reads the manifest without checking the verdicts.
