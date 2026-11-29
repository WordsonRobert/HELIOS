# PROOF_LOG

(append entries per PROOF_GUIDE.md §2)

## A1–A10 Fisher information algebra — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: `PosSemidef.conjTranspose_mul_mul_same`, `PosSemidef.dotProduct_mulVec_zero_iff`, `rank_mul_eq_left_of_isUnit_det`, `rank_mul_eq_right_of_isUnit_det`, `LinearMap.toMatrix'_comp`, `fromCols_mul_fromBlocks`, `fromCols_mul_fromRows`.
notes: `lake env lean HeliosTheory/FisherInfo.lean` succeeds with no warnings. All ten declarations have no `sorry`.

## B1–B5, B5', B10 and PSD factorisation — 2026-11-26
status: proved
changes to statement: renamed the unused proof argument of `frhm_smul` to `_hI`; no mathematical change. Added `frhm_conjTranspose_mul`.
key Mathlib lemmas: `CStarAlgebra.nonneg_iff_eq_star_mul_self`, `EuclideanSpace.norm_eq`, `norm_add_le`, `Real.sqrt_eq_zero`, `Real.sq_sqrt`.
notes: `lake env lean HeliosTheory/Metric.lean` succeeds; B6–B9 remain explicitly marked `sorry`.

## E1–E7 Optimisation on identifiability fibres — 2026-11-26
status: proved
changes to statement: renamed the unused proof argument of `natGrad_reparam` to `_hI`; no mathematical change. E8 remains an unproved specification `Prop`, not a theorem.
key Mathlib lemmas: inner-product Fréchet calculus, `Matrix.mul_inv_rev`, `PosDef.posSemidef_add`, `is_const_of_deriv_eq_zero`.
notes: `lake env lean HeliosTheory/Optimization.lean` succeeds with no `sorry`. The proof also shows constancy of observations along a differentiable global-null line and exact Adam drift for every positive learning rate and every nonnegative epsilon.

## B6 local equivalence and B7 finite-family ranking — 2026-11-26
status: proved
changes to statement: B7 now binds `∀ ε : ℝ`; the unannotated draft let Lean infer `ℕ`. Renamed its unused distinctness hypothesis `_hdist`; the proof only needs each compared pair's strict ordering.
key Mathlib lemmas: `HasDerivAt.isLittleO`, `IsLittleO.tendsto_inv_smul_nhds_zero`, `Filter.Tendsto.eventually_lt`, `Metric.eventually_nhds_iff`.
notes: Handles zero and nonzero linear responses uniformly via the derivative remainder. The finite-family proof intersects pairwise eventual inequalities.

## B8 uniform sphere convergence and B9 second-order bound — 2026-11-26
status: proved
changes to statement: none. Added `abs_wnorm_sub_le`.
key Mathlib lemmas: `HasFDerivAt.isLittleO`, `Real.iSup_le`, `Real.iSup_nonneg`, `image_norm_le_of_norm_deriv_right_le_deriv_boundary`, `abs_norm_sub_norm_le`.
notes: B8 uses uniform Fréchet little-o control, not a limit/supremum interchange. B9 uses comparison function `(L / 2 * ‖h‖²) * t²`, yielding exactly the stated `C * (L / 2) * ‖h‖²` bound.

## Baseline syntax integration — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: `NormedSpace.exp`, `open scoped Kronecker`.
notes: Updated the matrix exponential API for the pinned toolchain and enabled the Kronecker notation scope. `Quantum.lean`, `Dynamics.lean`, and `Symmetry.lean` elaborate; quantum theorem bodies remain to be proved.

## Metric block completion — 2026-11-26
status: proved
changes to statement: none beyond those logged above
key Mathlib lemmas: all of the above.
notes: `lake env lean HeliosTheory/Metric.lean` completes with no output and no `sorry` anywhere in the file.

## F1, F2, F3 information and CRB monotonicity — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: `PosDef.fromBlocks₁₁`, `PosSemidef.conjTranspose_mul_mul_same`, `PosSemidef.mul_mul_conjTranspose_same`.
notes: F2 is proved entirely over real matrices by a block Schur-complement/congruence argument. The generic complex-C*-algebra inversion theorem was not used.

## F4 Schur-complement monotonicity — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: `schur_complement_eq₂₂`, `PosSemidef.of_dotProduct_mulVec_nonneg`.
notes: Uses the minimizing nuisance vector of experiment 2 in both quadratic forms and nonnegativity of the completion-of-squares term for experiment 1.

## F6 CRB ratio scale invariance — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: `Matrix.mul_inv_rev`, `Matrix.inv_diagonal`, `Pi.isUnit_iff`, `Ring.inverse_of_isUnit`.
notes: Positive diagonal scale functions are units, and the common squared inverse-scale factors cancel in the ratio.

## Design status — 2026-11-26
status: proved
changes to statement: none
key Mathlib lemmas: all of the above.
notes: `lake env lean HeliosTheory/Design.lean` succeeds for F1–F4 and F6. F5 is intentionally still `sorry` pending the quantum parity theorem; it is not included in the proved count.
