# Proof guide — read this before touching a `sorry`

This file is written for the Claude session (or person) who will prove the theorems.

## 0. First job: make it compile with every `sorry` in place

None of these files has been compiled. Expect API-name and signature errors. First:

```bash
cd theory
lake exe cache get      # download prebuilt Mathlib, do NOT build Mathlib from source
lake build              # fix errors until only `declaration uses 'sorry'` warnings remain
```

While doing this you may fix **syntax, imports, implicit arguments, coercions and Mathlib names only**. Every fix that changes meaning goes in the log (§2).

Likely trouble spots:
- **`NormedSpace.exp ℂ`**: in recent Mathlib the signature may be `NormedSpace.exp 𝕂` or plain `exp`. Use whatever the pinned Mathlib has.
- **Matrix norms**: matrices have no default norm. `Dynamics.lean` opens `Matrix.Norms.L2Operator` (spectral norm). Find the right scope name with `#find` or grep in `Mathlib/Analysis/CStarAlgebra/Matrix.lean`. Keep the spectral norm, because the constants 2 and 4 depend on it.
- **`Matrix.fromRows` / `fromBlocks` / `toBlocks₁₂`**: names and index types (`Fin m ⊕ Fin m'`) may need adjusting.
- **`finProdFinEquiv`**, used to flatten (time, state) indices in `obs`.
- **`Fin P → ℝ` uses the sup norm.** B9 is written with a constant `C` to absorb this. Do not silently switch to `EuclideanSpace`.
- **`fderiv` on `Fin P → ℝ`**: `LinearMap.toMatrix'` needs the `ContinuousLinearMap` coerced to a `LinearMap`, so add `.toLinearMap` if needed.
- **`def … : Prop := sorry`** in Conjectures compiles with a warning. That is intended.

Pinned toolchain: `leanprover/lean4:v4.31.0-rc1` with the matching Mathlib tag. This is the same pin as `../frhm_LEAN`. If that tag doesn't resolve, use the nearest Mathlib tag for the same Lean version and record it.

## 1. Rules

1. **No new axioms.** After each file is done, run `#print axioms Helios.<name>`. Only `propext`, `Classical.choice` and `Quot.sound` are allowed.
2. **Never weaken a statement silently.** If a statement is false, do one of these:
   - prove the negation with a concrete counterexample, in `HeliosTheory/Counterexamples.lean`;
   - or add the missing hypothesis, keep the original commented out above it, and log both.

   A false theorem we discover is a result too.
3. **Never `sorry` a lemma you introduced to dodge the main goal.** Helper lemmas must be proved.
4. **Proved means compiled.** Do not mark something proved in THEOREMS.md unless `lake build` passes with no `sorry` in its transitive closure. Check with `#print axioms`: `sorryAx` must not appear.
5. **Keep names stable.** The paper and `docs/CLAIMS.md` refer to these Lean names.

## 2. Log format (append to `PROOF_LOG.md`)

```
## <ID> <lean_name> — <date>
status: proved | false (counterexample) | strengthened | weakened (why) | blocked (on what)
changes to statement: <diff or "none">
key Mathlib lemmas: ...
notes: ...
```

## 3. Suggested order and tactics

**Wave 1, warm-up (★, mostly algebra):** A1, A2, A3, A6, B2, B4, B5, B5′, C3, E1′, E2, E5, E6, F1, F6.
- `simp [fim, Matrix.mul_assoc, Matrix.transpose_mul]`, `Matrix.dotProduct_mulVec`, `Matrix.mulVec_mulVec`.
- E5 is `norm_num`/`field_simp` after `simp [adamFirstStep, Matrix.dotProduct, Fin.sum_univ_two]`. Split `abs` on the sign of `r`.
- C3: `Matrix.mul_kronecker_mul` and `ext` on `Fin 2`.

**Wave 2, PSD facts:** A4, A5, A10, B3, F3, F2.
- `Matrix.PosSemidef`, `Matrix.PosDef`, `Matrix.PosSemidef.sqrt` (or `IsHermitian.spectral_theorem`), `Matrix.posSemidef_conjTranspose_mul_self`.
- For F2, search Mathlib first; Loewner-order lemmas for inverses may already exist. If not, use the congruence argument in THEOREMS.md.

**Wave 3, calculus:** A8, B6, B8, B7, B9, E1, E3, E4, E7.
- `HasFDerivAt.comp`, `fderiv_comp`, `HasFDerivAt.isLittleO`, `Asymptotics.IsLittleO`, `tendsto_nhdsWithin_of_tendsto_nhds`.
- For B9, use the mean-value inequality: `Convex.norm_image_sub_le_of_norm_fderiv_le`, applied to `x ↦ y x - fderiv ℝ y θ x`.
- E3 is induction on `k` with E2. It also needs `IsGlobalNullDir` to give `IsNullDir` at every iterate.

**Wave 4, quantum structure:** C1, C1′, C2, C4, C4′, C5, F5.
- `Matrix.exp_add_of_commute`, `Matrix.exp_conj` or `exp_units_conj` (conjugation by a unit), `Matrix.exp_conjTranspose`, `unitaryGroup` lemmas, `Complex.exp_add`.
- C4′: an even function's derivative at 0 is 0 (`HasDerivAt` of `f ∘ neg`), then A4.
- C5 needs `R` to be an involutive reflection with `R * qc * R = -qc`, as hypotheses in the statement. Confirm they are there and sufficient.

**Wave 5, dynamics (hard):** D1 → D2 → D3 → D4, D4′, D5 → D6 → D6′ → D7.
- D2: one route is to prove `HasDerivAt (fun s => exp(A + s•B))` with the integral formula via `hasDerivAt_exp`-style lemmas on Banach algebras. If those don't exist, go through the Van Loan block trick (D1) and the `exp` of block-triangular matrices.
- D4/D5: `intervalIntegral.norm_integral_le_of_norm_le_const`, unitarity of `prop` (prove `prop θ t ∈ unitaryGroup` as a lemma; `ham` is Hermitian).
- D6: `AnalyticAt` for `exp` (`analyticAt_exp`-type lemmas in `NormedSpace.exp`), composition, `AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq`.
- D7 is the hardest and most valuable result here. If $4n^2$ turns out wrong, prove it with whatever explicit bound works and update THEOREMS.md.

**Wave 6:** E8, then the G-block conjectures. For each, first write a precise statement, then attempt it.

## 4. When stuck

- Use `exact?`, `apply?`, `rw?`, `simp?`, `#find`, and `#check @Matrix.PosSemidef.add`-style probes.
- Specialise to `n = 2`, `P = 1` first to see the shape of the proof, then generalise.
- If a hypothesis looks missing (for example ψ₀ normalised, or projectors summing to 1), check `VibronicModel` in `Quantum.lean`. If it is genuinely missing, add a field and log it.
- Don't spend more than about 2 hours on one ★★ goal. Mark it `blocked`, log why, and move on.

## 5. Definition of done (for the paper)

- All P0 items are proved and pass `#print axioms`.
- `PROOF_LOG.md` lists every statement change.
- THEOREMS.md status column is updated (add a column `status`).
- A short `SUMMARY.md` lists the theorem names cited in the paper's theory section, with one-line informal statements.
