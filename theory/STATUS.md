# Theory status (2026-11-29)

**Source.** `PROOF_LOG.md`, written by the proving session, plus a scan of each file for `sorry`. Nothing has been re-checked independently yet.

**Rule.** "Proved" below means the file has no `sorry` and the log reports that `lake env lean <file>` succeeded. To call it *verified* (label (a)), the following must pass on a clean checkout:

```bash
cd theory && lake exe cache get && lake build
lake env lean --run <(echo 'import HeliosTheory
#print axioms Helios.ranking_agreement')   # repeat per cited theorem
```

`sorryAx` must not appear. Only `propext`, `Classical.choice` and `Quot.sound` are allowed.

## Scoreboard

| Block | File | Proved | Open (`sorry`) |
|---|---|---|---|
| A Fisher algebra | `FisherInfo.lean` | **A1–A10 (all 11)** | — |
| B Metric (FRHM) | `Metric.lean` | **B1–B10, incl. B6 local equivalence, B7 ranking agreement, B8 uniform convergence, B9 second-order bound**, plus helpers `frhm_conjTranspose_mul`, `abs_wnorm_sub_le` | — |
| C Symmetry | `Symmetry.lean` | C2 `pop_unitary_invariance`, C3 `sigmaZ_conj_sigmaX`, C5 `lvc_parity_classification`, Pauli helpers, `dotProduct_unitary` | C1 `pop_energy_shift`, C1′ `energy_shift_globalNull`, **C4 `parity_pop_even`**, **C4′ `parity_fisher_row_zero`**, **C6 `pop_indep_of_decoupled_block`** |
| D Dynamics | `Dynamics.lean` | — | D1–D7 (all 9) |
| E Optimisation | `Optimization.lean` | **E1–E7 (all 8)**, incl. GD/LM null-coordinate conservation and the Adam counterexample | E8 (a `Prop` specification, not a theorem) |
| F Design | `Design.lean` | **F1, F2 (CRB monotonicity), F3 (resolution criterion), F4 (Ds monotone), F6** | F5 `symmetric_experiment_cannot_resolve` (waits on C4′) |
| G Conjectures | `Conjectures.lean` | — | G1–G6 (open by design) |

**Totals:** 45 theorems proved (11 A, 13 B, 8 C, 8 E, 5 F); 19 `sorry` left (5 C, 1 F, 9 D, 4 G placeholders). E8 is an unproved `Prop` definition.

## Statement changes (from PROOF_LOG)

- B7: the bound variable is now explicitly `∀ ε : ℝ`; the draft let Lean infer `ℕ`, which was a bug in the spec. The unused distinctness hypothesis is renamed `_hdist`; the proof needs only pairwise strict order.
- `frhm_smul` and `natGrad_reparam`: unused hypotheses renamed with `_`. No mathematical change.
- The `NormedSpace.exp` API was updated for the pinned toolchain, and `open scoped Kronecker` was added.

## Next targets, in priority order

1. **C1, C1′.** The energy shift (scratch lemma `exp(c•1) = exp c • 1` is in the working copy's `Scratch.lean`). Easy.
2. **C4, C4′, then F5.** This is the parity selection rule: it says γ is invisible at γ* = 0. It is the main theory claim for G6.
3. **C6, the decoupled block. It now has direct numerical support from G4 (below).** Once C6 is proved, add a corollary `so2_singlet_block_null` specialising it to the G4S model. That corollary would make the 7 zero columns a theorem, not just an observation.
4. D2 → D3 → D4/D4′ → D5, then combine with B9 to get G3, the certified ranking radius.
5. D6, D7, and the G-block.

## Links to the empirical gate (G4, finished 2026-11-29)

All numbers are from `benchmark/manifest/g4.json`.

- **G4S is consistent with C6.** All 7 parameters of the ¹A1/¹B2 block (ε, κ on modes 7 and 8, λ(¹A1–¹B2)) have Jacobian columns that are exactly 0.0 by the tangent-linear method and on every basis rung, from a |¹B1⟩ start. The only interstate couplings are inside {¹B1,¹A2} and inside {¹A1,¹B2}. Label (b) for the numerics; (a) once C6 and its corollary are proved.
- **The independent split-operator FD gives 4.2e-9 to 1.8e-6 for those columns.** Across the 7 columns, E_J·h stays at 1.1e-14 to 4.4e-14 while h ranges from 1.8e-8 to 8.4e-6. So E_J ∝ 1/h, which is FP64 round-off, not a derivative. Interpretation (c), pending the registered 1/h-scaling check.
- **E5 (Adam drift) and E3/E4 (GD/LM conservation)** are proved. They predict a measurable null-coordinate drift for Adam in the Phase 3 ablation. Hypothesis (c) until that run.
- **B6/B7/B9 (proved)** are the theory behind G5: ρ → 1 and FRHM/D_dyn → 1 as ε → 0. G5 is not run yet.
