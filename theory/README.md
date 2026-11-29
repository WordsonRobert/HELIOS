# HELIOS — `theory/`

A Lean 4 + Mathlib formalisation plan for the theory behind HELIOS:
- the **metric** (FRHM, the local Fisher–Rao length);
- the **optimisation** (what GD, LM, natural gradient and Adam do on non-identifiable directions);
- the **framework** (symmetry-induced nulls, dynamics bounds, experiment design for predict → prescribe → confirm).

> **Status (2026-11-29): 45 theorems proved, 19 `sorry` left. See [`STATUS.md`](STATUS.md).** Blocks A (Fisher algebra), B (FRHM metric, including local equivalence, ranking agreement and the second-order bound) and E (optimisation, including the Adam counterexample) are complete. F is complete except F5. C is partly done; D and G are open. "Proved" means the file has no `sorry` and the proving session's log reports a clean `lake env lean`. Re-verify with `lake build` and `#print axioms` before citing. The statements carry no data; literature is cited only for mathematical background.

## Layout

| File | Block | Contents |
|---|---|---|
| `HeliosTheory/Setup.lean` | — | `wquad`, `fim`, `jac`, `fimAt`, `IsNullDir`, `frhm`, `dyn` |
| `HeliosTheory/FisherInfo.lean` | A | Fisher algebra: PSD, kernels, reparametrisation, stacking |
| `HeliosTheory/Metric.lean` | B | FRHM seminorm, local equivalence, ranking agreement, explicit error bound, KL link |
| `HeliosTheory/Quantum.lean` | — | `VibronicModel`, `ham`, `prop`, `pop`, `obs`, Pauli matrices |
| `HeliosTheory/Symmetry.lean` | C | energy-shift and unitary nulls, **parity selection rule**, LVC/QVC classification |
| `HeliosTheory/Dynamics.lean` | D | Duhamel, derivative bounds, analyticity, **finite moment criterion** |
| `HeliosTheory/Optimization.lean` | E | gradient ⟂ nulls, GD/LM conserve null coordinates, **Adam counterexample**, NG invariance |
| `HeliosTheory/Design.lean` | F | Loewner/CRB monotonicity, **resolution criterion**, **symmetry-breaking necessity** |
| `HeliosTheory/Conjectures.lean` | G | open problems as `Prop`s (G5 tests draft hypothesis H2.2) |
| `THEOREMS.md` | | full catalogue: statements in LaTeX, sketches, difficulty, priority, paper claim ↔ gate map |
| `STATUS.md` | | what is proved, what is open, next targets, links to gate results |
| `PROOF_LOG.md` | | per-theorem proof log (statement changes recorded) |
| `PROOF_GUIDE.md` | | rules and a step-by-step plan for whoever proves them |

## For the proving session

Open `PROOF_GUIDE.md` first. In short:
1. `lake exe cache get && lake build`, fixing names until only `sorry` warnings remain.
2. Prove in waves (algebra → PSD → calculus → quantum → dynamics).
3. Never weaken a statement silently. A counterexample is a result.
4. Log everything in `PROOF_LOG.md`.

Suggested opening prompt for that chat:
> "This is the `theory/` folder of HELIOS. Read README.md, THEOREMS.md, PROOF_GUIDE.md. Get it to compile with sorries, then prove Wave 1 and Wave 2, logging every change in PROOF_LOG.md. Be ambitious: after P0, attack D7 and the G-block conjectures."

## Relation to `../frhm_LEAN` (repo root)

`frhm_LEAN` contains Schur/commutant results. They correspond to **C1 (global energy shift)** only. Its stronger claim about γ is superseded by the parity selection rule **C4/C5**, which is the correct mechanism: with S = R ⊗ σz, γ·q_c²σ_x is S-odd while λ·q_c σ_x is S-even. Same toolchain pin (`v4.31.0-rc1`).

## Headline results the paper would like
1. **B7 + B9 + D5.** FRHM rankings are certified inside an explicit radius.
2. **C4/C5.** γ is exactly unidentifiable at γ* = 0 by parity, for any symmetric experiment.
3. **E3–E5.** First-order and Fisher-preconditioned methods freeze null coordinates; Adam doesn't.
4. **F3 + F5.** A new experiment resolves a null iff it sees it, and it must break the symmetry to do so.
5. **D7 (ambitious).** All-time identifiability is decidable from finitely many commutator moments.
