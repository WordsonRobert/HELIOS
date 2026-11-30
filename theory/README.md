# HELIOS: `theory/`

This is the single Lean 4 and Mathlib project behind the HELIOS benchmark. It proves why some vibronic-Hamiltonian parameters are invisible to an experiment, how far the Fisher (FRHM) metric can be trusted, what optimisers do on invisible directions, and when an added measurement fixes them.

- **Status:** [`STATUS.md`](STATUS.md) gives the meaning of each result. [`SCOREBOARD.md`](SCOREBOARD.md) gives the auto-generated counts: 117 complete, 13 `sorry`, all in `Dynamics` and `Conjectures`.
- **Build:** `lake exe cache get && lake build` builds both libraries. Not yet independently certified; see STATUS.md.
- **Libraries:** `HeliosTheory`, the main theory, and `HeliosLean`, the gate-G7 formalisation that used to be `frhm_LEAN/` (see `LEGACY_G7.md`).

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
| `HeliosTheory/Duhamel.lean` | — | exponential calculus in Banach algebras, Duhamel, Krylov/moment lemmas |
| `HeliosTheory/Conjectures.lean` | G | open problems as `Prop`s (G5 tests draft hypothesis H2.2) |
| `HeliosLean/` | G7 | legacy commutant ⇒ energy-shift results (see LEGACY_G7.md) |
| `THEOREMS.md` | | full catalogue: statements in LaTeX, sketches, difficulty, priority, paper claim ↔ gate map |
| `PROOF_GUIDE.md` | | rules and a step-by-step plan for whoever proves them |

## For the proving session

Open `PROOF_GUIDE.md` first. In short:
1. `lake exe cache get && lake build`, fixing names until only `sorry` warnings remain.
2. Prove in waves (algebra → PSD → calculus → quantum → dynamics).
3. Never weaken a statement silently. A counterexample is a result.
4. Log everything in `PROOF_LOG.md`.

Suggested opening prompt for the next proving session:
> "This is HELIOS `theory/`. Read STATUS.md, SCOREBOARD.md, PROOF_GUIDE.md. First run `lake build` and `#print axioms` on every complete theorem and record the result in PROOF_LOG.md. Then instantiate the D block from the `Duhamel` lemmas (D2 → D7), add the corollary `so2_singlet_block_null`, and state then attack G3–G6."

## Relation to the G7 formalisation

`HeliosLean` (formerly `frhm_LEAN/`) proves only the global energy shift, which is the same content as C1. The γ mechanism is C4/C5 here.

## Headline results the paper would like
1. **B7 + B9 + D5.** FRHM rankings are certified inside an explicit radius.
2. **C4/C5.** γ is exactly unidentifiable at γ* = 0 by parity, for any symmetric experiment.
3. **E3–E5.** First-order and Fisher-preconditioned methods freeze null coordinates; Adam doesn't.
4. **F3 + F5.** A new experiment resolves a null iff it sees it, and it must break the symmetry to do so.
5. **D7 (ambitious).** All-time identifiability is decidable from finitely many commutator moments.
