# `HeliosLean`: the gate-G7 formalisation (formerly `frhm_LEAN/`)

This used to be a separate Lean project. It is now a second library in this one, with the same toolchain and Mathlib pin. Both libraries are `@[default_target]`, so a plain `lake build` builds both. In the old project, plain `lake build` built nothing because there was no default target. G7 recorded that problem; see `benchmark/GATE_REPORT.md` §G7.

**What compiles there** (G7, standard axioms only):
- `schur_N2`, `fisher_null_N2`, `null_is_real_shift`;
- `schur_N3`, `fisher_null_N3`, `null_is_real_shift_N3`;
- `schur_generalN`, `fisher_null_generalN`.

**What they say.** A Hermitian δH that commutes with the stated observable set equals c·𝟙 with c real. In other words, the only such direction is a global energy shift, which is the same content as `HeliosTheory` C1/C1′.

They contain no γ, no nuclear coordinates and no dynamics. The step "Fisher-null ⇔ commutes with the observables" is assumed as a hypothesis, not proved. **Do not cite them as a γ-identifiability result.** The γ mechanism is `HeliosTheory.Symmetry` C4/C5.

The source files are unchanged from the G7 audit, so module names (`HeliosLean.*`) and theorem names are stable.
