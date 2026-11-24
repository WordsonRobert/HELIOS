# frhm_LEAN — Lean 4 formalisation (audited in gate G7)

Build: `lake build HeliosLean` (plain `lake build` builds **nothing**: `lakefile.lean` declares no
`@[default_target]`). Toolchain `leanprover/lean4:v4.31.0-rc1`, Mathlib pinned in `lake-manifest.json`.

What compiles (no `sorry`; axioms: propext, Classical.choice, Quot.sound):
`schur_N2`, `fisher_null_N2`, `null_is_real_shift`, `schur_N3`, `fisher_null_N3`,
`null_is_real_shift_N3`, `schur_generalN`, `fisher_null_generalN`.

What they say: a Hermitian δH that commutes with the stated observable set equals c·I with c real —
i.e. the only such direction is a global energy shift. They contain no γ, no nuclear coordinates and
no dynamics; the step "Fisher-null ⇔ commutes with the observables" is an assumption (hypothesis),
not a theorem. Do not cite them as a γ-identifiability result. See `benchmark/GATE_REPORT.md` §G7.

Not included: the old `write_lean_*.py` generator scripts and `FisherNull_v*.lean` drafts.
