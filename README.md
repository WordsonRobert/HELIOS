# HELIOS

**A pre-registered benchmark for Fisher identifiability of vibronic coupling Hamiltonians, with machine-checked theory.**

Take a time-resolved population experiment on a linear or quadratic vibronic coupling (LVC/QVC/KDC) model. Which Hamiltonian parameters can it actually determine? Why are the others invisible, and which change to the experiment would make them visible?

HELIOS answers this with an exact, independently validated reference propagator, a validated Fisher information matrix (FIM), and Lean proofs that explain the zeros it finds.

> **Status (2026-11-29):** G1–G4 have been scored. G5 and G6 are next. Every number here comes from `benchmark/manifest/*.json`. Acceptance bars were pre-registered in [`benchmark/REGISTRATION.md`](benchmark/REGISTRATION.md) before any scoring code ran. Failed and blocked verdicts stay on record.

## The benchmark (gates G1–G7)

Full write-up: [`benchmark/GATE_REPORT.md`](benchmark/GATE_REPORT.md).

| gate | what it tests | verdict | headline |
|---|---|---|---|
| G1 | find the frozen-population bug; build a verified reference propagator | **FAIL** (one badly posed convergence bar, kept as registered) | Root cause: the old code propagated at fixed Q = 0, where every coupling vanishes. The new Fock-basis propagator agrees with an independent split-operator to ~1e-7 and passes the exact limits. |
| G2 | SO₂ LVC(MR-CISD) against Plasser *et al.* PCCP 2019 (MCTDH) | **FAIL** on one of two targets | ¹B1/¹A2 inversion 11.349 fs vs 11.5 ± 0.5 ✔. Triplet yield at 700 fs **0.361** vs 0.31 ± 0.015 ✘, with convergence demonstrated (basis ladder plus two independent split-operator grids). |
| G3 | pyrazine S2 decay against two published models | **PASS** | Worth–Meyer–Cederbaum 1996 4-mode: min 0.1383 / peak 0.4843 vs 0.14 / 0.48. Schneider–Domcke 1988 3-mode: ⟨P₂⟩(600–1200 fs) 0.3357 vs ≈0.3. |
| G4 | FIM: tangent-linear vs FD vs autograd, basis convergence, independent integrator | **BLOCKED** (G4P **PASS**; G4S blocked on one bar) | 574 jobs, 0 failed. **G4P (pyrazine):** populations 2.6e-8, Jacobian basis 9.8e-7, independent `expm` 2.1e-7, FD plateau at r* = 1e-6 (1.5e-9), symmetric and PSD. **G4.1:** autograd vs tangent-linear 1.7e-13 / 6.8e-13. **G4S (SO₂ singlets):** every criterion met except the split-operator FD on 7 columns that are exactly 0 (the ¹A1/¹B2 block, unreachable from ¹B1). The FD gives 4e-9 to 2e-6 against an absolute bar of 7.2e-12, which is below FP64 resolution. E_J·h ≈ 1–4e-14 is constant, so this is round-off. A post-result amendment is pending; the R4 verdict stays on record. |
| G5 | Spearman ρ(FRHM, dynamical distance) → 1 and FRHM/D_dyn → 1 as Δθ → 0 | not started | Scored scales run locally first; the rest via a pre-validated A100 path. Theory: B6, B7, B9. |
| G6 | is I_γγ = 0 at γ* = 0, why, and does breaking the symmetry restore it | not started | Theory: C4/C5 parity selection rule; F5 says the fix must break the symmetry. |
| G7 | Lean audit of the original formalisation | recorded | It proves only the global energy shift, not a γ result. Its plain `lake build` built nothing; fixed by merging into `theory/`. |

Figures: `benchmark/figures/` (G1 freeze and convergence, G2 SO₂ populations, G3 pyrazine, G4 FD sweep).

## The theory (`theory/`, one Lean 4 project)

Counts are auto-generated in [`theory/SCOREBOARD.md`](theory/SCOREBOARD.md): **117 complete, 13 `sorry`**, all in the dynamics instantiation and the conjectures. What each result means is in [`theory/STATUS.md`](theory/STATUS.md). An independent clean `lake build` + `#print axioms` is still pending, so cite these as "formalised, build pending".

- **Metric:** FRHM is the local Fisher–Rao length. It equals the first-order dynamical distance, rankings agree for small steps, and there is an explicit second-order error bound.
- **Symmetry:** the energy-shift and unitary nulls, the **parity selection rule** (an S-odd generator has zero Fisher information at 0, which gives γ q_c²σ_x), and the **decoupled-block theorem** (which explains G4S's 7 zero columns).
- **Optimisation:** GD and Levenberg–Marquardt never move global-null coordinates, while **Adam does** (explicit counterexample). Natural gradient is invariant, and a Fisher regulariser cannot fix a null.
- **Design:** information is monotone and the Cramér–Rao bound never increases. An added experiment resolves a null iff it sees it, and it **must break the symmetry** to do so.

The FRHM is the standard local Fisher–Rao/Mahalanobis metric. The contribution is its vibronic specialisation, validation and guarantees, not a new distance.

## Layout

```
benchmark/      the gate: helios_ref/ (reference propagators, Jacobians), scripts/, tests/,
                manifest/ (every scored number), logs/, figures/, literature/ (sourced
                parameter tables), REGISTRATION.md, GATE_REPORT.md
theory/         Lean 4: HeliosTheory/ (main) + HeliosLean/ (G7 legacy); STATUS, SCOREBOARD,
                THEOREMS, PROOF_GUIDE, PROOF_LOG
docs/           CLAIMS (what can and can't be said), PROVENANCE, LEGACY_AUDIT, COMPUTE, ROADMAP
paper/          outline and figure plan
tools/          sync_gate.sh (refresh from the working copy), theory_scoreboard.py
```

The Phase 2–4 library and experiment scaffolding (atlas, inversion, design loop) lives on the branch **`scaffold-phase2-4`**. It comes back to `main` only after its required fixes; see `docs/ROADMAP.md`.

## Reproduce

```bash
conda env create -f environment.yml && conda activate helios      # exact gate env (R3b)
cd benchmark && python -m pytest tests -q                         # refuses any other env
cd ../theory && lake exe cache get && lake build                  # Lean
```

Large outputs and non-redistributable files (paper PDFs, the Plasser 2019 ESI) live under `$HELIOS_DATA` and are not in git. See [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

## Ground rules

- Register bars before running, and never move a bar after seeing data. Any amendment is dated, says whether it came before or after the result, and keeps the old verdict on record.
- Every reported number comes from a manifest written by a script.
- No unsourced parameters: literature values carry a reference and table/page, and anything else is labelled ours.
- Label every claim **(a)** proven, **(b)** numerically validated or **(c)** conjectured.

## People

Wordson Robert (IISER Kolkata) · Savith · PI: Sangita Sen (IISER Kolkata).

## License

Not chosen yet. Add one before making the repository public.
