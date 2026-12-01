# HELIOS

**A pre-registered benchmark for Fisher identifiability of vibronic coupling Hamiltonians, with machine-checked theory.**

Take a time-resolved population experiment on a linear or quadratic vibronic coupling (LVC/QVC/KDC) model. Which Hamiltonian parameters can it actually determine? Why are the others invisible, and which change to the experiment would make them visible?

HELIOS answers this with an exact, independently validated reference propagator, a validated Fisher information matrix (FIM), and Lean proofs that explain the zeros it finds.

> **Status (2026-12-01): Phase 1 closed.** All seven gates G1–G7 have been scored. Every number here comes from `benchmark/manifest/*.json`. Acceptance bars were pre-registered in [`benchmark/REGISTRATION.md`](benchmark/REGISTRATION.md) before any scoring code ran. Failed and blocked verdicts stay on record.

## The benchmark (gates G1–G7)

Full write-up: [`benchmark/GATE_REPORT.md`](benchmark/GATE_REPORT.md).

| gate | what it tests | verdict | headline |
|---|---|---|---|
| G1 | find the frozen-population bug; build a verified reference propagator | **FAIL** (one badly posed convergence bar, kept as registered) | Root cause: the old code propagated at fixed Q = 0, where every coupling vanishes. The new Fock-basis propagator agrees with an independent split-operator to ~1e-7 and passes the exact limits. |
| G2 | SO₂ LVC(MR-CISD) against Plasser *et al.* PCCP 2019 (MCTDH) | **FAIL** on one of two targets | ¹B1/¹A2 inversion 11.349 fs vs 11.5 ± 0.5 ✔. Triplet yield at 700 fs **0.361** vs 0.31 ± 0.015 ✘, with convergence demonstrated (basis ladder plus two independent split-operator grids). |
| G3 | pyrazine S2 decay against two published models | **PASS** | Worth–Meyer–Cederbaum 1996 4-mode: min 0.1383 / peak 0.4843 vs 0.14 / 0.48. Schneider–Domcke 1988 3-mode: ⟨P₂⟩(600–1200 fs) 0.3357 vs ≈0.3. |
| G4 | FIM: tangent-linear vs FD vs autograd, basis convergence, independent integrator | **BLOCKED** under R4 (on record, `benchmark/manifest/g4.json`) · **PASS** under the post-result amendment R6 (`benchmark/manifest/g4_amended.json`) | 574 jobs, 0 failed. **G4P (pyrazine):** populations 2.6e-8, Jacobian basis 9.8e-7, independent `expm` 2.1e-7, FD plateau at r* = 1e-6 (1.5e-9), symmetric and PSD. **G4.1:** autograd vs tangent-linear 1.7e-13 / 6.8e-13. **G4S (SO₂ singlets):** R4's absolute bar for the 7 exactly-zero ¹A1/¹B2-block columns (7.2e-12) needs \|Δp\| below FP64 spacing, so it is unattainable. R6 (dated, marked post-result) scores them as null by structure: no inter-block coupling (pytest), tangent-linear exactly 0 at every rung, split-operator FD residue ∝ 1/h (slopes −1.06 and −0.96 over h = 1e-4…1e-7, max\|Δp\| ≤ 1.4e-13). Label (b); the mechanism is theorem C6. |
| G5 | Spearman ρ(FRHM, dynamical distance) → 1 and FRHM/D_dyn → 1 as Δθ → 0 | **PASS** (`benchmark/manifest/g5.json`) | Pyrazine G4P, 200 directions per scale, run on PARAM Rudra. Scored scales ε = 1e-4 / 3e-4: ρ = 0.999998 / 0.999986, median FRHM/D_dyn = 1.000013 / 0.999976 (bars ρ ≥ 0.99, median in [0.99, 1.01]). Label (b). Descriptive: breakdown at ε = 0.1 (ρ = 0.858, median 1.10). The second-order term grows as ε^1.98 and reaches 1 % of ‖Jδ‖ at ε ≈ 2.8e-3 and 10 % at ε ≈ 2.8e-2. The directions that break first are dominated by λ_10a (`benchmark/manifest/g5_analysis.json`). |
| G6 | is I_γγ = 0 at γ* = 0, why, and does breaking the symmetry restore it | **PASS**, 7/7 pre-registered case predictions confirmed (`benchmark/manifest/g6.json`) | Pyrazine G4P + γ Q_10a² σ_x at γ* = 0. I_γγ = 0 **exactly** (tangent-linear 0.0, and FD Δy = 0 at all 11 steps) for \|S2⟩, \|S1⟩ and \|S2⟩\|1⟩_10a populations and the \|S2⟩ autocorrelation. Nonzero for the S1+S2 superposition (I_γγ = 2.9e5), a coherent displacement along ν10a (6.5e6) and Re ρ₁₂ (4.6e7), with FD = TL to ≤ 3e-9. The zeros are the Π = (Q_10a → −Q_10a)⊗σ_z selection rule (C4/C5); symmetry-breaking starts restore I_γγ. The current `core/hamiltonian.py` drops γ entirely: a parameterisation artefact. Descriptive: I_γγ(γ*) is not ∝ γ*² over the four registered γ* (slope 1.07; 1.85 over the three smallest). |
| G7 | Lean audit of the original formalisation | recorded (PASS, vacuous) | It proves only the global energy shift, not a γ result, and not G6's Π mechanism. Its plain `lake build` built nothing; fixed by merging into `theory/`. |

Figures: `benchmark/figures/` (G1 freeze and convergence, G2 SO₂ populations, G3 pyrazine, G4 FD sweep, G5 breakdown).

## The theory (`theory/`, one Lean 4 project)

Counts are auto-generated in [`theory/SCOREBOARD.md`](theory/SCOREBOARD.md): **183 complete, 10 `sorry`**, all in the dynamics instantiation and the conjectures. What each result means is in [`theory/STATUS.md`](theory/STATUS.md). An independent clean `lake build` + `#print axioms` is still pending, so cite these as "formalised, build pending".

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
