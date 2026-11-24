# HELIOS

**A Fisher identifiability atlas and experiment-design benchmark for vibronic coupling Hamiltonians.**

Given a time-resolved experiment, which parameters of a linear/quadratic vibronic coupling
(LVC/QVC/KDC) Hamiltonian can it actually recover, and which extra measurement would recover the
rest? HELIOS answers this in three steps: **predict** with Fisher information, **prescribe** the
measurement, then **confirm** by running the inversion. Everything is built on an exact reference
propagator that has been checked against published dynamics first.

> **Status: Phase 1 (correctness gate) in progress. Phases 2–4 are scaffolding only.**
> Every number in this README comes from `benchmark/manifest/*.json`. Folders for unrun phases
> contain **no results**: their tables are empty templates, and their predictions are labelled
> as hypotheses.

---

## Results so far (Phase 1, the correctness gate)

Full write-up: [`benchmark/GATE_REPORT.md`](benchmark/GATE_REPORT.md), generated from the
manifests. Acceptance bars were pre-registered in
[`benchmark/REGISTRATION.md`](benchmark/REGISTRATION.md) before any scoring code ran.

| gate | what it tests | verdict | headline |
|---|---|---|---|
| G1 | find the frozen-population bug; build a verified reference propagator | **FAIL** (one badly posed convergence bar, kept as registered) | Root cause: the old code propagated at fixed Q = 0, where every coupling vanishes. The new Fock-basis propagator agrees with an independent split-operator to ~1e-7 and passes the exact limits. |
| G2 | SO₂ LVC(MR-CISD) vs Plasser *et al.* PCCP 2019 (MCTDH) | **FAIL** on one of two targets | ¹B1/¹A2 inversion 11.349 fs vs 11.5 ± 0.5 ✔. Triplet yield at 700 fs **0.361** vs 0.31 ± 0.015 ✘, with convergence demonstrated (basis ladder plus two independent split-operator grids). |
| G3 | pyrazine S2 decay vs two published models | **PASS** | Worth–Meyer–Cederbaum 1996 4-mode: min 0.1383 / peak 0.4843 vs 0.14 / 0.48. Schneider–Domcke 1988 3-mode: ⟨P₂⟩(600–1200 fs) 0.3357 vs ≈0.3. |
| G4 | Fisher matrix by finite differences vs autodiff / complex step | **running** | G4.1 methods agree to ~1e-13 on reduced models; full sweeps in progress. |
| G5 | Spearman ρ(FRHM, dynamical error) → 1 as Δθ → 0 | not started | |
| G6 | is I_γγ = 0 at γ* = 0, and why | not started | |
| G7 | Lean build | recorded | Compiles with no `sorry` and standard axioms only. Proves the global-energy-shift null direction, **not** a γ result (see [`docs/CLAIMS.md`](docs/CLAIMS.md)). |

Figures: `benchmark/figures/` (G1 freeze and convergence, G2 SO₂ populations, G3 pyrazine, G4 FD sweep).

## Repository layout

```
benchmark/          Phase 1: verbatim snapshot of the gate (code, tests, manifests, logs, figures,
                    literature transcriptions, REGISTRATION.md, GATE_REPORT.md)
frhm_LEAN/          Lean 4 formalisation (audited in G7)
helios/             Library for Phases 2-4
  _ref.py             imports benchmark/helios_ref (the single validated propagator)
  linear_param.py     H(θ) = H0 + Σ θ_i G_i (exact, linear)                      [PROTOTYPE]
  jaxprop.py          JAX FP64 propagator + forward-mode Jacobian                [PROTOTYPE]
  fisher.py           FIM, spectrum, rank, Ds/Schur block, CRB, FRHM + baselines [PROTOTYPE math]
  observables.py      populations, autocorrelation/absorption, TRPES-like       [partly STUB]
  models/library.py   molecule registry; refuses any model without sourced parameters
  atlas/ inversion/ design/   Phases 2/3/4                                       [STUB]
experiments/        phase2_atlas/ phase3_inversion/ phase4_design/
                    config.yaml (draft plan), REGISTRATION_DRAFT.md, run_*.py, results/ (empty templates)
paper/              outline and figure plan
docs/               ROADMAP, CLAIMS (what we can and can't say), LEGACY_AUDIT, PROVENANCE, COMPUTE, references.bib
tests/              tests for the new library (the JAX prototype is checked against benchmark/helios_ref)
tools/sync_gate.sh  refresh benchmark/ from the working directory
```

Status tags in the code: **[VALIDATED]** means scored by a gate. **[PROTOTYPE]** means it runs and
has sandbox tests but no registered gate yet. **[STUB]** means interface only (`NotImplementedError`).

## Quick start

```bash
conda env create -f environment.yml && conda activate helios   # the gate env (R3b)
pip install -e .[test]
pip install -r requirements-jax.txt                               # for helios/jaxprop.py
python -m pytest tests -q                                         # new library + JAX prototype
cd benchmark && python -m pytest tests -q                         # gate suite: needs the exact helios env
```

Data that is not redistributed (paper PDFs, the Plasser 2019 ESI zip, large outputs) goes under
`$HELIOS_DATA` (default `./benchmark_data/`, which git ignores). The gate scripts in `benchmark/`
still contain the original machine's absolute paths on purpose; see
[`docs/PROVENANCE.md`](docs/PROVENANCE.md).

## Roadmap

1. **Correctness gate**: G4–G6 remaining.
2. **Identifiability atlas**: ~6 molecules × 4 observables × 3 windows.
3. **Inversion ablation**: Adam, Fisher-guided, natural gradient, LM, NPE, MCMC.
4. **Predict → prescribe → confirm**, plus one real-data check (pyrazine TRPES).
5. **Paper**: Digital Discovery / JCTC.

Details in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Ground rules (inherited from the gate, apply to every phase)

- Register acceptance bars before running, and never move a bar after seeing data.
- Every reported number comes from a manifest written by a script.
- No un-sourced parameters: literature values carry DOI + table/page, and anything else is labelled ours.
- Label every claim (a) proven, (b) numerically validated, or (c) conjectured.

## People

Wordson Robert (IISER Kolkata) · Savith · PI: Sangita Sen (IISER Kolkata).

## License

Not chosen yet. Add one before making the repository public.
