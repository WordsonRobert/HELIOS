# Roadmap

| phase | deliverable | status |
|---|---|---|
| 1 Correctness gate (G1–G7) | verified propagator, validated FIM, γ question settled | **in progress** — G1 FAIL (bad bar, accepted), G2 FAIL (converged real discrepancy), G3 PASS, G4 BLOCKED (G4P PASS; G4S on one FP64-unattainable bar, amendment pending), G5/G6 not started, G7 recorded (vacuous; content audited) |
| 1a Lean theory | metric, optimisation, design theorems (`theory/`) | 45 proved / 19 open; C4, C6, D-block next |
| 1b J-JAX gate | JAX Jacobian == G4 FD Jacobian | prototype + sandbox tests only |
| 2 Identifiability atlas | FIM spectra & named null directions, ~6 molecules × 4 observables × 3 windows | not started |
| 3 Inversion ablation | 6 methods × noise × window × initial states × mismatch | not started |
| 4 Predict → prescribe → confirm | predicted vs realised gain; one real-data (pyrazine TRPES) check | not started |
| 5 Paper | Digital Discovery / JCTC benchmark + design paper | outline only (`paper/`) |

Rules that carry over from the gate to every phase: register before running; every number from a
manifest written by a script; label (a)/(b)/(c); never tune to hit a target; no un-sourced data.
