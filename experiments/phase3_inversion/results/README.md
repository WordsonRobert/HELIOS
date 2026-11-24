# Phase 3 results — NONE YET

**Nothing here has been run. No number in this folder is a result.**

Expected artefacts: `runs/<method>/<molecule>/<axis-setting>/seed<k>.json`, `ablation_table.csv`,
one figure per ablation axis (noise, window, initial states, mismatch), and a compute-accounting
table (simulations + training + inference, so amortised methods are charged for their training).

| method | molecule | noise | window | λ error | γ error | FRHM | held-out dyn. error | coverage |
|---|---|---|---|---|---|---|---|---|
| adam | pyrazine_3mode_sd1988 | 1% | 0–200 fs | — | — | — | — | n/a |
| npe | pyrazine_3mode_sd1988 | 1% | 0–200 fs | — | — | — | — | — |

Hypotheses (to test, not results): natural-gradient / LM converge in fewer evaluations than
Adam on sloppy directions; no method recovers directions the atlas marks as null; FRHM ranks
recovered Hamiltonians by held-out dynamics error better than Euclidean/Frobenius **only** at
small Δθ (local metric), which G5 will quantify first.
