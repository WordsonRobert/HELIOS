# What the project can and cannot claim (as of the repo snapshot)

Labels (same as the gate report): **(a)** proven / exactly verified · **(b)** numerically
validated within a stated, pre-registered tolerance · **(c)** conjectured or untested.

## Can claim now
| claim | label | evidence |
|---|---|---|
| The old training data were frozen because the old propagator evaluated H at fixed Q = 0, where every interstate coupling vanishes | (b) | benchmark/GATE_REPORT.md §G1.1, manifest/g1.json |
| The new reference propagator (Fock basis, exact) agrees with an independent split-operator to ~1e-7 and passes exact limits | (b) | §G1.2–G1.6 |
| Two published pyrazine MCTDH/exact results are reproduced within tolerance (Worth 1996 4-mode; Schneider & Domcke 1988 3-mode) | (b) | §G3, manifest/g3.json |
| SO2 LVC(MR-CISD): ¹B1/¹A2 inversion time 11.349 fs vs published 11.5 fs (within ±0.5) | (b) | §G2 |
| SO2 LVC(MR-CISD): converged triplet yield at 700 fs is 0.361 vs published MCTDH 0.31 (outside ±0.015) | (b) | §G2; why the published value differs is (c) — the paper states no MCTDH convergence data |
| The Lean files compile with no `sorry`, using only standard axioms | (a) | §G7 |
| What the Lean theorems say: a Hermitian δH commuting with the stated observable set is c·I (a global energy shift) | (a) | §G7 |

## Cannot claim (yet, or at all)
| claim | why not |
|---|---|
| "Lean-verified: γ is structurally unidentifiable (I_γγ = 0)" | **False as stated.** The Lean theorems contain no γ, no nuclear coordinates and no dynamics; the Fisher-null ⇔ commutation step is assumed, not proved. G6 will test the γ question numerically. |
| Any FIM-derived result from the old `core/fisher.py` (SO2 I_eff ranking, "S3 block exactly unidentifiable", κ(1a1) degeneracy, I_γγ = 0) | old FIM used frozen-nuclei propagation — UNVERIFIED pending G4/G5 |
| FRHM Spearman ρ = 0.435 (old Table 1) means anything about FRHM | computed on an untested 3D code and a near-inert ab initio Hamiltonian; G5 reruns it |
| FRHM is a new distance | it is the local Fisher-Rao / Mahalanobis metric; claim only its vibronic specialisation + validation |
| Any Phase 2–4 number | nothing has been run; every results/ folder is a placeholder |
