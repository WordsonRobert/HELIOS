# What the project can and cannot claim (as of 2026-11-29)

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
| The Fisher matrix by tangent-linear agrees with FD, autograd, a finer basis and an independent integrator on pyrazine (G4P) | (b) | manifest/g4.json, G4P PASS |
| On the SO₂ singlet subset from ¹B1, all 7 ¹A1/¹B2-block parameters have exactly zero Jacobian columns (tangent-linear, every basis rung) | (b); (a) once Lean C6 is proved | manifest/g4.json; theory/ C6 |
| G4S's failed bar is FP64 round-off (E_J ∝ 1/h) | (c) until the registered 1/h-scaling check runs | manifest/g4.json, independent.J_ind_columns |
| FRHM equals the local dynamical distance to first order; rankings agree for small enough steps; explicit second-order bound | (a) pending independent `lake build` + `#print axioms` | theory/Metric.lean (B6–B9) |
| GD/LM never change global-null coordinates; Adam does | (a) pending re-verification | theory/Optimization.lean (E3–E5) |
| Adding an experiment never increases the CRB; it resolves a null iff it sees it | (a) pending re-verification | theory/Design.lean (F1–F3) |
| The `frhm_LEAN` files compile with no `sorry`, using only standard axioms | (a) | §G7 |
| What the Lean theorems say: a Hermitian δH commuting with the stated observable set is c·I (a global energy shift) | (a) | §G7 |

## Cannot claim (yet, or at all)
| claim | why not |
|---|---|
| "Lean-verified: γ is structurally unidentifiable (I_γγ = 0)" | **False as stated.** The Lean theorems contain no γ, no nuclear coordinates and no dynamics; the Fisher-null ⇔ commutation step is assumed, not proved. G6 will test the γ question numerically. |
| Any FIM-derived result from the old `core/fisher.py` (SO2 I_eff ranking, κ(1a1) degeneracy, I_γγ = 0) | the old FIM used frozen-nuclei propagation, a different object (G4 method 4). The "¹B2 block exactly unidentifiable" result is now reproduced by the validated FIM (above); the rest remain UNVERIFIED |
| "G4 PASS" | G4 is BLOCKED under R4 as registered. Any amended verdict must be reported next to it |
| Any C4/C6/D-block theorem as proved | still `sorry` in theory/ |
| FRHM Spearman ρ = 0.435 (old Table 1) means anything about FRHM | computed on an untested 3D code and a near-inert ab initio Hamiltonian; G5 reruns it |
| FRHM is a new distance | it is the local Fisher-Rao / Mahalanobis metric; claim only its vibronic specialisation + validation |
| Any Phase 2–4 number | nothing has been run; every results/ folder is a placeholder |
