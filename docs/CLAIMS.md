# What HELIOS can and cannot claim (as of 2026-12-01, Phase 1 closed)

Labels, the same as in the gate report:
- **(a)** proven, or exactly verified;
- **(b)** numerically validated within a pre-registered tolerance;
- **(c)** conjectured or untested.

Lean results are written as "(a)\*" until an independent clean `lake build` and `#print axioms` pass (see `theory/STATUS.md`).

## Can claim now

| claim | label | evidence |
|---|---|---|
| The old training data were frozen: the old propagator evaluated H at fixed Q = 0, where every interstate coupling vanishes | (b) | GATE_REPORT §G1.1, manifest/g1.json |
| The Fock-basis reference propagator agrees with an independent split-operator to ~1e-7 and passes the exact limits | (b) | §G1.2–G1.6 |
| Two published pyrazine results are reproduced within tolerance (Worth 1996 4-mode MCTDH; Schneider & Domcke 1988 3-mode exact) | (b) | §G3, manifest/g3.json |
| SO₂ LVC(MR-CISD): ¹B1/¹A2 inversion time 11.349 fs vs published 11.5 ± 0.5 | (b) | §G2 |
| SO₂ LVC(MR-CISD): the converged triplet yield at 700 fs is 0.361, vs published MCTDH 0.31 (outside ±0.015) | (b); why they differ is (c), since the paper gives no MCTDH convergence data | §G2 |
| The tangent-linear FIM agrees with FD, autograd, a finer basis and an independent integrator on pyrazine (G4P) | (b) | manifest/g4.json, G4P PASS |
| G4 is **PASS under the post-result amendment R6** and **BLOCKED under R4**; both verdicts are reported together | (b) | benchmark/manifest/g4_amended.json (R6) and benchmark/manifest/g4.json (R4); GATE_REPORT §G4 |
| The G4S split-operator FD residue on the 7 null columns is round-off: E_J·h ≈ constant, slopes of log E_J on log h −1.06 (eps_1A1) and −0.96 (kappa_1A1_mode7), max\|Δp\| ≤ 1.4e-13 | (b) | benchmark/manifest/g4_amended.json (scaling_iii) |
| FRHM ranks small parameter moves as the true dynamics do: on pyrazine G4P, Spearman ρ = 0.999998 / 0.999986 and median FRHM/D_dyn = 1.000013 / 0.999976 at ε = 1e-4 / 3e-4 (G5 PASS) | (b) | benchmark/manifest/g5.json |
| The FRHM/dynamics agreement breaks down at ε = 0.1 (ρ = 0.858); the second-order term reaches 1 % of ‖Jδ‖ at ε ≈ 2.8e-3 and 10 % at ε ≈ 2.8e-2; the directions that break first are dominated by λ_10a | descriptive (b) | benchmark/manifest/g5.json, benchmark/manifest/g5_analysis.json |
| With an off-diagonal γQ_10a²σ_x added to pyrazine G4P at γ* = 0, I_γγ = 0 exactly for \|S2⟩, \|S1⟩ and \|S2⟩\|1⟩_10a populations and the \|S2⟩ autocorrelation (tangent-linear 0.0; FD Δy = 0 at all 11 steps) | (b); the mechanism (Π selection rule) (a)\* | benchmark/manifest/g6.json; theory/ C4, C5 |
| Breaking the Π symmetry restores I_γγ: superposition 2.9e5, coherent displacement along ν10a 6.5e6, Re ρ₁₂ 4.6e7 (FD = TL to ≤ 3e-9); all 7 G6 case predictions confirmed | (b) | benchmark/manifest/g6.json |
| The current `core/hamiltonian.py` drops γ (∂H/∂γ ≡ 0), so any I_γγ = 0 from it is a parameterisation artefact | (a) by source inspection | benchmark/manifest/g6_generator.json |
| From ¹B1, all 7 ¹A1/¹B2-block parameters of the SO₂ singlet subset have exactly zero Jacobian columns (tangent-linear, every basis rung) | (b); explained by the decoupled-block theorem C6 (a)\* | manifest/g4.json; theory/ C6 |
| FRHM = first-order dynamical distance; finite-family rankings agree for small steps; explicit second-order bound | (a)\* | theory/ B6–B9 |
| An S-odd generator has a zero Fisher row and column at θᵢ = 0 (parity selection rule); for S = R⊗σz, q_c²σ_x is odd and q_cσ_x is even | (a)\* | theory/ C4, C4′, C5 |
| GD and LM conserve global-null coordinates; Adam does not | (a)\* | theory/ E3–E5 |
| An added experiment never increases the CRB; it resolves a null iff it sees it; a symmetric experiment cannot resolve an S-odd parameter | (a)\* | theory/ F1–F3, F5 |
| The G7 Lean files (`theory/HeliosLean`) prove only: a Hermitian δH commuting with the observable set is c·𝟙 | (a) | §G7 |

## Cannot claim (yet, or at all)

| claim | why not |
|---|---|
| "G4 PASS" without qualification | G4 is BLOCKED under R4 as registered and PASS only under the post-result amendment R6; always report both. |
| γ is unidentifiable *in pyrazine* in general | Only for Π-symmetric starts and Π-even observables, at γ* = 0, in the G4P model with γ added (G6). Published pyrazine models have no off-diagonal γ term (it is symmetry-forbidden), and Π-breaking experiments see γ. |
| I_γγ ∝ γ*² (conjecture G2) | Not met over the four registered γ* (slope 1.07; descriptive). Quadratic only over the three smallest γ* (slope 1.85), read after the result. |
| Zero Fisher information means γ has no effect | False in general: P(γ) = P(0) + a(t)γ² + O(γ⁴) is allowed. Only the sign is invisible to first order (conjecture G2 makes this quantitative). |
| Anything from the G7 files about γ | They contain no γ, no coordinates and no dynamics |
| Any FIM-derived number from the old `core/fisher.py` (old SO₂ I_eff ranking, κ(1a1) degeneracy) | Different object (frozen-nuclei average, G4 method 4). Only the ¹B2-block zero has been reproduced, by the validated FIM. |
| FRHM ρ = 0.435 (old Table 1) | untested 3D code on a near-inert ab initio Hamiltonian; its rerun was deferred in R5 and has not been done |
| FRHM is a new distance | It is the local Fisher–Rao/Mahalanobis metric (Transtrum, Machta & Sethna 2011). Claim only its vibronic specialisation, validation and guarantees. |
| First Fisher or identifiability study of quantum dynamics | Prior work includes Burgarth & Yuasa, PRL 108, 080502 (2012) and Zhang & Sarovar, PRL 113, 080401 (2014); position against these |
| Any atlas, inversion or design-loop result | Not run; that scaffolding is on the `scaffold-phase2-4` branch |
