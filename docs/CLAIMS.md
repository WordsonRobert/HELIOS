# What HELIOS can and cannot claim (as of 2026-11-29)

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
| From ¹B1, all 7 ¹A1/¹B2-block parameters of the SO₂ singlet subset have exactly zero Jacobian columns (tangent-linear, every basis rung) | (b); explained by the decoupled-block theorem C6 (a)\* | manifest/g4.json; theory/ C6 |
| FRHM = first-order dynamical distance; finite-family rankings agree for small steps; explicit second-order bound | (a)\* | theory/ B6–B9 |
| An S-odd generator has a zero Fisher row and column at θᵢ = 0 (parity selection rule); for S = R⊗σz, q_c²σ_x is odd and q_cσ_x is even | (a)\* | theory/ C4, C4′, C5 |
| GD and LM conserve global-null coordinates; Adam does not | (a)\* | theory/ E3–E5 |
| An added experiment never increases the CRB; it resolves a null iff it sees it; a symmetric experiment cannot resolve an S-odd parameter | (a)\* | theory/ F1–F3, F5 |
| The G7 Lean files (`theory/HeliosLean`) prove only: a Hermitian δH commuting with the observable set is c·𝟙 | (a) | §G7 |

## Cannot claim (yet, or at all)

| claim | why not |
|---|---|
| "G4 PASS" | G4 is BLOCKED under R4 as registered. Any amended verdict must be reported next to it. |
| The G4S FD residue is round-off | (c) until the registered 1/h-scaling check runs |
| γ is unidentifiable *in pyrazine* at γ* = 0 | The theorem is formalised; G6 has not run. G6 must also show that breaking the symmetry restores I_γγ. |
| Zero Fisher information means γ has no effect | False in general: P(γ) = P(0) + a(t)γ² + O(γ⁴) is allowed. Only the sign is invisible to first order (conjecture G2 makes this quantitative). |
| Anything from the G7 files about γ | They contain no γ, no coordinates and no dynamics |
| Any FIM-derived number from the old `core/fisher.py` (old SO₂ I_eff ranking, κ(1a1) degeneracy) | Different object (frozen-nuclei average, G4 method 4). Only the ¹B2-block zero has been reproduced, by the validated FIM. |
| FRHM ρ = 0.435 (old Table 1) | untested 3D code on a near-inert ab initio Hamiltonian; G5 reruns it |
| FRHM is a new distance | It is the local Fisher–Rao/Mahalanobis metric (Transtrum, Machta & Sethna 2011). Claim only its vibronic specialisation, validation and guarantees. |
| First Fisher or identifiability study of quantum dynamics | Prior work includes Burgarth & Yuasa, PRL 108, 080502 (2012) and Zhang & Sarovar, PRL 113, 080401 (2014); position against these |
| Any atlas, inversion or design-loop result | Not run; that scaffolding is on the `scaffold-phase2-4` branch |
