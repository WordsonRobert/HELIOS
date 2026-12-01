# Paper outline (working title)

**"Which vibronic-Hamiltonian parameters can a time-resolved experiment determine? A pre-registered Fisher-identifiability benchmark with machine-checked theory"**

Target: JCTC (method + benchmark) or Digital Discovery.

**Claim structure:** the theory explains why parameters are or aren't identifiable, and the benchmark is the evidence that it holds in real vibronic dynamics. Each section pairs a theorem with a gate.

1. **Introduction.** The inverse problem for LVC/KDC Hamiltonians, and how this work differs from Hamiltonian identification in general (Burgarth & Yuasa 2012; Zhang & Sarovar 2014) and from sloppy-model information geometry (Transtrum et al. 2011).
2. **A reference you can trust (G1–G3).** The exact Fock-basis propagator, independently checked; two published pyrazine models reproduced. The SO₂ triplet-yield discrepancy (0.361 vs 0.31) is reported as a finding.
3. **A Fisher matrix you can trust (G4).** Tangent-linear vs FD vs autograd vs a finer basis vs an independent integrator. Both G4S verdicts (R4 BLOCKED; amended) are reported side by side.
4. **Fisher geometry vs real dynamics (G5 + B6/B7/B9).** ρ and FRHM/D_dyn against ε, the breakdown scale, and which directions break first. Compared with the certified radius from B9 (+ D5).
5. **Why parameters vanish: symmetry (G4S + C6; G6 + C4/C5).** The decoupled block, an exact zero confirmed in SO₂. The parity rule for γ q_c²σ_x at γ* = 0, with **symmetry-breaking controls** (|S1⟩+|S2⟩, coherent displacement, Re ρ₁₂) showing the zero disappears, quantified. Also first-order vs global non-identifiability: sign vs magnitude (conjecture G2).
6. **What optimisers do on invisible directions (E3–E5).** The theorems, plus a small numerical demonstration on the validated model: GD and LM stay put, Adam drifts.
7. **Which measurement fixes it (F3, F5).** The resolution criterion and symmetry-breaking necessity, with predicted CRB gains for the G6 controls.
8. **Limitations.** Small or reduced models only (the Fock basis scales as n^M). Populations as the main observable. Local metric.

SI: the full REGISTRATION history and gate report, every manifest, environment provenance, and the Lean scoreboard plus axiom report.

**Acknowledgements (draft).** We acknowledge the National Supercomputing Mission (NSM) for providing computing resources of "PARAM Rudra" at S. N. Bose National Centre for Basic Sciences (SNBNCBS), Kolkata, which is implemented by C-DAC and supported by the Ministry of Electronics and Information Technology (MeitY) and the Department of Science and Technology (DST), Government of India. The G5 and G6 gate runs and the G4 R6 scaling check were run there (account `iiser_kolkata`). *Check this wording against the centre's required acknowledgement text before submission.*
