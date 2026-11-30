# Theory status, by result (2026-11-29)

Counts per file are in [`SCOREBOARD.md`](SCOREBOARD.md). It is regenerated from the sources by `tools/theory_scoreboard.py` (run automatically by `tools/sync_gate.sh`), so it cannot drift behind the code. This file gives the meaning of each result.

**Verification state.**
- "Complete" means the source has no `sorry`, and the proving session's `PROOF_LOG.md` reports that the file elaborated cleanly.
- Nobody has yet run an independent clean `lake build` with `#print axioms`.
- Until that run passes, cite these as "formalised, build pending", **not** as label (a).

## Complete

| Block | Results | What it gives the paper |
|---|---|---|
| A Fisher algebra (`FisherInfo`) | A1–A10 | Null directions are exactly ker I, independent of coordinates and units. Stacked experiments add their information. ker(I₁+I₂) = ker I₁ ∩ ker I₂. |
| B Metric (`Metric`) | B1–B10 | FRHM is a seminorm, zero exactly on ker I. **B6:** dyn(θ,εv)/ε → FRHM(v). **B7:** finite-family rankings agree for small ε. **B8:** the convergence is uniform on the unit sphere. **B9:** explicit second-order bound \|dyn − FRHM\| ≤ C·(L/2)·‖h‖². This is the theory behind G5. |
| C Symmetry (`Symmetry`) | C1, C1′ energy shift. C2 unitary invariance. C3 σz-conjugation. **C4/C4′ parity selection rule:** an S-odd generator has a zero Fisher row and column at θᵢ = 0. **C5:** LVC/QVC parity classification (qc²σx is odd, qcσx is even). **C6:** decoupled block. | The γ mechanism for G6. The **G4S result**: 7 exactly-zero columns, which is C6 applied to the SO₂ singlet subset. |
| E Optimisation (`Optimization`) | E1–E7 | GD and LM conserve global-null coordinates. **Adam does not** (explicit counterexample). Natural gradient is reparametrisation-invariant. A Fisher regulariser cannot remove a null. |
| F Design (`Design`) | F1–F6 | Information is Loewner-monotone. The CRB never increases. **F3:** an added experiment resolves a null iff it sees it. Ds information is monotone. **F5:** a symmetric experiment cannot resolve an S-odd parameter, so the prescription must break the symmetry. |
| Analysis library (`Duhamel`) | 23 lemmas | Variation of parameters and the Duhamel derivative of exp(t(X+sB)). Contractive-exponential bounds. **Krylov/Cayley–Hamilton:** in finite dimensions, an exponential orbit φ(e^{tT}x₀) vanishes identically ⇔ its first dim moments vanish ⇔ it vanishes on a nonempty open set. This is the abstract core of D6′/D7, still to be instantiated. |
| G7 legacy (`HeliosLean`, formerly `frhm_LEAN/`) | 35 lemmas | A Hermitian δH commuting with the observable set is c·𝟙, i.e. a global energy shift. **It is not a γ result.** See `LEGACY_G7.md`. |

## Open (13 `sorry`)

1. **D-block instantiation (`Dynamics.lean`, 9).** These connect the `Duhamel` lemmas to `VibronicModel`, in order:
   1. D2 `hasDerivAt_prop` ← `hasDerivAt_exp_param`;
   2. D3;
   3. D4/D4′, using `norm_duhamel_le` with unitarity;
   4. D5;
   5. D6/D6′ ← `analyticOnNhd_exp_orbit` and `exp_orbit_zero_of_zero_on_open`;
   6. **D7** ← `exp_orbit_zero_iff` on the lifted 2n-dimensional generator.

   Check the constant 4n² against the dimension that `exp_orbit_zero_iff` actually uses.
2. **G-block (`Conjectures.lean`, 4 placeholders).** The prover must first write the statements for G3 (certified radius = B9 + D5), G4, G5 (common-mode κ, which tests draft H2.2) and G6.
3. **Corollary still to add:** `so2_singlet_block_null`, C6 specialised to the G4S model. Once proved, the 7 zero columns become label (a).

## Links to the benchmark

| Gate | Theory | State |
|---|---|---|
| G4S zero columns (¹A1/¹B2 block, start ¹B1) | C6 | numerics (b); theorem formalised; corollary pending |
| G4S FD residue ∝ 1/h | — | interpretation (c) until the registered scaling check runs |
| G5 ρ → 1, FRHM/D_dyn → 1 | B6, B7, B9 | theorem formalised; G5 not run |
| G6 I_γγ = 0 at γ* = 0, nonzero after symmetry breaking | C4, C5, F5 | theorem formalised; G6 not run |
