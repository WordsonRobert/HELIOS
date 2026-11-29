/-
HeliosTheory/Conjectures.lean — open problems, stated as `Prop`s (block G of THEOREMS.md).

These are NOT claimed true. They are precise targets. A prover who settles one should either
(a) prove `theorem G?_holds : G? ...` in a new file, or
(b) prove its negation with an explicit counterexample and record the correction in THEOREMS.md.
Both outcomes are publishable results for the paper's theory section.
-/
import HeliosTheory.Design
import HeliosTheory.Dynamics

open Matrix Complex Filter Topology

noncomputable section

namespace Helios

namespace VibronicModel

variable {n P N T : ℕ}

/-- G1. GENERIC SUFFICIENCY OF SYMMETRY BREAKING (converse of F5).
Formal part (below): if some moment derivative is nonzero, the set of times at which the
direction is invisible is finite on every bounded interval. This should follow from D6 + D7
(analytic, not identically zero ⇒ isolated zeros) — prove it as a corollary.
Open part (the real research question, to be stated by the prover): give a checkable condition on
(S-parity decomposition of ψ₀, the odd generator Gᵢ, H) that GUARANTEES the antecedent, i.e. that
breaking the parity of the initial state generically restores information about Gᵢ. -/
def G1_symmetryBreakingSuffices (M : VibronicModel n P N) (i : Fin P) (θ : Fin P → ℝ) : Prop :=
  (∃ k < 4 * n ^ 2, ∃ a, deriv (fun s : ℝ => M.popMoment a (θ + s • Pi.single i 1) k) 0 ≠ 0) →
    ∀ t₀ t₁ : ℝ, t₀ < t₁ → {t ∈ Set.Icc t₀ t₁ | ∀ a, M.dpop a t θ i = 0}.Finite

/-- G2. QUADRATIC ONSET at a parity-null point. Under the C4 hypotheses, the Fisher information
about the odd parameter grows quadratically away from θᵢ = 0:
I_ii(θ + s eᵢ) = c s² + O(s⁴) with c ≥ 0 given by second derivatives of the populations.
Practical meaning: γ is weakly identifiable for small but nonzero γ*, with an information
scaling the design phase can exploit. -/
def G2_quadraticOnset (M : VibronicModel n P N) (ts : Fin T → ℝ)
    (W : Matrix (Fin (N * T)) (Fin (N * T)) ℝ) (i : Fin P) (θ : Fin P → ℝ) : Prop :=
  θ i = 0 →
    ∃ c ≥ 0, ∃ C, ∃ ε > 0, ∀ s, |s| < ε →
      |fimAt W (M.obs ts) (θ + s • Pi.single i 1) i i - c * s ^ 2| ≤ C * s ^ 4

/-- G3. CERTIFIED FRHM RANKING RADIUS. Combining B9 and D5: for directions v, w with
frhm(v) − frhm(w) = δ > 0, the dynamical ranking agrees with the FRHM ranking for all step sizes
ε < δ / (C · L_max · max(‖v‖,‖w‖)²) with L_max = 4 t_max² (Σ‖Gᵢ‖)² · √(N·T).
Prove the explicit inequality; the exact constant is part of the result. -/
def G3_certifiedRadius (M : VibronicModel n P N) (ts : Fin T → ℝ) : Prop :=
  sorry

/-- G4. WINDOW MONOTONICITY. With nested time grids (ts ⊆ ts'), the Fisher matrix is Loewner-
monotone (true by F1 and A9, essentially), and the *rank* saturates: there exists T* beyond which
adding times never increases the rank (true by D6/D7 — the all-time null space is reached at a
finite window). State and prove the explicit saturation bound T* in terms of n. -/
def G4_rankSaturation (M : VibronicModel n P N) (θ : Fin P → ℝ) : Prop :=
  sorry

/-- G5. COMMON-MODE κ IS IDENTIFIABLE (refutes the draft hypothesis H2.2 in
experiments/phase2_atlas/REGISTRATION_DRAFT.md). A common shift κ₁ = κ₂ = c on a tuning mode is
unitarily equivalent (displacement by −c/ω) to the unshifted model *with a displaced initial
wavepacket*; since ψ₀ is not displaced, populations change generically. Formalise: the
displacement unitary maps H(κ+c) to H(κ) + const + (λ-terms if the mode also couples), and show
∂_c p ≢ 0 under a non-degeneracy condition. -/
def G5_commonModeKappaIdentifiable : Prop :=
  sorry

/-- G6. LEVENBERG–MARQUARDT CONVERGENCE WITH NULL DIRECTIONS. Under a local error-bound condition
(Yamashita–Fukushima 2001), LM converges quadratically to the *set* of minimisers even when
I(θ*) is singular, and (by E4) its limit has the same null-coordinates as θ₀. Formalise the
convergence-to-the-manifold statement. -/
def G6_LMConvergesToFiber : Prop :=
  sorry

end VibronicModel

end Helios
