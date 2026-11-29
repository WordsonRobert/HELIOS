/-
HeliosTheory/Quantum.lean — the quantum model the benchmark actually simulates.

A (truncated, finite-dimensional) vibronic Hamiltonian that is *affine-linear in the parameters*:
    H(θ) = H₀ + Σᵢ θᵢ Gᵢ ,     Gᵢ = ∂H/∂θᵢ  (fixed Hermitian matrices)
This matches helios/linear_param.py exactly: every LVC/QVC parameter (E, κ, λ, γ) enters linearly;
frequencies ω are fixed inside H₀.

Dynamics: U(t, θ) = exp(−i t H(θ)), state ψ(t) = U ψ₀,
population of "state a":  p_a(t, θ) = Re ⟨ψ(t), Π_a ψ(t)⟩  for an orthogonal projector Π_a
(diabatic electronic state a ⊗ identity on vibrations).
Observation vector: populations at a finite time grid t₁..t_T, flattened to ℝ^(N·T).

NOTE ON MATRIX EXPONENTIAL API: Mathlib's `NormedSpace.exp` has changed signature across versions
(`NormedSpace.exp 𝕂 x` vs `NormedSpace.exp x`). Use whatever the pinned Mathlib (v4.31.0-rc1)
provides; adjust *only* that syntax, never the mathematical content (PROOF_GUIDE.md §2).
-/
import HeliosTheory.Setup

open Matrix Complex

noncomputable section

namespace Helios

/-- A finite-dimensional parametrised vibronic model with population observables. -/
structure VibronicModel (n P N : ℕ) where
  H0 : Matrix (Fin n) (Fin n) ℂ
  G : Fin P → Matrix (Fin n) (Fin n) ℂ
  H0_herm : H0.IsHermitian
  G_herm : ∀ i, (G i).IsHermitian
  /-- population projectors Π_a -/
  proj : Fin N → Matrix (Fin n) (Fin n) ℂ
  proj_herm : ∀ a, (proj a).IsHermitian
  proj_idem : ∀ a, proj a * proj a = proj a
  /-- initial state (normalised) -/
  ψ0 : Fin n → ℂ
  ψ0_norm : (star ψ0 ⬝ᵥ ψ0) = 1

namespace VibronicModel

variable {n P N T : ℕ} (M : VibronicModel n P N)

/-- H(θ) = H₀ + Σ θᵢ Gᵢ. -/
def ham (θ : Fin P → ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  M.H0 + ∑ i, ((θ i : ℂ)) • M.G i

/-- U(t, θ) = exp(−i t H(θ)). (ħ = 1; the code's ħ = 0.6582 eV·fs is a unit choice.) -/
def prop (θ : Fin P → ℝ) (t : ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  NormedSpace.exp ((-(Complex.I * (t : ℂ))) • M.ham θ)

/-- ψ(t, θ) = U(t, θ) ψ₀. -/
def state (θ : Fin P → ℝ) (t : ℝ) : Fin n → ℂ :=
  M.prop θ t *ᵥ M.ψ0

/-- p_a(t, θ) = Re ⟨ψ(t), Π_a ψ(t)⟩. -/
def pop (a : Fin N) (t : ℝ) (θ : Fin P → ℝ) : ℝ :=
  (star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ M.state θ t)).re

/-- Observation map on a time grid `ts`: all populations at all grid times, flattened. -/
def obs (ts : Fin T → ℝ) : (Fin P → ℝ) → (Fin (N * T) → ℝ) :=
  fun θ k => M.pop (finProdFinEquiv.symm k).1 (ts (finProdFinEquiv.symm k).2) θ

end VibronicModel

/-- Two-level Pauli matrices used for diabatic two-state models. -/
def σz : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
def σx : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]

end Helios
