/-
HeliosTheory/Setup.lean — shared definitions.

Everything is finite-dimensional and matches the code in helios/ and benchmark/helios_ref:
  * parameters θ : Fin P → ℝ           (LVC/QVC couplings κ, λ, γ, energies E)
  * observations y(θ) : Fin m → ℝ       (populations at T times × N states, flattened)
  * noise: Gaussian with precision matrix W = Σ⁻¹ (positive definite)
  * Jacobian J(θ) = matrix of the Fréchet derivative of y at θ
  * Fisher information I(θ) = Jᵀ W J

STATUS: statements only. Nothing here has been compiled yet (see PROOF_GUIDE.md §0).
-/
import Mathlib

open Matrix

noncomputable section

namespace Helios

variable {m P : ℕ}

/-- Weighted quadratic form `rᵀ W r` (squared Mahalanobis length for precision matrix `W`). -/
def wquad (W : Matrix (Fin m) (Fin m) ℝ) (r : Fin m → ℝ) : ℝ :=
  r ⬝ᵥ (W *ᵥ r)

/-- Weighted norm `sqrt (rᵀ W r)`. -/
def wnorm (W : Matrix (Fin m) (Fin m) ℝ) (r : Fin m → ℝ) : ℝ :=
  Real.sqrt (wquad W r)

/-- Fisher information of a linear(ised) Gaussian model with Jacobian `J` and precision `W`. -/
def fim (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ) :
    Matrix (Fin P) (Fin P) ℝ :=
  Jᵀ * W * J

/-- Jacobian matrix of a map `y : ℝ^P → ℝ^m` at `θ` (columns = partial derivatives). -/
def jac (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ : Fin P → ℝ) : Matrix (Fin m) (Fin P) ℝ :=
  LinearMap.toMatrix' (fderiv ℝ y θ : (Fin P → ℝ) →ₗ[ℝ] (Fin m → ℝ))

/-- Fisher information of the observation map `y` at `θ`. -/
def fimAt (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ : Fin P → ℝ) :
    Matrix (Fin P) (Fin P) ℝ :=
  fim W (jac y θ)

/-- A direction `v` is a *null direction* of `y` at `θ` if the directional derivative vanishes. -/
def IsNullDir (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ v : Fin P → ℝ) : Prop :=
  jac y θ *ᵥ v = 0

/-- A *global* null direction: null at every parameter value. -/
def IsGlobalNullDir (y : (Fin P → ℝ) → (Fin m → ℝ)) (v : Fin P → ℝ) : Prop :=
  ∀ θ, IsNullDir y θ v

/-- The FRHM (Fisher-Relative Hamiltonian Metric) length of a parameter displacement `v`
with respect to a Fisher matrix `I`: `sqrt (vᵀ I v)`.
PRIOR ART: this is the local (second-order) Fisher–Rao / Mahalanobis length; the paper must
cite it as such and claim only the vibronic specialisation + its validation. -/
def frhm (I : Matrix (Fin P) (Fin P) ℝ) (v : Fin P → ℝ) : ℝ :=
  Real.sqrt (v ⬝ᵥ (I *ᵥ v))

/-- Finite-difference "dynamical distance" used in gate G5: weighted norm of the change in
observations when moving from `θ` to `θ + v`. -/
def dyn (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ v : Fin P → ℝ) : ℝ :=
  wnorm W (y (θ + v) - y θ)

end Helios
