/-
HeliosTheory/FisherInfo.lean — algebraic properties of the Fisher information.

Block A of THEOREMS.md (A1–A9). All are linear algebra over ℝ; these are the foundation every
other block uses, so prove them first.
-/
import HeliosTheory.Setup

open Matrix

noncomputable section

namespace Helios

variable {m m₁ m₂ P Q : ℕ}

/-- A1. The Fisher matrix is symmetric when the precision matrix is. -/
theorem fim_transpose (W : Matrix (Fin m) (Fin m) ℝ) (hW : Wᵀ = W)
    (J : Matrix (Fin m) (Fin P) ℝ) : (fim W J)ᵀ = fim W J := by
  simp [fim, Matrix.transpose_mul, hW, Matrix.mul_assoc]

/-- A2. Quadratic form of the Fisher matrix = weighted squared length of the linearised change
in the observations. -/
theorem fim_quadForm (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ)
    (v : Fin P → ℝ) : v ⬝ᵥ (fim W J *ᵥ v) = wquad W (J *ᵥ v) := by
  simp [fim, wquad, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    Matrix.vecMul_transpose]

/-- A3. Fisher matrix is positive semidefinite for a positive-definite precision. -/
theorem fim_posSemidef (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (J : Matrix (Fin m) (Fin P) ℝ) : (fim W J).PosSemidef := by
  simpa [fim, Matrix.conjTranspose_eq_transpose_of_trivial] using
    hW.posSemidef.conjTranspose_mul_mul_same J

/-- A4. Kernel characterisation: `I v = 0 ↔ J v = 0`. The null space of the Fisher matrix is
exactly the set of parameter directions that do not change the observations to first order. -/
theorem fim_mulVec_eq_zero_iff (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (J : Matrix (Fin m) (Fin P) ℝ) (v : Fin P → ℝ) :
    fim W J *ᵥ v = 0 ↔ J *ᵥ v = 0 := by
  constructor
  · intro h
    by_contra hn
    have hp : 0 < wquad W (J *ᵥ v) := by
      simpa [wquad] using hW.dotProduct_mulVec_pos hn
    have hq : wquad W (J *ᵥ v) = 0 := by
      rw [← fim_quadForm, h, dotProduct_zero]
    linarith
  · intro h
    simp [fim, ← Matrix.mulVec_mulVec, h]

/-- A5. Quadratic form vanishes iff the vector is in the kernel (PSD matrices). -/
theorem posSemidef_quad_eq_zero_iff {I : Matrix (Fin P) (Fin P) ℝ} (hI : I.PosSemidef)
    (v : Fin P → ℝ) : v ⬝ᵥ (I *ᵥ v) = 0 ↔ I *ᵥ v = 0 := by
  simpa using hI.dotProduct_mulVec_zero_iff v

/-- A6. Reparametrisation covariance: if `θ = g(φ)` with Jacobian `A = Dg`, then the Fisher
matrix in the new coordinates is `Aᵀ I A`. (Linear-algebra form.) -/
theorem fim_reparam (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ)
    (A : Matrix (Fin P) (Fin Q) ℝ) : fim W (J * A) = Aᵀ * fim W J * A := by
  simp [fim, Matrix.transpose_mul, Matrix.mul_assoc]

/-- A7. Rank (hence the number of identifiable directions) is invariant under invertible
reparametrisation. This is the "Proposition 1" of the old workshop plan: no smooth bijective
reparametrisation can create or destroy identifiable directions. -/
theorem rank_fim_reparam (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ)
    (A : Matrix (Fin P) (Fin P) ℝ) (hA : IsUnit A.det) :
    (fim W (J * A)).rank = (fim W J).rank := by
  rw [fim_reparam, Matrix.rank_mul_eq_left_of_isUnit_det _ _ hA,
    Matrix.rank_mul_eq_right_of_isUnit_det _ _ (by simpa using hA)]

/-- A8. Chain rule at the level of maps: Jacobian of a composite. -/
theorem jac_comp (y : (Fin P → ℝ) → (Fin m → ℝ)) (g : (Fin Q → ℝ) → (Fin P → ℝ))
    (φ : Fin Q → ℝ) (hy : DifferentiableAt ℝ y (g φ)) (hg : DifferentiableAt ℝ g φ) :
    jac (y ∘ g) φ = jac y (g φ) * jac g φ := by
  unfold jac
  rw [fderiv_comp φ hy hg]
  exact LinearMap.toMatrix'_comp _ _

/-- A8'. Hence the Fisher matrix transforms covariantly under smooth reparametrisation. -/
theorem fimAt_comp (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ))
    (g : (Fin Q → ℝ) → (Fin P → ℝ)) (φ : Fin Q → ℝ)
    (hy : DifferentiableAt ℝ y (g φ)) (hg : DifferentiableAt ℝ g φ) :
    fimAt W (y ∘ g) φ = (jac g φ)ᵀ * fimAt W y (g φ) * jac g φ := by
  simp [fimAt, jac_comp y g φ hy hg, fim_reparam]

/-- A9. Additivity over independent experiments: stacking two experiments with independent
noise adds their Fisher matrices. (`Matrix.fromBlocks`, `Matrix.fromRows` model the stacking.) -/
theorem fim_stack (W₁ : Matrix (Fin m₁) (Fin m₁) ℝ) (W₂ : Matrix (Fin m₂) (Fin m₂) ℝ)
    (J₁ : Matrix (Fin m₁) (Fin P) ℝ) (J₂ : Matrix (Fin m₂) (Fin P) ℝ) :
    (fromRows J₁ J₂)ᵀ * fromBlocks W₁ 0 0 W₂ * fromRows J₁ J₂ = fim W₁ J₁ + fim W₂ J₂ := by
  simp [fim, Matrix.transpose_fromRows, Matrix.fromCols_mul_fromBlocks,
    Matrix.fromCols_mul_fromRows]

/-- A10. Kernel of a sum of PSD matrices is the intersection of the kernels. Combined with A9:
an added experiment resolves a null direction `v` iff it sees `v` itself. -/
theorem posSemidef_add_mulVec_eq_zero_iff {I₁ I₂ : Matrix (Fin P) (Fin P) ℝ}
    (h₁ : I₁.PosSemidef) (h₂ : I₂.PosSemidef) (v : Fin P → ℝ) :
    (I₁ + I₂) *ᵥ v = 0 ↔ I₁ *ᵥ v = 0 ∧ I₂ *ᵥ v = 0 := by
  constructor
  · intro h
    have hs : (v ⬝ᵥ (I₁ *ᵥ v)) + (v ⬝ᵥ (I₂ *ᵥ v)) = 0 := by
      have hv := congr_arg (fun x => v ⬝ᵥ x) h
      simpa [Matrix.add_mulVec, dotProduct_add] using hv
    have hn₁ : 0 ≤ v ⬝ᵥ (I₁ *ᵥ v) := by
      simpa using h₁.dotProduct_mulVec_nonneg v
    have hn₂ : 0 ≤ v ⬝ᵥ (I₂ *ᵥ v) := by
      simpa using h₂.dotProduct_mulVec_nonneg v
    have hz₁ : v ⬝ᵥ (I₁ *ᵥ v) = 0 := by linarith
    have hz₂ : v ⬝ᵥ (I₂ *ᵥ v) = 0 := by linarith
    exact ⟨(posSemidef_quad_eq_zero_iff h₁ v).mp hz₁,
      (posSemidef_quad_eq_zero_iff h₂ v).mp hz₂⟩
  · rintro ⟨h₁v, h₂v⟩
    simp [Matrix.add_mulVec, h₁v, h₂v]

end Helios
