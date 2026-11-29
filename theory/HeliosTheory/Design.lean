/-
HeliosTheory/Design.lean — theory behind "predict → prescribe → confirm" (block F of THEOREMS.md).

F1  adding an experiment never removes information (Loewner monotonicity)
F2  Cramér–Rao bound never increases when an experiment is added (inverse is antitone)
F3  RESOLUTION CRITERION: an added experiment resolves null direction v iff it sees v (J₂ v ≠ 0)
F4  Ds-information (Schur complement) is monotone — the design criterion is well-behaved
F5  SYMMETRY-BREAKING NECESSITY: under the parity hypotheses of C4, no symmetric experiment can
    resolve the odd parameter at θᵢ* = 0; the prescribed experiment MUST break the symmetry
    (non-symmetric initial state or observable). Pairs with conjecture G1 (sufficiency, generic).
F6  design gain is invariant under rescaling parameters (units don't change the prescription)
-/
import HeliosTheory.Symmetry
import HeliosTheory.FisherInfo

open Matrix
open scoped MatrixOrder Matrix.Norms.L2Operator

noncomputable section

namespace Helios

variable {P Q : ℕ}

/-- F1. Loewner monotonicity: I₁ ≼ I₁ + I₂ for PSD I₂. -/
theorem fim_le_add {I₁ I₂ : Matrix (Fin P) (Fin P) ℝ} (h₂ : I₂.PosSemidef) :
    (I₁ + I₂ - I₁).PosSemidef := by
  simpa using h₂

/-- F2. Cramér–Rao monotonicity: if I₁ ≻ 0 and I₂ ≽ 0 then (I₁+I₂)⁻¹ ≼ I₁⁻¹, i.e. every
linear functional of θ has a CRB variance that cannot increase when data are added. -/
theorem inv_add_le_inv {I₁ I₂ : Matrix (Fin P) (Fin P) ℝ} (h₁ : I₁.PosDef) (h₂ : I₂.PosSemidef) :
    (I₁⁻¹ - (I₁ + I₂)⁻¹).PosSemidef := by
  have htopZero {C : Matrix (Fin P) (Fin P) ℝ} (hC : C.PosSemidef) :
      (fromBlocks C 0 0 0 : Matrix (Fin P ⊕ Fin P) (Fin P ⊕ Fin P) ℝ).PosSemidef := by
    let X : Matrix (Fin P) (Fin P ⊕ Fin P) ℝ := fromCols 1 0
    have hx := hC.conjTranspose_mul_mul_same X
    convert hx using 1
    simp [X, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_fromCols,
      Matrix.fromRows_mul]
    simpa using (Matrix.fromCols_fromRows_eq_fromBlocks C 0 0 0).symm
  have hrepeat {A : Matrix (Fin P) (Fin P) ℝ} (hA : A.PosSemidef) :
      (fromBlocks A A A A).PosSemidef := by
    let X : Matrix (Fin P ⊕ Fin P) (Fin P) ℝ := fromRows 1 1
    have hx := hA.mul_mul_conjTranspose_same X
    convert hx using 1
    simp [X, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_fromRows,
      Matrix.fromRows_mul]
  have hsum : (I₁ + I₂).PosDef := h₁.add_posSemidef h₂
  have hfull : (fromBlocks (I₁ + I₂) I₁ I₁ I₁).PosSemidef := by
    have hadd := (htopZero h₂).add (hrepeat h₁.posSemidef)
    convert hadd using 1
    ext (i | i) (j | j) <;> simp [add_comm]
  letI := hsum.isUnit.invertible
  have hIherm : I₁ᴴ = I₁ := h₁.1
  have hfull' : (fromBlocks (I₁ + I₂) I₁ I₁ᴴ I₁).PosSemidef := by
    simpa only [hIherm] using hfull
  have hSchur : (I₁ - I₁ * (I₁ + I₂)⁻¹ * I₁).PosSemidef := by
    simpa only [hIherm] using (Matrix.PosDef.fromBlocks₁₁ I₁ I₁ hsum).mp hfull'
  have hcon := hSchur.conjTranspose_mul_mul_same I₁⁻¹
  have hinvherm : (I₁⁻¹)ᴴ = I₁⁻¹ := h₁.inv.1
  rw [hinvherm] at hcon
  have hdet : IsUnit I₁.det := I₁.isUnit_iff_isUnit_det.mp h₁.isUnit
  have hcancel : I₁⁻¹ * (I₁ * (I₁ + I₂)⁻¹) = (I₁ + I₂)⁻¹ := by
    rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hdet, Matrix.one_mul]
  simpa only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc,
    Matrix.nonsing_inv_mul _ hdet, Matrix.mul_nonsing_inv _ hdet,
    Matrix.one_mul, Matrix.mul_one, hcancel] using hcon

/-- F3. RESOLUTION CRITERION. For v in the kernel of the base experiment's Fisher matrix, the
combined experiment has v in its kernel iff the added experiment does. -/
theorem resolves_null_iff {I₁ I₂ : Matrix (Fin P) (Fin P) ℝ}
    (h₁ : I₁.PosSemidef) (h₂ : I₂.PosSemidef) (v : Fin P → ℝ) (hv : I₁ *ᵥ v = 0) :
    (I₁ + I₂) *ᵥ v ≠ 0 ↔ I₂ *ᵥ v ≠ 0 := by
  exact not_congr ((posSemidef_add_mulVec_eq_zero_iff h₁ h₂ v).trans (and_iff_right hv))

/-- Ds-information on the first block after profiling out the second (Schur complement),
for a Fisher matrix written in block form [[A, B], [Bᵀ, D]]. -/
def dsInfo (A : Matrix (Fin P) (Fin P) ℝ) (B : Matrix (Fin P) (Fin Q) ℝ)
    (D : Matrix (Fin Q) (Fin Q) ℝ) : Matrix (Fin P) (Fin P) ℝ :=
  A - B * D⁻¹ * Bᵀ

/-- F4. Monotonicity of the Schur complement in the Loewner order (D blocks positive definite):
if the full block matrix of experiment 1 is ≼ that of experiment 2, the Ds-information is too. -/
theorem dsInfo_mono (A₁ A₂ : Matrix (Fin P) (Fin P) ℝ) (B₁ B₂ : Matrix (Fin P) (Fin Q) ℝ)
    (D₁ D₂ : Matrix (Fin Q) (Fin Q) ℝ) (hD₁ : D₁.PosDef) (hD₂ : D₂.PosDef)
    (hle : (fromBlocks A₂ B₂ B₂ᵀ D₂ - fromBlocks A₁ B₁ B₁ᵀ D₁).PosSemidef) :
    (dsInfo A₂ B₂ D₂ - dsInfo A₁ B₁ D₁).PosSemidef := by
  letI := hD₁.isUnit.invertible
  letI := hD₂.isUnit.invertible
  have hA : (A₂ - A₁).IsHermitian := by
    have h := hle.1.submatrix (fun i : Fin P => Sum.inl i)
    change (A₂ - A₁).IsHermitian at h
    exact h
  have hQ : (B₂ * D₂⁻¹ * B₂ᵀ - B₁ * D₁⁻¹ * B₁ᵀ).IsHermitian :=
    (isHermitian_mul_mul_conjTranspose B₂ hD₂.inv.1).sub
      (isHermitian_mul_mul_conjTranspose B₁ hD₁.inv.1)
  have hS : dsInfo A₂ B₂ D₂ - dsInfo A₁ B₁ D₁ =
      (A₂ - A₁) - (B₂ * D₂⁻¹ * B₂ᵀ - B₁ * D₁⁻¹ * B₁ᵀ) := by
    ext i j
    simp [dsInfo]
    abel
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (hS ▸ hA.sub hQ) ?_
  intro x
  let y : Fin Q → ℝ := -((D₂⁻¹ * B₂ᵀ) *ᵥ x)
  have hdiff := hle.dotProduct_mulVec_nonneg (x ⊕ᵥ y)
  rw [Matrix.sub_mulVec, dotProduct_sub, Matrix.dotProduct_mulVec,
    Matrix.dotProduct_mulVec] at hdiff
  have h1 := Matrix.schur_complement_eq₂₂ A₁ B₁ x y hD₁.1
  have h2 := Matrix.schur_complement_eq₂₂ A₂ B₂ x y hD₂.1
  simp only [Matrix.conjTranspose_eq_transpose_of_trivial] at h1 h2
  have hz : (D₂⁻¹ * B₂ᵀ) *ᵥ x + y = 0 := by
    dsimp [y]
    simp
  rw [hz] at h2
  have hq1 : 0 ≤ star ((D₁⁻¹ * B₁ᵀ) *ᵥ x + y) ⬝ᵥ
      D₁ *ᵥ ((D₁⁻¹ * B₁ᵀ) *ᵥ x + y) := hD₁.posSemidef.dotProduct_mulVec_nonneg _
  rw [Matrix.dotProduct_mulVec] at hq1
  simp only [star_trivial, zero_vecMul, zero_dotProduct, zero_add] at h1 h2
  rw [Matrix.sub_mulVec, dotProduct_sub, Matrix.dotProduct_mulVec]
  dsimp [dsInfo] at h1 h2 ⊢
  simp only [star_trivial] at hdiff hq1 ⊢
  rw [Matrix.dotProduct_mulVec]
  linarith

/-- F6. Rescaling parameters by a positive diagonal matrix rescales CRB standard deviations by
the same factors, so the *ratio* CRB(base)/CRB(base+added) for each parameter is unit-free. -/
theorem crb_ratio_scale_invariant (I₁ I₂ : Matrix (Fin P) (Fin P) ℝ) (h₁ : I₁.PosDef)
    (h₂ : I₂.PosSemidef) (d : Fin P → ℝ) (hd : ∀ i, 0 < d i) (i : Fin P) :
    let Dm := Matrix.diagonal d
    ((Dm * I₁ * Dm)⁻¹ i i) / ((Dm * (I₁ + I₂) * Dm)⁻¹ i i) = (I₁⁻¹ i i) / ((I₁ + I₂)⁻¹ i i) := by
  dsimp only
  have hs : (I₁ + I₂).PosDef := h₁.add_posSemidef h₂
  have hbase : I₁⁻¹ i i ≠ 0 := ne_of_gt h₁.inv.diag_pos
  have hsum : (I₁ + I₂)⁻¹ i i ≠ 0 := ne_of_gt hs.inv.diag_pos
  have hdiag (A : Matrix (Fin P) (Fin P) ℝ) :
      ((Matrix.diagonal d * A * Matrix.diagonal d)⁻¹ i i) =
        (d i)⁻¹ * A⁻¹ i i * (d i)⁻¹ := by
    rw [Matrix.mul_inv_rev (Matrix.diagonal d * A) (Matrix.diagonal d),
      Matrix.mul_inv_rev (Matrix.diagonal d) A, Matrix.inv_diagonal]
    simp [Matrix.diagonal_mul, Matrix.mul_diagonal]
    have hdu : IsUnit d := Pi.isUnit_iff.mpr fun j => isUnit_iff_ne_zero.mpr (ne_of_gt (hd j))
    have hdinv : Ring.inverse d = fun j => (d j)⁻¹ := by
      rw [Ring.inverse_of_isUnit hdu]
      ext j
      simp [Units.val_inv_eq_inv_val]
    rw [hdinv]
    ring
  rw [hdiag I₁, hdiag (I₁ + I₂)]
  field_simp [hbase, hsum, ne_of_gt (hd i)]

namespace VibronicModel

variable {n P N T : ℕ}

/-- F5. SYMMETRY-BREAKING NECESSITY. If the base model M and an added experiment M₂ (same
Hamiltonian family, possibly different initial state / projectors / time grid) BOTH satisfy the
parity hypotheses of C4 with the same S for parameter i, then at θᵢ = 0 the combined Fisher matrix
still has eᵢ in its kernel. So a prescribed experiment that resolves an odd parameter must break
the symmetry in its initial state or observable. -/
theorem symmetric_experiment_cannot_resolve (M M₂ : VibronicModel n P N)
    (hsame : M.H0 = M₂.H0 ∧ M.G = M₂.G)
    (ts ts₂ : Fin T → ℝ) (W W₂ : Matrix (Fin (N * T)) (Fin (N * T)) ℝ)
    (_hW : W.PosDef) (_hW₂ : W₂.PosDef)
    (i : Fin P) (S : Matrix (Fin n) (Fin n) ℂ) (hS : S ∈ Matrix.unitaryGroup (Fin n) ℂ)
    (hH0 : S * M.H0 * Sᴴ = M.H0) (hGodd : S * M.G i * Sᴴ = -M.G i)
    (hGeven : ∀ j, j ≠ i → S * M.G j * Sᴴ = M.G j)
    (hP : ∀ a, S * M.proj a = M.proj a * S) (hP₂ : ∀ a, S * M₂.proj a = M₂.proj a * S)
    (α α₂ : ℝ) (hψ : S *ᵥ M.ψ0 = Complex.exp (α * Complex.I) • M.ψ0)
    (hψ₂ : S *ᵥ M₂.ψ0 = Complex.exp (α₂ * Complex.I) • M₂.ψ0)
    (θ : Fin P → ℝ) (hθ : θ i = 0)
    (hd : DifferentiableAt ℝ (M.obs ts) θ) (hd₂ : DifferentiableAt ℝ (M₂.obs ts₂) θ) :
    (fimAt W (M.obs ts) θ + fimAt W₂ (M₂.obs ts₂) θ) *ᵥ Pi.single i 1 = 0 := by
  obtain ⟨hH, hG⟩ := hsame
  have h1 := (M.parity_fisher_row_zero ts W i S hS hH0 hGodd hGeven hP α hψ θ hθ hd).2
  have h2 := (M₂.parity_fisher_row_zero ts₂ W₂ i S hS (hH ▸ hH0) (hG ▸ hGodd)
    (fun j hj => hG ▸ hGeven j hj) hP₂ α₂ hψ₂ θ hθ hd₂).2
  funext j
  simp [Matrix.add_mulVec, Matrix.mulVec_single_one, h1 j, h2 j]

end VibronicModel

end Helios
