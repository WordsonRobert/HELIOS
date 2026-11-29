/-
HeliosTheory/Optimization.lean — what the inversion algorithms can and cannot do
(block E of THEOREMS.md).

Loss: weighted least squares  L(θ) = ½ (y(θ) − y_obs)ᵀ W (y(θ) − y_obs).
E1  gradient = Jᵀ W r, Gauss–Newton matrix = Fisher matrix
E2  the gradient is orthogonal to every null direction
E3  gradient descent CONSERVES the component of θ along any global null direction
E4  damped natural gradient / Levenberg–Marquardt also conserves it
E5  ADAM DOES NOT: explicit counterexample (coordinatewise rescaling breaks orthogonality)
E6  undamped natural gradient is reparametrisation-invariant
E7  a Fisher (FRHM) regulariser built at θ₀ cannot remove a null direction of I(θ₀)
E8  (stretch) local quadratic convergence of Gauss–Newton when I(θ*) is nonsingular
-/
import HeliosTheory.FisherInfo

open Matrix Filter Topology

noncomputable section

namespace Helios

variable {m P : ℕ}

/-- Least-squares loss. -/
def lsLoss (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ)
    (θ : Fin P → ℝ) : ℝ :=
  wquad W (y θ - yobs) / 2

/-- Euclidean gradient written as a vector: Jᵀ W (y(θ) − y_obs). -/
def lsGrad (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ)
    (θ : Fin P → ℝ) : Fin P → ℝ :=
  (jac y θ)ᵀ *ᵥ (W *ᵥ (y θ - yobs))

/-- E1. The derivative of the loss is the linear functional `v ↦ ⟨lsGrad, v⟩` (symmetric W). -/
theorem fderiv_lsLoss (W : Matrix (Fin m) (Fin m) ℝ) (hW : Wᵀ = W)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ) (θ : Fin P → ℝ)
    (hy : DifferentiableAt ℝ y θ) (v : Fin P → ℝ) :
    fderiv ℝ (lsLoss W y yobs) θ v = lsGrad W y yobs θ ⬝ᵥ v := by
  let r : (Fin P → ℝ) → EuclideanSpace ℝ (Fin m) :=
    fun x => WithLp.toLp 2 (y x - yobs)
  let r' : (Fin P → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
    (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin m => ℝ)).symm.toContinuousLinearMap.comp
      (fderiv ℝ y θ)
  have hr : HasFDerivAt r r' θ := by
    exact (PiLp.hasFDerivAt_toLp (𝕜 := ℝ) 2 (y θ - yobs)).comp θ
      (hy.hasFDerivAt.sub_const yobs)
  let Wc : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
    (Matrix.toLpLin 2 2 W).toContinuousLinearMap
  have hWr : HasFDerivAt (fun x => Wc (r x)) (Wc.comp r') θ :=
    Wc.hasFDerivAt.comp θ hr
  have hq := (hr.inner ℝ hWr).mul_const (2⁻¹ : ℝ)
  have hloss : lsLoss W y yobs = fun x => inner ℝ (r x) (Wc (r x)) * (2⁻¹ : ℝ) := by
    funext x
    change (y x - yobs) ⬝ᵥ (W *ᵥ (y x - yobs)) / 2 =
      inner ℝ (WithLp.toLp 2 (y x - yobs))
        (WithLp.toLp 2 (W *ᵥ (y x - yobs))) * (2⁻¹ : ℝ)
    rw [div_eq_mul_inv]
    congr 1
    simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    exact dotProduct_comm _ _
  have hjac : jac y θ *ᵥ v = fderiv ℝ y θ v := LinearMap.toMatrix'_mulVec _ _
  have hgrad : lsGrad W y yobs θ ⬝ᵥ v = (W *ᵥ (y θ - yobs)) ⬝ᵥ (fderiv ℝ y θ v) := by
    rw [lsGrad, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec, hjac]
  have hsymm (a b : Fin m → ℝ) : W *ᵥ a ⬝ᵥ b = W *ᵥ b ⬝ᵥ a := by
    calc
      W *ᵥ a ⬝ᵥ b = a ⬝ᵥ (Wᵀ *ᵥ b) := by
        rw [dotProduct_comm, Matrix.dotProduct_mulVec,
          ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = a ⬝ᵥ (W *ᵥ b) := by rw [hW]
      _ = W *ᵥ b ⬝ᵥ a := dotProduct_comm _ _
  rw [hloss, hq.fderiv]
  simp only [fderivInnerCLM_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply, smul_eq_mul,
    r, r', Wc, EuclideanSpace.inner_eq_star_dotProduct, star_trivial,
    LinearMap.coe_toContinuousLinearMap', Matrix.ofLp_toLpLin, Matrix.toLin'_apply,
    ContinuousLinearEquiv.coe_coe, PiLp.coe_symm_continuousLinearEquiv]
  rw [hgrad, hsymm (fderiv ℝ y θ v) (y θ - yobs)]
  ring

/-- E1'. Gauss–Newton approximation of the Hessian equals the Fisher matrix (definitional; stated
so the paper can cite it). -/
theorem gaussNewton_eq_fim (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ))
    (θ : Fin P → ℝ) : (jac y θ)ᵀ * W * jac y θ = fimAt W y θ := rfl

/-- E2. Gradients never point along null directions. -/
theorem lsGrad_dot_null (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ))
    (yobs : Fin m → ℝ) (θ v : Fin P → ℝ) (hv : IsNullDir y θ v) :
    lsGrad W y yobs θ ⬝ᵥ v = 0 := by
  rw [lsGrad, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec, hv, dotProduct_zero]

/-- Gradient-descent iterates. -/
def gdIter (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ)
    (η : ℝ) (θ₀ : Fin P → ℝ) : ℕ → (Fin P → ℝ)
  | 0 => θ₀
  | k + 1 => gdIter W y yobs η θ₀ k - η • lsGrad W y yobs (gdIter W y yobs η θ₀ k)

/-- E3. Gradient descent conserves the coordinate along a global null direction, for every step
size and every iteration count. (E.g. the sum E₁+E₂ of diabatic energies never changes.) -/
theorem gd_conserves_null (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ))
    (yobs : Fin m → ℝ) (η : ℝ) (θ₀ v : Fin P → ℝ) (hv : IsGlobalNullDir y v) (k : ℕ) :
    gdIter W y yobs η θ₀ k ⬝ᵥ v = θ₀ ⬝ᵥ v := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [gdIter, sub_dotProduct, smul_dotProduct, ih,
        lsGrad_dot_null W y yobs _ v (hv _), smul_zero, sub_zero]

/-- Damped natural-gradient (Levenberg–Marquardt) step with damping μ > 0. -/
def lmStep (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ)
    (η μ : ℝ) (θ : Fin P → ℝ) : Fin P → ℝ :=
  θ - η • ((fimAt W y θ + μ • (1 : Matrix (Fin P) (Fin P) ℝ))⁻¹ *ᵥ lsGrad W y yobs θ)

/-- E4. Levenberg–Marquardt / damped natural gradient also conserves global null coordinates
(needs W ≻ 0 so that null directions of J are eigenvectors of I with eigenvalue 0). -/
theorem lm_conserves_null (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ) (η μ : ℝ) (hμ : 0 < μ)
    (θ v : Fin P → ℝ) (hv : IsGlobalNullDir y v) :
    lmStep W y yobs η μ θ ⬝ᵥ v = θ ⬝ᵥ v := by
  let D := fimAt W y θ + μ • (1 : Matrix (Fin P) (Fin P) ℝ)
  have hWsymm : Wᵀ = W := by
    simpa only [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hW.1
  have hIv : fimAt W y θ *ᵥ v = 0 :=
    (fim_mulVec_eq_zero_iff W hW (jac y θ) v).2 (hv θ)
  have hD : D.PosDef := by
    exact Matrix.PosDef.posSemidef_add (fim_posSemidef W hW (jac y θ))
      (Matrix.PosDef.smul Matrix.PosDef.one hμ)
  have hDdet : IsUnit D.det := D.isUnit_iff_isUnit_det.mp hD.isUnit
  have hDsymm : Dᵀ = D := by
    dsimp [D, fimAt]
    rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one,
      fim_transpose W hWsymm (jac y θ)]
  have hDv : D *ᵥ v = μ • v := by
    simp [D, Matrix.add_mulVec, Matrix.smul_mulVec, hIv]
  have hDinvv : D⁻¹ *ᵥ v = μ⁻¹ • v := by
    have htmp : D⁻¹ *ᵥ (μ • v) = v := by
      rw [← hDv, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hDdet,
        Matrix.one_mulVec]
    have hscaled := congr_arg (fun x => (μ⁻¹ : ℝ) • x) htmp
    simpa [Matrix.mulVec_smul, smul_smul, hμ.ne'] using hscaled
  have hDinvsymm : (D⁻¹)ᵀ = D⁻¹ := by
    have h := hD.inv.1
    simpa only [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have horth : (D⁻¹ *ᵥ lsGrad W y yobs θ) ⬝ᵥ v = 0 := by
    calc
      (D⁻¹ *ᵥ lsGrad W y yobs θ) ⬝ᵥ v =
          lsGrad W y yobs θ ⬝ᵥ ((D⁻¹)ᵀ *ᵥ v) := by
            rw [dotProduct_comm, Matrix.dotProduct_mulVec,
              ← Matrix.mulVec_transpose, dotProduct_comm]
      _ = lsGrad W y yobs θ ⬝ᵥ (D⁻¹ *ᵥ v) := by rw [hDinvsymm]
      _ = 0 := by
        rw [hDinvv, dotProduct_smul, lsGrad_dot_null W y yobs θ v (hv θ), smul_zero]
  change (θ - η • (D⁻¹ *ᵥ lsGrad W y yobs θ)) ⬝ᵥ v = θ ⬝ᵥ v
  rw [sub_dotProduct, smul_dotProduct, horth, smul_zero, sub_zero]

/-- One (bias-corrected, first-iteration) Adam step: Δᵢ = −η gᵢ / (|gᵢ| + ε). -/
def adamFirstStep (η ε : ℝ) (g : Fin P → ℝ) : Fin P → ℝ :=
  fun i => -η * g i / (|g i| + ε)

/-- E5. ADAM COUNTEREXAMPLE. For the linear model y(θ) = θ₀ − 2θ₁ (null direction v = (2, 1)),
the very first Adam step changes ⟨θ, v⟩ — for every η > 0 and ε ≥ 0. So Adam can drift along
directions the data cannot see, unlike GD/LM. (Explains any Phase-3 Adam drift in null
coordinates and argues for reporting null-coordinate drift as a metric.) -/
theorem adam_moves_along_null (η ε : ℝ) (hη : 0 < η) (hε : 0 ≤ ε) (r : ℝ) (hr : r ≠ 0) :
    let g : Fin 2 → ℝ := ![r, -2 * r]        -- gradient of ½(θ₀ − 2θ₁ − y_obs)², residual r
    let v : Fin 2 → ℝ := ![2, 1]
    (g ⬝ᵥ v = 0) ∧ (adamFirstStep η ε g ⬝ᵥ v ≠ 0) := by
  dsimp
  have hrabs : 0 < |r| := abs_pos.mpr hr
  have hden₁ : |r| + ε ≠ 0 := by positivity
  have hden₂ : |-2 * r| + ε ≠ 0 := by
    have h2r : -2 * r ≠ 0 := mul_ne_zero (by norm_num) hr
    have := abs_pos.mpr h2r
    positivity
  constructor
  · simp [dotProduct, Fin.sum_univ_two]
    ring
  · simp only [adamFirstStep, dotProduct, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one, abs_neg, abs_mul]
    norm_num
    field_simp
    ring_nf
    simp [hr, hη.ne', abs_ne_zero.mpr hr]

/-- E6. Undamped natural gradient is invariant under linear reparametrisation θ = Aφ:
the step computed in φ-coordinates, mapped back by A, equals the step in θ-coordinates. -/
theorem natGrad_reparam (I : Matrix (Fin P) (Fin P) ℝ) (_hI : IsUnit I.det)
    (A : Matrix (Fin P) (Fin P) ℝ) (hA : IsUnit A.det) (g : Fin P → ℝ) :
    A *ᵥ ((Aᵀ * I * A)⁻¹ *ᵥ (Aᵀ *ᵥ g)) = I⁻¹ *ᵥ g := by
  rw [Matrix.mul_inv_rev (Aᵀ * I) A, Matrix.mul_inv_rev Aᵀ I]
  simp only [Matrix.mulVec_mulVec]
  have hcancel : A * (A⁻¹ * (I⁻¹ * Aᵀ⁻¹) * Aᵀ) = I⁻¹ := by
    calc
      A * (A⁻¹ * (I⁻¹ * Aᵀ⁻¹) * Aᵀ) = (A * A⁻¹) * I⁻¹ * (Aᵀ⁻¹ * Aᵀ) := by
        noncomm_ring
      _ = I⁻¹ := by
        rw [Matrix.mul_nonsing_inv _ hA,
          Matrix.nonsing_inv_mul _ (by simpa using hA), Matrix.one_mul, Matrix.mul_one]
  rw [hcancel]

/-- E7. A Fisher regulariser cannot cure non-identifiability: with
L_α(θ) = L(θ) + α (θ−θ₀)ᵀ I(θ₀) (θ−θ₀), any global null direction v of y that is also in
ker I(θ₀) leaves L_α invariant, so the regularised minimiser is still non-unique. -/
theorem fisherReg_invariant_null (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (yobs : Fin m → ℝ) (α : ℝ) (θ₀ θ v : Fin P → ℝ)
    (hv : IsGlobalNullDir y v) (hdiff : ∀ x, DifferentiableAt ℝ y x) (s : ℝ) :
    let I₀ := fimAt W y θ₀
    lsLoss W y yobs (θ + s • v) + α * ((θ + s • v - θ₀) ⬝ᵥ (I₀ *ᵥ (θ + s • v - θ₀)))
      = lsLoss W y yobs θ + α * ((θ - θ₀) ⬝ᵥ (I₀ *ᵥ (θ - θ₀))) := by
  dsimp only
  have hWsymm : Wᵀ = W := by
    simpa only [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hW.1
  have hIv : fimAt W y θ₀ *ᵥ v = 0 :=
    (fim_mulVec_eq_zero_iff W hW (jac y θ₀) v).2 (hv θ₀)
  have hIsymm : (fimAt W y θ₀)ᵀ = fimAt W y θ₀ := by
    exact fim_transpose W hWsymm (jac y θ₀)
  have hline (x : ℝ) : HasDerivAt (fun u : ℝ => y (θ + u • v)) 0 x := by
    have hparam : HasDerivAt (fun u : ℝ => θ + u • v) v x := by
      convert (hasDerivAt_const x θ).add ((hasDerivAt_id x).smul_const v) using 1
      simp
    have hjac : jac y (θ + x • v) *ᵥ v = fderiv ℝ y (θ + x • v) v :=
      LinearMap.toMatrix'_mulVec _ _
    have hzero : fderiv ℝ y (θ + x • v) v = 0 := by
      simpa only [IsNullDir, hjac] using hv (θ + x • v)
    simpa [Function.comp_def, hzero] using
      (hdiff (θ + x • v)).hasFDerivAt.comp_hasDerivAt x hparam
  have hyconst : y (θ + s • v) = y θ := by
    have hc := is_const_of_deriv_eq_zero (fun x => (hline x).differentiableAt)
      (fun x => (hline x).deriv) s 0
    simpa using hc
  have hcross : v ⬝ᵥ (fimAt W y θ₀ *ᵥ (θ - θ₀)) = 0 := by
    calc
      v ⬝ᵥ (fimAt W y θ₀ *ᵥ (θ - θ₀)) =
          (θ - θ₀) ⬝ᵥ ((fimAt W y θ₀)ᵀ *ᵥ v) := by
            rw [← hIsymm]
            exact Matrix.dotProduct_transpose_mulVec (fimAt W y θ₀) v (θ - θ₀)
      _ = 0 := by rw [hIsymm, hIv, dotProduct_zero]
  have hparam : θ + s • v - θ₀ = (θ - θ₀) + s • v := by abel
  have hloss : lsLoss W y yobs (θ + s • v) = lsLoss W y yobs θ := by
    simp [lsLoss, hyconst]
  rw [hloss, hparam]
  simp [Matrix.mulVec_add, Matrix.mulVec_smul, hIv, hcross]

/-- E8 (STRETCH). Local quadratic convergence of Gauss–Newton for a zero-residual problem with
nonsingular Fisher matrix at the solution. Statement left as a Prop to be sharpened by the prover
(standard result; see Nocedal & Wright, Numerical Optimization, Thm 10.1-type statements). -/
def GaussNewtonLocalQuadratic (W : Matrix (Fin m) (Fin m) ℝ) (y : (Fin P → ℝ) → (Fin m → ℝ))
    (θstar : Fin P → ℝ) : Prop :=
  (fimAt W y θstar).det ≠ 0 →
    ∃ r > 0, ∃ C > 0, ∀ θ ∈ Metric.ball θstar r,
      let θ' := θ - (fimAt W y θ)⁻¹ *ᵥ lsGrad W y (y θstar) θ
      ‖θ' - θstar‖ ≤ C * ‖θ - θstar‖ ^ 2

end Helios
