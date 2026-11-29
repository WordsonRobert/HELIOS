/-
HeliosTheory/Metric.lean — properties of the FRHM metric (block B of THEOREMS.md).

B1–B5: FRHM is a seminorm on parameter displacements whose kernel is the Fisher null space, and it
is reparametrisation-invariant.
B6–B8: the *local equivalence theorem* — FRHM equals the true dynamical distance to first order.
This is the theorem behind gate G5 ("Spearman ρ(FRHM, dynamical error) → 1 as Δθ → 0").
B9: explicit second-order error bound → the radius within which FRHM can be trusted.
-/
import HeliosTheory.FisherInfo

open Matrix Filter Topology
open scoped MatrixOrder

noncomputable section

set_option maxHeartbeats 400000

namespace Helios

variable {m P Q : ℕ}

/-- B1. Nonnegativity. -/
theorem frhm_nonneg (I : Matrix (Fin P) (Fin P) ℝ) (v : Fin P → ℝ) : 0 ≤ frhm I v :=
  Real.sqrt_nonneg _

/-- A PSD quadratic length is the Euclidean norm after applying a matrix factor. -/
theorem frhm_conjTranspose_mul (B : Matrix (Fin P) (Fin P) ℝ) (v : Fin P → ℝ) :
    frhm (star B * B) v = ‖WithLp.toLp 2 (B *ᵥ v)‖ := by
  rw [frhm, EuclideanSpace.norm_eq]
  congr 1
  rw [Matrix.star_eq_conjTranspose, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    Matrix.vecMul_conjTranspose]
  simp [dotProduct, pow_two]

/-- B2. Absolute homogeneity. -/
theorem frhm_smul {I : Matrix (Fin P) (Fin P) ℝ} (_hI : I.PosSemidef) (c : ℝ) (v : Fin P → ℝ) :
    frhm I (c • v) = |c| * frhm I v := by
  have h : (c • v) ⬝ᵥ (I *ᵥ (c • v)) = c ^ 2 * (v ⬝ᵥ (I *ᵥ v)) := by
    simp [Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    ring
  rw [frhm, frhm, h, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

/-- B3. Triangle inequality (FRHM is a seminorm for PSD `I`). -/
theorem frhm_add_le {I : Matrix (Fin P) (Fin P) ℝ} (hI : I.PosSemidef) (v w : Fin P → ℝ) :
    frhm I (v + w) ≤ frhm I v + frhm I w := by
  classical
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hI.nonneg
  rw [frhm_conjTranspose_mul, frhm_conjTranspose_mul, frhm_conjTranspose_mul]
  simpa only [Matrix.mulVec_add, WithLp.toLp_add] using
    (norm_add_le (WithLp.toLp 2 (B *ᵥ v)) (WithLp.toLp 2 (B *ᵥ w)))

/-- B4. FRHM vanishes exactly on the Fisher null space: two Hamiltonians whose parameters differ
only along unidentifiable directions are at FRHM-distance zero. -/
theorem frhm_eq_zero_iff {I : Matrix (Fin P) (Fin P) ℝ} (hI : I.PosSemidef) (v : Fin P → ℝ) :
    frhm I v = 0 ↔ I *ᵥ v = 0 := by
  rw [frhm, Real.sqrt_eq_zero (by simpa using hI.dotProduct_mulVec_nonneg v)]
  exact posSemidef_quad_eq_zero_iff hI v

/-- B5. Reparametrisation invariance: measuring a displacement in new coordinates with the
pulled-back Fisher matrix gives the same length as measuring its image in old coordinates. -/
theorem frhm_reparam (I : Matrix (Fin P) (Fin P) ℝ) (A : Matrix (Fin P) (Fin Q) ℝ)
    (w : Fin Q → ℝ) : frhm (Aᵀ * I * A) w = frhm I (A *ᵥ w) := by
  unfold frhm
  congr 1
  simp [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- B5'. FRHM of a Fisher matrix = weighted norm of the linearised observation change. -/
theorem frhm_fim (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ)
    (v : Fin P → ℝ) : frhm (fim W J) v = wnorm W (J *ᵥ v) := by
  unfold frhm wnorm
  rw [fim_quadForm]

/-- Reverse triangle inequality for a positive-definite weighted norm. -/
theorem abs_wnorm_sub_le (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (a b : Fin m → ℝ) : |wnorm W a - wnorm W b| ≤ wnorm W (a - b) := by
  classical
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hW.posSemidef.nonneg
  have hwnorm (r : Fin m → ℝ) : wnorm (star B * B) r = ‖WithLp.toLp 2 (B *ᵥ r)‖ :=
    frhm_conjTranspose_mul B r
  rw [hwnorm, hwnorm, hwnorm]
  simpa only [Matrix.mulVec_sub, WithLp.toLp_sub] using
    (abs_norm_sub_norm_le (WithLp.toLp 2 (B *ᵥ a)) (WithLp.toLp 2 (B *ᵥ b)))

/-- B6. LOCAL EQUIVALENCE THEOREM. If the observation map is differentiable at `θ`, then along
any direction `v` the true dynamical distance divided by the step size converges to the FRHM
length:  dyn(θ, εv)/ε → frhm(I(θ), v)  as ε → 0⁺. -/
theorem dyn_div_tendsto_frhm (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ v : Fin P → ℝ) (hy : DifferentiableAt ℝ y θ) :
    Tendsto (fun ε : ℝ => dyn W y θ (ε • v) / ε) (𝓝[>] 0) (𝓝 (frhm (fimAt W y θ) v)) := by
  classical
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hW.posSemidef.nonneg
  let T : (Fin m → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
    (Matrix.toLpLin 2 2 B).toContinuousLinearMap.comp
      (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin m => ℝ)).symm.toContinuousLinearMap
  have hwnorm (r : Fin m → ℝ) : wnorm (star B * B) r = ‖T r‖ := by
    simpa [frhm, wnorm, wquad, T, LinearMap.coe_toContinuousLinearMap', Matrix.toLpLin_toLp,
      ContinuousLinearEquiv.coe_coe, PiLp.coe_symm_continuousLinearEquiv] using
      frhm_conjTranspose_mul B r
  have hline : HasDerivAt (fun ε : ℝ => y (θ + ε • v)) (fderiv ℝ y θ v) 0 := by
    have hparam : HasDerivAt (fun ε : ℝ => θ + ε • v) v 0 := by
      convert (hasDerivAt_const (0 : ℝ) θ).add ((hasDerivAt_id (0 : ℝ)).smul_const v)
      simp
    simpa [Function.comp_def] using hy.hasFDerivAt.comp_hasDerivAt_of_eq 0 hparam (by simp)
  have hrem : Tendsto
      (fun ε : ℝ => ε⁻¹ • (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v))
      (𝓝[>] 0) (𝓝 0) := by
    have h := hline.isLittleO.mono (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa using h.tendsto_inv_smul_nhds_zero
  have hremT : Tendsto
      (fun ε : ℝ => ε⁻¹ • T (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v))
      (𝓝[>] 0) (𝓝 0) := by
    have h := (T.continuous.tendsto 0).comp hrem
    rw [show (fun ε : ℝ => ε⁻¹ • T (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v)) =
        (fun ε : ℝ => T (ε⁻¹ • (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v))) from
      funext fun ε => (T.map_smul _ _).symm]
    change Tendsto (T ∘ fun ε : ℝ => ε⁻¹ •
      (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v)) (𝓝[>] 0) (𝓝 0)
    simpa only [map_zero] using h
  have heq : (fun ε : ℝ => ε⁻¹ • T (y (θ + ε • v) - y θ)) =ᶠ[𝓝[>] 0]
      (fun ε : ℝ => T (fderiv ℝ y θ v) +
        ε⁻¹ • T (y (θ + ε • v) - y θ - ε • fderiv ℝ y θ v)) := by
    filter_upwards [self_mem_nhdsWithin] with ε hε
    have hne : ε ≠ 0 := ne_of_gt hε
    simp only [map_sub, map_smul, smul_sub, smul_smul, inv_mul_cancel₀ hne, one_smul]
    abel
  have hvec : Tendsto (fun ε : ℝ => ε⁻¹ • T (y (θ + ε • v) - y θ))
      (𝓝[>] 0) (𝓝 (T (fderiv ℝ y θ v))) := by
    simpa using ((tendsto_const_nhds (x := T (fderiv ℝ y θ v)) (f := 𝓝[>] 0)).add
      hremT).congr' heq.symm
  have hjac : jac y θ *ᵥ v = fderiv ℝ y θ v := LinearMap.toMatrix'_mulVec _ _
  change Tendsto (fun ε : ℝ => dyn (star B * B) y θ (ε • v) / ε) (𝓝[>] 0)
    (𝓝 (frhm (fim (star B * B) (jac y θ)) v))
  rw [frhm_fim, hwnorm, hjac]
  apply hvec.norm.congr'
  filter_upwards [self_mem_nhdsWithin] with ε hε
  rw [dyn, hwnorm]
  have hε' : 0 < ε := hε
  simp [norm_smul, abs_of_pos hε', div_eq_mul_inv, mul_comm]

/-- B7. RANKING AGREEMENT. For any finite family of directions with pairwise distinct FRHM
lengths, there is a step size below which the dynamical distances are ordered exactly as the FRHM
lengths. Consequence: Spearman ρ(FRHM, dyn) = 1 for all sufficiently small perturbations of any
finite set of directions. (This is what gate G5 measures numerically.) -/
theorem ranking_agreement (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ : Fin P → ℝ) (hy : DifferentiableAt ℝ y θ)
    {K : ℕ} (v : Fin K → (Fin P → ℝ))
    (_hdist : ∀ k l, k ≠ l → frhm (fimAt W y θ) (v k) ≠ frhm (fimAt W y θ) (v l)) :
    ∃ ε₀ > 0, ∀ ε : ℝ, 0 < ε → ε < ε₀ → ∀ k l,
      frhm (fimAt W y θ) (v k) < frhm (fimAt W y θ) (v l) →
        dyn W y θ (ε • v k) < dyn W y θ (ε • v l) := by
  have hev : ∀ᶠ (ε : ℝ) in 𝓝[>] 0, ∀ k l,
      frhm (fimAt W y θ) (v k) < frhm (fimAt W y θ) (v l) →
        dyn W y θ (ε • v k) < dyn W y θ (ε • v l) := by
    rw [eventually_all]
    intro k
    rw [eventually_all]
    intro l
    by_cases hlt : frhm (fimAt W y θ) (v k) < frhm (fimAt W y θ) (v l)
    · have hk := dyn_div_tendsto_frhm W hW y θ (v k) hy
      have hl := dyn_div_tendsto_frhm W hW y θ (v l) hy
      have hcomp := hk.eventually_lt hl hlt
      exact (hcomp.and eventually_mem_nhdsWithin).mono fun ε h _ =>
        (div_lt_div_iff_of_pos_right h.2).mp h.1
    · exact Eventually.of_forall fun _ h => (hlt h).elim
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  obtain ⟨ε₀, hε₀, h⟩ := hev
  refine ⟨ε₀, hε₀, fun ε hε hεsmall => h (by
    simpa [Real.dist_eq, abs_of_pos hε] using hεsmall) hε⟩

/-- B8. Uniform version on a sphere: `sup_{‖v‖=1} |dyn(θ,εv)/ε − frhm(v)| → 0`. Needed to turn
B6 into a statement about *random* directions (G5 draws random directions). -/
theorem dyn_frhm_uniform (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ : Fin P → ℝ) (hy : DifferentiableAt ℝ y θ) :
    Tendsto (fun ε : ℝ => ⨆ v ∈ Metric.sphere (0 : Fin P → ℝ) 1,
        |dyn W y θ (ε • v) / ε - frhm (fimAt W y θ) v|) (𝓝[>] 0) (𝓝 0) := by
  classical
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hW.posSemidef.nonneg
  let T : (Fin m → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
    (Matrix.toLpLin 2 2 B).toContinuousLinearMap.comp
      (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin m => ℝ)).symm.toContinuousLinearMap
  have hwnorm (r : Fin m → ℝ) : wnorm (star B * B) r = ‖T r‖ := by
    simpa [frhm, wnorm, wquad, T, LinearMap.coe_toContinuousLinearMap', Matrix.toLpLin_toLp,
      ContinuousLinearEquiv.coe_coe, PiLp.coe_symm_continuousLinearEquiv] using
      frhm_conjTranspose_mul B r
  rw [Metric.tendsto_nhds]
  intro η hη
  let c : ℝ := η / (‖T‖ + 1)
  have hc : 0 < c := div_pos hη (by positivity)
  have hsmall := Asymptotics.isLittleO_iff.1 hy.hasFDerivAt.isLittleO hc
  rw [Metric.eventually_nhds_iff] at hsmall
  obtain ⟨δ, hδ, hR⟩ := hsmall
  have hnear : ∀ᶠ (ε : ℝ) in 𝓝[>] 0, dist ε 0 < δ :=
    eventually_nhdsWithin_iff.2 (Metric.eventually_nhds_iff.2 ⟨δ, hδ, fun ε hε _ => hε⟩)
  filter_upwards [hnear, eventually_mem_nhdsWithin] with ε hεδ hεpos
  have hεpos' : 0 < ε := hεpos
  have hεne : ε ≠ 0 := ne_of_gt hεpos'
  have herr (v : Fin P → ℝ) (hv : v ∈ Metric.sphere (0 : Fin P → ℝ) 1) :
      |dyn (star B * B) y θ (ε • v) / ε - frhm (fimAt (star B * B) y θ) v| ≤ ‖T‖ * c := by
    have hvnorm : ‖v‖ = 1 := by simpa using hv
    have hdist : dist (θ + ε • v) θ < δ := by
      rw [dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs,
        abs_of_pos hεpos', hvnorm, mul_one]
      simpa [Real.dist_eq, abs_of_pos hεpos'] using hεδ
    have hRv := hR hdist
    have hrem : ‖ε⁻¹ • (y (θ + ε • v) - y θ - fderiv ℝ y θ (ε • v))‖ ≤ c := by
      rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos hεpos']
      apply (inv_mul_le_iff₀ hεpos').2
      simpa [norm_smul, Real.norm_eq_abs, abs_of_pos hεpos', hvnorm, mul_comm] using hRv
    have hjac : jac y θ *ᵥ v = fderiv ℝ y θ v := LinearMap.toMatrix'_mulVec _ _
    change |dyn (star B * B) y θ (ε • v) / ε -
      frhm (fim (star B * B) (jac y θ)) v| ≤ ‖T‖ * c
    rw [dyn, frhm_fim, hwnorm, hwnorm, hjac]
    have hnorm : ‖ε⁻¹ • T (y (θ + ε • v) - y θ)‖ =
        ‖T (y (θ + ε • v) - y θ)‖ / ε := by
      simp [norm_smul, abs_of_pos hεpos', div_eq_mul_inv, mul_comm]
    calc
      abs (‖T (y (θ + ε • v) - y θ)‖ / ε - ‖T (fderiv ℝ y θ v)‖) =
          abs (‖ε⁻¹ • T (y (θ + ε • v) - y θ)‖ - ‖T (fderiv ℝ y θ v)‖) := by rw [hnorm]
      _ ≤ ‖ε⁻¹ • T (y (θ + ε • v) - y θ) - T (fderiv ℝ y θ v)‖ :=
        abs_norm_sub_norm_le _ _
      _ = ‖T (ε⁻¹ • (y (θ + ε • v) - y θ - fderiv ℝ y θ (ε • v)))‖ := by
        congr 1
        simp only [map_sub, map_smul, smul_sub, smul_smul, inv_mul_cancel₀ hεne, one_smul]
      _ ≤ ‖T‖ * ‖ε⁻¹ • (y (θ + ε • v) - y θ - fderiv ℝ y θ (ε • v))‖ :=
        T.le_opNorm _
      _ ≤ ‖T‖ * c := mul_le_mul_of_nonneg_left hrem (norm_nonneg T)
  have hsup : (⨆ v ∈ Metric.sphere (0 : Fin P → ℝ) 1,
      |dyn (star B * B) y θ (ε • v) / ε - frhm (fimAt (star B * B) y θ) v|) ≤ ‖T‖ * c := by
    exact Real.iSup_le (fun v => Real.iSup_le (fun hv => herr v hv)
      (mul_nonneg (norm_nonneg T) hc.le)) (mul_nonneg (norm_nonneg T) hc.le)
  have hnonneg : 0 ≤ ⨆ v ∈ Metric.sphere (0 : Fin P → ℝ) 1,
      |dyn (star B * B) y θ (ε • v) / ε - frhm (fimAt (star B * B) y θ) v| :=
    Real.iSup_nonneg fun v => Real.iSup_nonneg fun _ => abs_nonneg _
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hnonneg]
  have hTc : ‖T‖ * c < η := by
    have hratio : ‖T‖ / (‖T‖ + 1) < 1 := (div_lt_one (by positivity)).2 (by linarith)
    calc
      ‖T‖ * c = (‖T‖ / (‖T‖ + 1)) * η := by dsimp [c]; ring
      _ < 1 * η := mul_lt_mul_of_pos_right hratio hη
      _ = η := one_mul _
  exact hsup.trans_lt hTc

/-- B9. SECOND-ORDER ERROR BOUND (explicit validity radius). If the derivative of `y` is
`L`-Lipschitz on the ball of radius `r` around `θ`, and `C` bounds the weighted norm by the
(sup) norm on ℝ^m (wquad W r ≤ C²‖r‖², e.g. C² = m·λ_max(W)), then for `‖h‖ ≤ r`
  | dyn(θ, h) − frhm(I(θ), h) | ≤ C · (L/2) · ‖h‖².
Combined with the dynamics bound D5 (‖∂²p‖ ≤ 4t²‖G_i‖‖G_j‖) this gives a *computable* radius
within which FRHM rankings are guaranteed — the quantitative content of "FRHM is a local metric".
(Norms on `Fin k → ℝ` are Mathlib's sup norms; keep that, the constant C absorbs it.) -/
theorem dyn_sub_frhm_le (W : Matrix (Fin m) (Fin m) ℝ) (hW : W.PosDef)
    (C : ℝ) (hC0 : 0 ≤ C) (hC : ∀ r : Fin m → ℝ, wquad W r ≤ C ^ 2 * ‖r‖ ^ 2)
    (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ : Fin P → ℝ) (r L : ℝ)
    (hdiff : ∀ x ∈ Metric.closedBall θ r, DifferentiableAt ℝ y x)
    (hlip : ∀ x ∈ Metric.closedBall θ r, ‖fderiv ℝ y x - fderiv ℝ y θ‖ ≤ L * ‖x - θ‖)
    (h : Fin P → ℝ) (hh : ‖h‖ ≤ r) :
    |dyn W y θ h - frhm (fimAt W y θ) h| ≤ C * (L / 2) * ‖h‖ ^ 2 := by
  let F : ℝ → (Fin m → ℝ) := fun t =>
    y (θ + t • h) - y θ - fderiv ℝ y θ (t • h)
  let B : ℝ → ℝ := fun t => (L / 2 * ‖h‖ ^ 2) * t ^ 2
  let B' : ℝ → ℝ := fun t => L * t * ‖h‖ ^ 2
  have hr : 0 ≤ r := (norm_nonneg h).trans hh
  have hmem : ∀ t ∈ Set.Icc (0 : ℝ) 1, θ + t • h ∈ Metric.closedBall θ r := by
    intro t ht
    rw [Metric.mem_closedBall, dist_eq_norm, add_sub_cancel_left, norm_smul,
      Real.norm_eq_abs, abs_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (norm_nonneg h) ht.2).trans hh
  have hF : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt F
      (fderiv ℝ y (θ + t • h) h - fderiv ℝ y θ h) t := by
    intro t ht
    have hparam : HasDerivAt (fun u : ℝ => θ + u • h) h t := by
      convert (hasDerivAt_const t θ).add ((hasDerivAt_id t).smul_const h)
      simp
    have hlin : HasDerivAt (fun u : ℝ => fderiv ℝ y θ (u • h)) (fderiv ℝ y θ h) t := by
      have hu : HasDerivAt (fun u : ℝ => u • h) h t := by
        simpa using (hasDerivAt_id t).smul_const h
      simpa only [Function.comp_def, map_smul] using
        (fderiv ℝ y θ).hasFDerivAt.comp_hasDerivAt t hu
    have hyline : HasDerivAt (fun u : ℝ => y (θ + u • h))
        (fderiv ℝ y (θ + t • h) h) t := by
      simpa [Function.comp_def] using
        (hdiff _ (hmem t ht)).hasFDerivAt.comp_hasDerivAt_of_eq t hparam (by simp)
    exact hyline.sub_const (y θ) |>.sub hlin
  have hF' : ∀ t ∈ Set.Ico (0 : ℝ) 1, HasDerivWithinAt F
      (fderiv ℝ y (θ + t • h) h - fderiv ℝ y θ h) (Set.Ici t) t :=
    fun t ht => (hF t (Set.Ico_subset_Icc_self ht)).hasDerivWithinAt
  have hB : ∀ t : ℝ, HasDerivAt B (B' t) t := by
    intro t
    convert ((hasDerivAt_id t).pow 2).const_mul (L / 2 * ‖h‖ ^ 2) using 1
    simp [B', id_eq]
    ring
  have hbound : ∀ t ∈ Set.Ico (0 : ℝ) 1,
      ‖fderiv ℝ y (θ + t • h) h - fderiv ℝ y θ h‖ ≤ B' t := by
    intro t ht
    have hl : ‖fderiv ℝ y (θ + t • h) - fderiv ℝ y θ‖ ≤ L * ‖t • h‖ := by
      simpa using hlip _ (hmem t (Set.Ico_subset_Icc_self ht))
    calc
      ‖fderiv ℝ y (θ + t • h) h - fderiv ℝ y θ h‖ =
          ‖(fderiv ℝ y (θ + t • h) - fderiv ℝ y θ) h‖ := by rfl
      _ ≤ ‖fderiv ℝ y (θ + t • h) - fderiv ℝ y θ‖ * ‖h‖ :=
        (fderiv ℝ y (θ + t • h) - fderiv ℝ y θ).le_opNorm h
      _ ≤ (L * ‖t • h‖) * ‖h‖ := mul_le_mul_of_nonneg_right hl (norm_nonneg h)
      _ = B' t := by
        simp [B', norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]
        ring
  have hrem : ‖y (θ + h) - y θ - fderiv ℝ y θ h‖ ≤ L / 2 * ‖h‖ ^ 2 := by
    have ht := image_norm_le_of_norm_deriv_right_le_deriv_boundary
      (fun t ht => (hF t ht).continuousAt.continuousWithinAt) hF' (by simp [F, B])
      hB hbound (show (1 : ℝ) ∈ Set.Icc 0 1 by norm_num)
    simpa [F, B] using ht
  have hwle (x : Fin m → ℝ) : wnorm W x ≤ C * ‖x‖ := by
    rw [wnorm]
    calc
      Real.sqrt (wquad W x) ≤ Real.sqrt (C ^ 2 * ‖x‖ ^ 2) :=
        Real.sqrt_le_sqrt (hC x)
      _ = C * ‖x‖ := by rw [← mul_pow, Real.sqrt_sq (mul_nonneg hC0 (norm_nonneg x))]
  have hjac : jac y θ *ᵥ h = fderiv ℝ y θ h := LinearMap.toMatrix'_mulVec _ _
  change |dyn W y θ h - frhm (fim W (jac y θ)) h| ≤ C * (L / 2) * ‖h‖ ^ 2
  rw [dyn, frhm_fim, hjac]
  calc
    |wnorm W (y (θ + h) - y θ) - wnorm W (fderiv ℝ y θ h)| ≤
        wnorm W ((y (θ + h) - y θ) - fderiv ℝ y θ h) := abs_wnorm_sub_le W hW _ _
    _ ≤ C * ‖y (θ + h) - y θ - fderiv ℝ y θ h‖ := hwle _
    _ ≤ C * (L / 2 * ‖h‖ ^ 2) := mul_le_mul_of_nonneg_left hrem hC0
    _ = C * (L / 2) * ‖h‖ ^ 2 := by ring

/-- B10. Gaussian KL identity (finite-dimensional, stated without measure theory): for two
Gaussians with the same precision `W`, KL = ½ (μ₁−μ₂)ᵀ W (μ₁−μ₂). Hence FRHM² = 2·KL to second
order. STRETCH: replace `gaussKL` by Mathlib's KL divergence of `ProbabilityTheory` multivariate
Gaussians and prove the identity there. -/
def gaussKL (W : Matrix (Fin m) (Fin m) ℝ) (μ₁ μ₂ : Fin m → ℝ) : ℝ := wquad W (μ₁ - μ₂) / 2

theorem frhm_sq_eq_two_kl_linear (W : Matrix (Fin m) (Fin m) ℝ) (J : Matrix (Fin m) (Fin P) ℝ)
    (hW : W.PosDef) (θ v : Fin P → ℝ) :
    frhm (fim W J) v ^ 2 = 2 * gaussKL W (J *ᵥ (θ + v)) (J *ᵥ θ) := by
  rw [frhm, Real.sq_sqrt (by
    simpa using (fim_posSemidef W hW J).dotProduct_mulVec_nonneg v)]
  rw [fim_quadForm]
  simp [gaussKL, wquad, Matrix.mulVec_add]
  ring

end Helios
