/-
HeliosTheory/Schrodinger.lean — Schrödinger-picture derivative formulas and SHARP sensitivity
bounds for populations (spectral = L2 operator norm on matrices).

Main results
  * `hasDerivAt_prop_dir`    Duhamel formula for the propagator along any direction
  * `hasDerivAt_pop_schr`    ∂_v p_a = 2 Re⟨ψ(t), Π_a ∂_vψ(t)⟩
  * `re_state_dot_dU`        norm conservation: Re⟨ψ, ∂ψ⟩ = 0
  * `abs_dpopDir_le_gauge`   SHARP bound  |∂_v p_a(t)| ≤ |t| · ‖G_v − c·1‖  for every real c
  * `abs_dpopDir_sub_le`     Lipschitz bound in the parameters (gives D5)
-/
import HeliosTheory.Heisenberg

open Matrix Complex NormedSpace Filter Topology intervalIntegral
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace Helios

section Banach

variable {𝔸 : Type*} [NormedRing 𝔸] [NormedAlgebra ℝ 𝔸] [CompleteSpace 𝔸]

/-- Duhamel kernel with a central perturbation of `B`. -/
theorem duhamel_add_central (X B C : 𝔸) (hC : Commute C X) (t : ℝ) :
    duhamel X (B + C) t = duhamel X B t + t • (C * exp (t • X)) := by
  unfold duhamel
  have hc1 := continuous_duhamel_integrand X B t
  have hc2 : Continuous fun τ : ℝ => exp ((t - τ) • X) * C * exp (τ • X) :=
    continuous_duhamel_integrand X C t
  have hsplit : (fun τ : ℝ => exp ((t - τ) • X) * (B + C) * exp (τ • X)) =
      fun τ => exp ((t - τ) • X) * B * exp (τ • X) + exp ((t - τ) • X) * C * exp (τ • X) := by
    funext τ; noncomm_ring
  rw [hsplit, intervalIntegral.integral_add (hc1.intervalIntegrable _ _)
    (hc2.intervalIntegrable _ _)]
  congr 1
  have hconst : (fun τ : ℝ => exp ((t - τ) • X) * C * exp (τ • X)) = fun _ => C * exp (t • X) := by
    funext τ
    have hcomm : Commute (exp ((t - τ) • X)) C :=
      ((hC.symm.smul_left (t - τ)).exp_left).symm.symm
    rw [hcomm.eq, mul_assoc, ← exp_add_of_commute' ((Commute.refl X).smul_left _ |>.smul_right _),
      ← add_smul, sub_add_cancel]
  rw [hconst, intervalIntegral.integral_const, sub_zero]

theorem abs_sub_add_abs_eq_of_mem_uIoc {t τ : ℝ} (h : τ ∈ Set.uIoc 0 t) : |t - τ| + |τ| = |t| := by
  rcases le_or_gt 0 t with ht | ht
  · rw [Set.uIoc_of_le ht] at h
    obtain ⟨h1, h2⟩ := h
    rw [abs_of_nonneg (by linarith), abs_of_pos h1, abs_of_nonneg ht]; ring
  · rw [Set.uIoc_of_ge ht.le] at h
    obtain ⟨h1, h2⟩ := h
    rw [abs_of_neg (by linarith), abs_of_nonpos h2, abs_of_neg ht]; ring

/-- Lipschitz dependence of the Duhamel kernel on the generator (contractive case). -/
theorem norm_duhamel_sub_le (X Y B : 𝔸) (hX : ∀ τ : ℝ, ‖exp (τ • X)‖ ≤ 1)
    (hXY : ∀ τ : ℝ, ‖exp (τ • (X + Y))‖ ≤ 1) (t : ℝ) :
    ‖duhamel (X + Y) B t - duhamel X B t‖ ≤ |t| * (|t| * ‖Y‖ * ‖B‖) := by
  unfold duhamel
  rw [← intervalIntegral.integral_sub ((continuous_duhamel_integrand _ _ t).intervalIntegrable _ _)
    ((continuous_duhamel_integrand _ _ t).intervalIntegrable _ _)]
  have h := norm_integral_le_of_norm_le_const (a := 0) (b := t) (C := |t| * ‖Y‖ * ‖B‖)
    (f := fun τ => exp ((t - τ) • (X + Y)) * B * exp (τ • (X + Y)) -
      exp ((t - τ) • X) * B * exp (τ • X)) (fun τ hτ => by
      have e1 := norm_exp_add_sub_le X Y hX hXY (t - τ)
      have e2 := norm_exp_add_sub_le X Y hX hXY τ
      have hsplit : exp ((t - τ) • (X + Y)) * B * exp (τ • (X + Y)) -
          exp ((t - τ) • X) * B * exp (τ • X) =
          (exp ((t - τ) • (X + Y)) - exp ((t - τ) • X)) * B * exp (τ • (X + Y)) +
          exp ((t - τ) • X) * B * (exp (τ • (X + Y)) - exp (τ • X)) := by noncomm_ring
      rw [hsplit]
      calc _ ≤ ‖(exp ((t - τ) • (X + Y)) - exp ((t - τ) • X)) * B * exp (τ • (X + Y))‖ +
            ‖exp ((t - τ) • X) * B * (exp (τ • (X + Y)) - exp (τ • X))‖ := norm_add_le _ _
        _ ≤ (|t - τ| * ‖Y‖) * ‖B‖ * 1 + 1 * ‖B‖ * (|τ| * ‖Y‖) := by
            gcongr
            · refine (norm_mul_le _ _).trans ?_
              gcongr
              · exact (norm_mul_le _ _).trans (by gcongr)
              · exact hXY τ
            · refine (norm_mul_le _ _).trans ?_
              gcongr
              · exact (norm_mul_le _ _).trans (by gcongr; exact hX _)
        _ = (|t - τ| + |τ|) * ‖Y‖ * ‖B‖ := by ring
        _ = |t| * ‖Y‖ * ‖B‖ := by rw [abs_sub_add_abs_eq_of_mem_uIoc hτ])
  simpa [mul_comm, mul_left_comm, mul_assoc] using h

end Banach

variable {n : ℕ}

section Norms

theorem norm_le_one_of_star_mul_self_eq_one {U : Matrix (Fin n) (Fin n) ℂ}
    (h : star U * U = 1) : ‖U‖ ≤ 1 := by
  have h1 : ‖(1 : Matrix (Fin n) (Fin n) ℂ)‖ ≤ 1 := by
    have := CStarRing.norm_star_mul_self (x := (1 : Matrix (Fin n) (Fin n) ℂ))
    rw [star_one, one_mul] at this
    nlinarith [norm_nonneg (1 : Matrix (Fin n) (Fin n) ℂ)]
  have h2 := CStarRing.norm_star_mul_self (x := U)
  rw [h] at h2
  nlinarith [norm_nonneg U]

theorem star_exp_skew_mul (H : Matrix (Fin n) (Fin n) ℂ) (hH : H.IsHermitian) (τ : ℝ) :
    star (exp (τ • (-(Complex.I • H)))) * exp (τ • (-(Complex.I • H))) = 1 := by
  rw [Matrix.star_eq_conjTranspose, ← Matrix.exp_conjTranspose]
  have hc : (τ • (-(Complex.I • H)))ᴴ = -(τ • (-(Complex.I • H))) := by
    rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_neg, Matrix.conjTranspose_smul, hH.eq]
    simp
  have h := exp_add_of_commute' (𝔸 := Matrix (Fin n) (Fin n) ℂ)
    (Commute.refl (τ • (-(Complex.I • H)))).neg_left
  rw [neg_add_cancel, NormedSpace.exp_zero] at h
  rw [hc]; exact h.symm

theorem norm_exp_skew_le (H : Matrix (Fin n) (Fin n) ℂ) (hH : H.IsHermitian) (τ : ℝ) :
    ‖exp (τ • (-(Complex.I • H)))‖ ≤ 1 :=
  norm_le_one_of_star_mul_self_eq_one (star_exp_skew_mul H hH τ)

/-- Euclidean (ℓ²) vector attached to a coordinate vector. -/
abbrev l2 (x : Fin n → ℂ) : EuclideanSpace ℂ (Fin n) := WithLp.toLp 2 x

theorem dot_eq_inner (x y : Fin n → ℂ) : star x ⬝ᵥ y = inner ℂ (l2 x) (l2 y) := by
  rw [EuclideanSpace.inner_toLp_toLp, dotProduct_comm]

theorem norm_dot_mulVec_le (x y : Fin n → ℂ) (A : Matrix (Fin n) (Fin n) ℂ) :
    ‖star x ⬝ᵥ (A *ᵥ y)‖ ≤ ‖A‖ * ‖l2 x‖ * ‖l2 y‖ := by
  rw [dot_eq_inner]
  calc ‖inner ℂ (l2 x) (l2 (A *ᵥ y))‖ ≤ ‖l2 x‖ * ‖l2 (A *ᵥ y)‖ := norm_inner_le_norm _ _
    _ ≤ ‖l2 x‖ * (‖A‖ * ‖l2 y‖) := by
        gcongr; exact Matrix.l2_opNorm_mulVec A (l2 y)
    _ = ‖A‖ * ‖l2 x‖ * ‖l2 y‖ := by ring

theorem norm_l2_of_unit (x : Fin n → ℂ) (h : star x ⬝ᵥ x = 1) : ‖l2 x‖ = 1 := by
  have h1 : ‖l2 x‖ ^ 2 = RCLike.re (inner ℂ (l2 x) (l2 x)) :=
    InnerProductSpace.norm_sq_eq_re_inner (𝕜 := ℂ) _
  rw [← dot_eq_inner, h] at h1
  have h0 := norm_nonneg (l2 x)
  simp at h1
  rcases h1 with h | h
  · exact h
  · linarith

theorem unitary_dot (U : Matrix (Fin n) (Fin n) ℂ) (hU : star U * U = 1) (x y : Fin n → ℂ) :
    star (U *ᵥ x) ⬝ᵥ (U *ᵥ y) = star x ⬝ᵥ y := by
  rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec,
    ← Matrix.star_eq_conjTranspose, hU, Matrix.one_mulVec]

theorem herm_dot_star (A : Matrix (Fin n) (Fin n) ℂ) (hA : A.IsHermitian) (x y : Fin n → ℂ) :
    star (star x ⬝ᵥ (A *ᵥ y)) = star y ⬝ᵥ (A *ᵥ x) := by
  rw [← Matrix.star_dotProduct_star, star_star, Matrix.star_mulVec, hA.eq,
    ← Matrix.dotProduct_mulVec]

theorem herm_dot_im (A : Matrix (Fin n) (Fin n) ℂ) (hA : A.IsHermitian) (x : Fin n → ℂ) :
    (star x ⬝ᵥ (A *ᵥ x)).im = 0 := by
  have h := herm_dot_star A hA x x
  have := congrArg Complex.im h
  simp only [Complex.star_def, Complex.conj_im] at this
  linarith

/-- `‖Π − ½‖ ≤ ½` for an orthogonal projector. -/
theorem norm_proj_sub_half_le (Q : Matrix (Fin n) (Fin n) ℂ) (hQh : Q.IsHermitian)
    (hQi : Q * Q = Q) : ‖Q - (1/2 : ℂ) • 1‖ ≤ 1/2 := by
  set R : Matrix (Fin n) (Fin n) ℂ := (2 : ℂ) • Q - 1
  have hR : star R * R = 1 := by
    have hs : star R = R := by
      simp only [R, star_sub, star_one, star_smul, Matrix.star_eq_conjTranspose, hQh.eq]
      simp
    rw [hs]
    simp only [R, sub_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul, hQi, smul_smul,
      Matrix.one_mul, Matrix.mul_one]
    module
  have hn := norm_le_one_of_star_mul_self_eq_one hR
  have he : Q - (1/2 : ℂ) • 1 = (1/2 : ℂ) • R := by
    simp only [R, smul_sub, smul_smul]; norm_num
  rw [he, norm_smul]
  have : ‖(1/2 : ℂ)‖ = 1/2 := by simp
  rw [this]; linarith

theorem norm_proj_le (Q : Matrix (Fin n) (Fin n) ℂ) (hQh : Q.IsHermitian) (hQi : Q * Q = Q) :
    ‖Q‖ ≤ 1 := by
  have h := CStarRing.norm_star_mul_self (x := Q)
  rw [Matrix.star_eq_conjTranspose, hQh.eq, hQi] at h
  nlinarith [norm_nonneg Q]

theorem norm_l2_mulVec_le (A : Matrix (Fin n) (Fin n) ℂ) (x : Fin n → ℂ) :
    ‖l2 (A *ᵥ x)‖ ≤ ‖A‖ * ‖l2 x‖ := Matrix.l2_opNorm_mulVec A (l2 x)

end Norms

namespace VibronicModel

variable {P N : ℕ} (M : VibronicModel n P N)

/-- Propagator generator `X(θ) = −i H(θ)` and direction generator `B(v) = −i G_v`. -/
def genX (θ : Fin P → ℝ) : Matrix (Fin n) (Fin n) ℂ := -(Complex.I • M.ham θ)
def genB (v : Fin P → ℝ) : Matrix (Fin n) (Fin n) ℂ := -(Complex.I • M.gdir v)

theorem gdir_herm (v : Fin P → ℝ) : (M.gdir v).IsHermitian := by
  unfold gdir Matrix.IsHermitian
  rw [Matrix.conjTranspose_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Matrix.conjTranspose_smul, (M.G_herm i).eq, Complex.star_def, Complex.conj_ofReal]

theorem prop_eq_genX (θ : Fin P → ℝ) (t : ℝ) : M.prop θ t = NormedSpace.exp (t • M.genX θ) :=
  M.prop_eq_exp θ t

theorem star_prop_mul (θ : Fin P → ℝ) (t : ℝ) : star (M.prop θ t) * M.prop θ t = 1 := by
  rw [prop_eq_exp]; exact star_exp_skew_mul _ (M.ham_herm θ) t

theorem norm_exp_genX_le (θ : Fin P → ℝ) (τ : ℝ) : ‖NormedSpace.exp (τ • M.genX θ)‖ ≤ 1 :=
  norm_exp_skew_le _ (M.ham_herm θ) τ

theorem genX_line (θ v : Fin P → ℝ) (s : ℝ) :
    M.genX (θ + s • v) = M.genX θ + s • M.genB v := by
  rw [genX, genX, genB, ham_line, smul_add, neg_add, smul_comm, ← Complex.coe_smul, smul_neg]

theorem norm_genB (v : Fin P → ℝ) (c : ℝ) :
    ‖-(Complex.I • (M.gdir v - (c : ℂ) • 1))‖ = ‖M.gdir v - (c : ℂ) • 1‖ := by
  rw [norm_neg, norm_smul]; simp

theorem state_unit (θ : Fin P → ℝ) (t : ℝ) : star (M.state θ t) ⬝ᵥ M.state θ t = 1 := by
  unfold state; rw [unitary_dot _ (M.star_prop_mul θ t), M.ψ0_norm]

/-- Duhamel derivative of the propagator along `v`. -/
def dU (θ v : Fin P → ℝ) (t : ℝ) : Matrix (Fin n) (Fin n) ℂ := duhamel (M.genX θ) (M.genB v) t

theorem hasDerivAt_prop_dir (θ v : Fin P → ℝ) (t : ℝ) :
    HasDerivAt (fun s : ℝ => M.prop (θ + s • v) t) (M.dU θ v t) 0 := by
  have : (fun s : ℝ => M.prop (θ + s • v) t) = fun s : ℝ => NormedSpace.exp (t • (M.genX θ + s • M.genB v)) := by
    funext s; rw [prop_eq_genX, genX_line]
  rw [this]
  exact hasDerivAt_exp_param _ _ t

theorem norm_dU_le (θ v : Fin P → ℝ) (t : ℝ) : ‖M.dU θ v t‖ ≤ |t| * ‖M.gdir v‖ := by
  have h := norm_duhamel_le (M.genX θ) (M.genB v) (M.norm_exp_genX_le θ) t
  have hB : ‖M.genB v‖ = ‖M.gdir v‖ := by rw [genB, norm_neg, norm_smul]; simp
  rwa [hB] at h

/-- Expectation functional on matrices `A ↦ Re⟨ψ₀, A ψ₀⟩`. -/
def expectM : Matrix (Fin n) (Fin n) ℂ →ₗ[ℝ] ℝ where
  toFun A := (star M.ψ0 ⬝ᵥ (A *ᵥ M.ψ0)).re
  map_add' A B := by simp [Matrix.add_mulVec, dotProduct_add]
  map_smul' r A := by
    simp only [RingHom.id_apply, smul_eq_mul]
    rw [Matrix.smul_mulVec, dotProduct_smul, Complex.real_smul, Complex.re_ofReal_mul]

theorem dot_quad (U V A : Matrix (Fin n) (Fin n) ℂ) :
    star M.ψ0 ⬝ᵥ ((star U * A * V) *ᵥ M.ψ0) = star (U *ᵥ M.ψ0) ⬝ᵥ (A *ᵥ (V *ᵥ M.ψ0)) := by
  rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec,
    Matrix.star_eq_conjTranspose]

/-- Derivative of a quadratic expectation `Re⟨ψ(s), Q ψ(s)⟩` along a parameter line. -/
theorem hasDerivAt_quad (Q : Matrix (Fin n) (Fin n) ℂ) (hQ : Q.IsHermitian) (θ v : Fin P → ℝ)
    (t : ℝ) :
    HasDerivAt (fun s : ℝ => (star (M.state (θ + s • v) t) ⬝ᵥ (Q *ᵥ M.state (θ + s • v) t)).re)
      (2 * (star (M.state θ t) ⬝ᵥ (Q *ᵥ (M.dU θ v t *ᵥ M.ψ0))).re) 0 := by
  set f : ℝ → Matrix (Fin n) (Fin n) ℂ := fun s => M.prop (θ + s • v) t
  have hf : HasDerivAt f (M.dU θ v t) 0 := M.hasDerivAt_prop_dir θ v t
  have hg := ((hf.star).mul_const Q).mul hf
  set L := LinearMap.toContinuousLinearMap M.expectM
  have hLapp : ∀ A, L A = (star M.ψ0 ⬝ᵥ (A *ᵥ M.ψ0)).re := fun A => rfl
  have hL := L.hasFDerivAt.comp_hasDerivAt (0:ℝ) hg
  have hfun : (fun s : ℝ => (star (M.state (θ + s • v) t) ⬝ᵥ (Q *ᵥ M.state (θ + s • v) t)).re) =
      ⇑L ∘ ((fun y => star (f y) * Q) * f) := by
    funext s
    rw [Function.comp_apply, Pi.mul_apply, hLapp, dot_quad]
    rfl
  rw [hfun]
  convert hL using 1
  have hf0 : f 0 = M.prop θ t := by simp [f]
  change _ = (star M.ψ0 ⬝ᵥ ((star (M.dU θ v t) * Q * f 0 + star (f 0) * Q * M.dU θ v t)
    *ᵥ M.ψ0)).re
  rw [hf0, Matrix.add_mulVec, dotProduct_add, Complex.add_re, dot_quad, dot_quad]
  have key := congrArg Complex.re (herm_dot_star Q hQ (M.prop θ t *ᵥ M.ψ0) (M.dU θ v t *ᵥ M.ψ0))
  rw [Complex.star_def, Complex.conj_re] at key
  unfold state
  rw [← key]
  ring

/-- D3 (directional): `∂_v p_a(t) = 2 Re⟨ψ(t), Π_a ∂_vψ(t)⟩`. -/
theorem hasDerivAt_pop_schr (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) :
    HasDerivAt (fun s : ℝ => M.pop a t (θ + s • v))
      (2 * (star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ (M.dU θ v t *ᵥ M.ψ0))).re) 0 :=
  M.hasDerivAt_quad (M.proj a) (M.proj_herm a) θ v t

/-- Norm conservation: `Re⟨ψ, ∂_vψ⟩ = 0`. -/
theorem re_state_dot_dU (θ v : Fin P → ℝ) (t : ℝ) :
    (star (M.state θ t) ⬝ᵥ (M.dU θ v t *ᵥ M.ψ0)).re = 0 := by
  have h := M.hasDerivAt_quad 1 Matrix.isHermitian_one θ v t
  have hc : (fun s : ℝ => (star (M.state (θ + s • v) t) ⬝ᵥ
      ((1 : Matrix (Fin n) (Fin n) ℂ) *ᵥ M.state (θ + s • v) t)).re) = fun _ => 1 := by
    funext s; rw [Matrix.one_mulVec, M.state_unit]; simp
  rw [hc] at h
  have := h.unique (hasDerivAt_const (0:ℝ) (1:ℝ))
  rw [Matrix.one_mulVec] at this
  linarith

theorem dpopDir_eq_schr (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) :
    M.dpopDir a t θ v = 2 * (star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ (M.dU θ v t *ᵥ M.ψ0))).re :=
  (M.hasDerivAt_pop_schr a t θ v).deriv

/-- SHARP SENSITIVITY BOUND (gauge-optimal quantum speed limit for populations):
for every real `c`, `|∂_v p_a(t)| ≤ |t| · ‖G_v − c·1‖` (spectral norm). Optimising over `c` gives
`|t| (λ_max(G_v) − λ_min(G_v)) / 2`; the bound is attained for a driven qubit. -/
theorem abs_dpopDir_le_gauge (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) (c : ℝ) :
    |M.dpopDir a t θ v| ≤ |t| * ‖M.gdir v - (c : ℂ) • 1‖ := by
  set X := M.genX θ
  set B := M.genB v
  set U := NormedSpace.exp (t • X)
  set Cc : Matrix (Fin n) (Fin n) ℂ := (Complex.I * c) • 1 with hCdef
  set B' : Matrix (Fin n) (Fin n) ℂ := -(Complex.I • (M.gdir v - (c : ℂ) • 1))
  have hBC : B' = B + Cc := by
    ext i j
    simp only [B', B, Cc, genB, Matrix.neg_apply, Matrix.smul_apply, Matrix.sub_apply,
      Matrix.add_apply, Matrix.one_apply, smul_eq_mul]
    split_ifs <;> ring
  have hCcomm : Commute Cc X := (Commute.one_left X).smul_left _
  have hD' : duhamel X B' t = M.dU θ v t + t • (Cc * U) := by
    rw [hBC]; exact duhamel_add_central X B Cc hCcomm t
  have hU : M.state θ t = U *ᵥ M.ψ0 := by simp only [state, prop_eq_genX, U, X]
  set u := M.state θ t
  set d := M.dU θ v t *ᵥ M.ψ0
  set Ph : Matrix (Fin n) (Fin n) ℂ := M.proj a - (1/2 : ℂ) • 1
  have hPh : Ph.IsHermitian := by
    unfold Matrix.IsHermitian
    rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_smul, Matrix.conjTranspose_one,
      (M.proj_herm a).eq]
    congr 2
    simp
  set k : ℂ := (t : ℂ) * (Complex.I * c)
  have hd' : duhamel X B' t *ᵥ M.ψ0 = d + k • u := by
    rw [hD', Matrix.add_mulVec, Matrix.smul_mulVec, hCdef, Matrix.smul_mul, Matrix.one_mul,
      Matrix.smul_mulVec, ← hU, ← Complex.coe_smul, smul_smul]
  have e1 : star u ⬝ᵥ (Ph *ᵥ d) = star u ⬝ᵥ (M.proj a *ᵥ d) - (1/2 : ℂ) * (star u ⬝ᵥ d) := by
    simp only [Ph, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
      dotProduct_smul, smul_eq_mul]
  have e2 : (star u ⬝ᵥ (Ph *ᵥ u)).im = 0 := herm_dot_im Ph hPh u
  have e3 : (star u ⬝ᵥ d).re = 0 := M.re_state_dot_dU θ v t
  have hkey : (star u ⬝ᵥ (M.proj a *ᵥ d)).re =
      (star u ⬝ᵥ (Ph *ᵥ (duhamel X B' t *ᵥ M.ψ0))).re := by
    rw [hd', Matrix.mulVec_add, Matrix.mulVec_smul, dotProduct_add, dotProduct_smul, smul_eq_mul,
      e1, Complex.add_re, Complex.sub_re, Complex.mul_re, Complex.mul_re, e2, e3]
    simp [k]
  have hval := M.dpopDir_eq_schr a t θ v
  rw [hval, hkey]
  have hnD := norm_duhamel_le X B' (M.norm_exp_genX_le θ) t
  have hnP := norm_proj_sub_half_le (M.proj a) (M.proj_herm a) (M.proj_idem a)
  calc |2 * (star u ⬝ᵥ (Ph *ᵥ (duhamel X B' t *ᵥ M.ψ0))).re|
      = 2 * |(star u ⬝ᵥ ((Ph * duhamel X B' t) *ᵥ M.ψ0)).re| := by
        rw [abs_mul, Matrix.mulVec_mulVec]; norm_num
    _ ≤ 2 * ‖star u ⬝ᵥ ((Ph * duhamel X B' t) *ᵥ M.ψ0)‖ := by
        gcongr; exact Complex.abs_re_le_norm _
    _ ≤ 2 * (‖Ph * duhamel X B' t‖ * ‖l2 u‖ * ‖l2 M.ψ0‖) := by
        gcongr; exact norm_dot_mulVec_le _ _ _
    _ = 2 * ‖Ph * duhamel X B' t‖ := by
        rw [norm_l2_of_unit u (M.state_unit θ t), norm_l2_of_unit _ M.ψ0_norm]; ring
    _ ≤ 2 * (1/2 * (|t| * ‖B'‖)) := by
        gcongr
        exact (norm_mul_le _ _).trans
          (mul_le_mul hnP hnD (norm_nonneg _) (by norm_num))
    _ = |t| * ‖M.gdir v - (c : ℂ) • 1‖ := by
        rw [M.norm_genB v c]; ring


/-- Lipschitz dependence of a population derivative on the base point (gives D5):
`|∂_v p_a(θ + s w) − ∂_v p_a(θ)| ≤ 4 t² ‖G_v‖ ‖G_w‖ |s|`. -/
theorem abs_dpopDir_sub_le (a : Fin N) (t : ℝ) (θ v w : Fin P → ℝ) (s : ℝ) :
    |M.dpopDir a t (θ + s • w) v - M.dpopDir a t θ v| ≤
      4 * t ^ 2 * ‖M.gdir v‖ * ‖M.gdir w‖ * |s| := by
  set X := M.genX θ
  set Y : Matrix (Fin n) (Fin n) ℂ := s • M.genB w
  have hXY : M.genX (θ + s • w) = X + Y := M.genX_line θ w s
  have hY : ‖Y‖ = |s| * ‖M.gdir w‖ := by
    simp only [Y, norm_smul, genB, norm_neg, Real.norm_eq_abs]; simp
  have hBv : ‖M.genB v‖ = ‖M.gdir v‖ := by simp [genB, norm_smul]
  have hcX : ∀ τ : ℝ, ‖NormedSpace.exp (τ • X)‖ ≤ 1 := M.norm_exp_genX_le θ
  have hcXY : ∀ τ : ℝ, ‖NormedSpace.exp (τ • (X + Y))‖ ≤ 1 := by
    intro τ; rw [← hXY]; exact M.norm_exp_genX_le _ τ
  set u := M.state θ t
  set u' := M.state (θ + s • w) t
  set D := M.dU θ v t
  set D' := M.dU (θ + s • w) v t
  have hD'D : D' = duhamel (X + Y) (M.genB v) t := by simp only [D', dU, hXY]
  have hDD : ‖D' - D‖ ≤ |t| * (|t| * ‖Y‖ * ‖M.genB v‖) := by
    rw [hD'D]; exact norm_duhamel_sub_le X Y _ hcX hcXY t
  have hD' : ‖D'‖ ≤ |t| * ‖M.gdir v‖ := M.norm_dU_le _ v t
  have huu : ‖l2 (u' - u)‖ ≤ |t| * ‖Y‖ := by
    have : u' - u = (NormedSpace.exp (t • (X + Y)) - NormedSpace.exp (t • X)) *ᵥ M.ψ0 := by
      simp only [u', u, state, prop_eq_genX, hXY, Matrix.sub_mulVec, X]
    rw [this]
    refine (norm_l2_mulVec_le _ _).trans ?_
    rw [norm_l2_of_unit _ M.ψ0_norm, mul_one]
    exact norm_exp_add_sub_le X Y hcX hcXY t
  have hP := norm_proj_le (M.proj a) (M.proj_herm a) (M.proj_idem a)
  have hu1 := norm_l2_of_unit u (M.state_unit θ t)
  have hψ1 := norm_l2_of_unit _ M.ψ0_norm
  rw [M.dpopDir_eq_schr, M.dpopDir_eq_schr]
  have hsplit : star u' ⬝ᵥ (M.proj a *ᵥ (D' *ᵥ M.ψ0)) - star u ⬝ᵥ (M.proj a *ᵥ (D *ᵥ M.ψ0)) =
      star (u' - u) ⬝ᵥ ((M.proj a * D') *ᵥ M.ψ0) + star u ⬝ᵥ ((M.proj a * (D' - D)) *ᵥ M.ψ0) := by
    simp only [star_sub, sub_dotProduct, Matrix.mul_sub, Matrix.sub_mulVec, dotProduct_sub,
      ← Matrix.mulVec_mulVec]
    ring
  have h1 : ‖star (u' - u) ⬝ᵥ ((M.proj a * D') *ᵥ M.ψ0)‖ ≤ (|t| * ‖M.gdir v‖) * (|t| * ‖Y‖) := by
    refine (norm_dot_mulVec_le _ _ _).trans ?_
    rw [hψ1, mul_one, mul_comm]
    gcongr
    exact (norm_mul_le _ _).trans (by nlinarith [norm_nonneg D', norm_nonneg (M.proj a)])
  have h2 : ‖star u ⬝ᵥ ((M.proj a * (D' - D)) *ᵥ M.ψ0)‖ ≤ |t| * (|t| * ‖Y‖ * ‖M.genB v‖) := by
    refine (norm_dot_mulVec_le _ _ _).trans ?_
    rw [hψ1, hu1, mul_one, mul_one]
    exact (norm_mul_le _ _).trans (by nlinarith [norm_nonneg (D' - D), norm_nonneg (M.proj a)])
  calc |2 * (star u' ⬝ᵥ (M.proj a *ᵥ (D' *ᵥ M.ψ0))).re -
          2 * (star u ⬝ᵥ (M.proj a *ᵥ (D *ᵥ M.ψ0))).re|
      = 2 * |(star u' ⬝ᵥ (M.proj a *ᵥ (D' *ᵥ M.ψ0)) -
          star u ⬝ᵥ (M.proj a *ᵥ (D *ᵥ M.ψ0))).re| := by
        rw [← mul_sub, abs_mul, Complex.sub_re]; norm_num
    _ ≤ 2 * ‖star (u' - u) ⬝ᵥ ((M.proj a * D') *ᵥ M.ψ0) +
          star u ⬝ᵥ ((M.proj a * (D' - D)) *ᵥ M.ψ0)‖ := by
        rw [hsplit]; gcongr; exact Complex.abs_re_le_norm _
    _ ≤ 2 * ((|t| * ‖M.gdir v‖) * (|t| * ‖Y‖) + |t| * (|t| * ‖Y‖ * ‖M.genB v‖)) := by
        gcongr; exact (norm_add_le _ _).trans (add_le_add h1 h2)
    _ = 4 * t ^ 2 * ‖M.gdir v‖ * ‖M.gdir w‖ * |s| := by
        rw [hY, hBv]
        have : |t| * |t| = t ^ 2 := by rw [← abs_mul, ← sq, abs_of_nonneg (sq_nonneg t)]
        nlinarith [this]

end VibronicModel

end Helios
