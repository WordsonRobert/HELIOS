/-
HeliosTheory/Duhamel.lean — calculus of the exponential in a Banach algebra.

General (molecule-independent) results used by the dynamics block D:
  * `exp_smul_add_eq`      variation of parameters (exact, no smallness):
        exp(t(X+Y)) = exp(tX) + ∫₀ᵗ exp((t−τ)X) Y exp(τ(X+Y)) dτ
  * `hasDerivAt_exp_param` Duhamel formula for the parameter derivative of exp(t(X+sB))
  * `hasDerivAt_duhamel`   time derivative of the Duhamel kernel
  * norm bounds for contractive exponentials
  * `eq_exp_of_hasDerivAt` uniqueness for linear ODEs (via the integrating factor)
  * Krylov / Cayley–Hamilton lemmas: an exponential orbit `t ↦ φ(exp(tT) x₀)` in a finite-
    dimensional space vanishes identically iff its first `dim` moments `φ(Tᵏ x₀)` vanish, iff it
    vanishes on some nonempty open set.
-/
import Mathlib

open NormedSpace Filter Topology intervalIntegral

noncomputable section

namespace Helios

section Banach

variable {𝔸 : Type*} [NormedRing 𝔸] [NormedAlgebra ℝ 𝔸] [CompleteSpace 𝔸]

theorem hasDerivAt_exp_sub_smul (X : 𝔸) (c t : ℝ) :
    HasDerivAt (fun u : ℝ => exp ((c - u) • X)) (-(X * exp ((c - t) • X))) t := by
  have h1 : HasDerivAt (fun u : ℝ => c - u) (-1) t := (hasDerivAt_id' t).const_sub c
  have h2 := hasDerivAt_exp_smul_const' (𝕂 := ℝ) X (c - t)
  have := h2.scomp t h1
  simpa [Function.comp_def] using this

theorem exp_add_of_commute' {x y : 𝔸} (h : Commute x y) : exp (x + y) = exp x * exp y :=
  exp_add_of_commute_of_mem_ball (𝕂 := ℝ) h
    ((expSeries_radius_eq_top ℝ 𝔸).symm ▸ edist_lt_top _ _)
    ((expSeries_radius_eq_top ℝ 𝔸).symm ▸ edist_lt_top _ _)

theorem exp_continuous' : Continuous (exp : 𝔸 → 𝔸) :=
  continuous_iff_continuousAt.2 fun x => (NormedSpace.exp_analytic (𝕂 := ℝ) x).continuousAt

theorem continuous_exp_smul (X : 𝔸) : Continuous fun u : ℝ => exp (u • X) :=
  exp_continuous'.comp (continuous_id.smul continuous_const)

/-- Variation of parameters (exact). -/
theorem exp_smul_add_eq (X Y : 𝔸) (t : ℝ) :
    exp (t • (X + Y)) = exp (t • X) +
      ∫ τ in (0:ℝ)..t, exp ((t - τ) • X) * Y * exp (τ • (X + Y)) := by
  let g : ℝ → 𝔸 := fun u => exp ((t - u) • X) * exp (u • (X + Y))
  have hg : ∀ u, HasDerivAt g (exp ((t - u) • X) * Y * exp (u • (X + Y))) u := by
    intro u
    have h := (hasDerivAt_exp_sub_smul X t u).mul (hasDerivAt_exp_smul_const' (𝕂 := ℝ) (X + Y) u)
    convert h using 1
    have hc : X * exp ((t - u) • X) = exp ((t - u) • X) * X :=
      ((Commute.refl X).smul_right (t - u)).exp_right.eq
    rw [hc]
    noncomm_ring
  have hcont : Continuous fun u : ℝ => exp ((t - u) • X) * Y * exp (u • (X + Y)) := by
    have h1 : Continuous fun u : ℝ => exp ((t - u) • X) :=
      exp_continuous'.comp ((continuous_const.sub continuous_id).smul continuous_const)
    exact (h1.mul continuous_const).mul (continuous_exp_smul _)
  have hftc := integral_eq_sub_of_hasDerivAt (fun u _ => hg u) (hcont.intervalIntegrable 0 t)
  rw [hftc]
  simp [g]

/-- The Duhamel kernel `∫₀ᵗ exp((t−τ)X) B exp(τX) dτ`. -/
def duhamel (X B : 𝔸) (t : ℝ) : 𝔸 :=
  ∫ τ in (0:ℝ)..t, exp ((t - τ) • X) * B * exp (τ • X)

/-- Duhamel formula: derivative of `s ↦ exp(t(X + sB))` at `s = 0`. -/
theorem hasDerivAt_exp_param (X B : 𝔸) (t : ℝ) :
    HasDerivAt (fun s : ℝ => exp (t • (X + s • B))) (duhamel X B t) 0 := by
  let K : ℝ → 𝔸 := fun s => ∫ τ in (0:ℝ)..t, exp ((t - τ) • X) * B * exp (τ • (X + s • B))
  have hKc : Continuous K := by
    apply continuous_parametric_intervalIntegral_of_continuous'
    have h1 : Continuous fun p : ℝ × ℝ => exp ((t - p.2) • X) :=
      exp_continuous'.comp ((continuous_const.sub continuous_snd).smul continuous_const)
    have h2 : Continuous fun p : ℝ × ℝ => exp (p.2 • (X + p.1 • B)) :=
      exp_continuous'.comp (continuous_snd.smul (continuous_const.add
        (continuous_fst.smul continuous_const)))
    exact (h1.mul continuous_const).mul h2
  have hK0 : K 0 = duhamel X B t := by simp [K, duhamel]
  have hslope : ∀ s : ℝ, s ≠ 0 →
      slope (fun s : ℝ => exp (t • (X + s • B))) 0 s = K s := by
    intro s hs
    rw [slope_def_module]
    simp only [sub_zero, zero_smul, add_zero]
    rw [exp_smul_add_eq X (s • B) t, add_sub_cancel_left]
    have : (fun τ => exp ((t - τ) • X) * (s • B) * exp (τ • (X + s • B))) =
        fun τ => s • (exp ((t - τ) • X) * B * exp (τ • (X + s • B))) := by
      funext τ; rw [mul_smul_comm, smul_mul_assoc]
    rw [this, intervalIntegral.integral_smul, smul_smul, inv_mul_cancel₀ hs, one_smul]
  rw [hasDerivAt_iff_tendsto_slope, ← hK0]
  have hT : Tendsto K (𝓝[≠] (0:ℝ)) (𝓝 (K 0)) :=
    (hKc.tendsto 0).mono_left nhdsWithin_le_nhds
  refine hT.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with s hs
  exact (hslope s hs).symm

/-- Duhamel formula at an arbitrary base point `s₀`. -/
theorem hasDerivAt_exp_param' (X B : 𝔸) (t s₀ : ℝ) :
    HasDerivAt (fun s : ℝ => exp (t • (X + s • B))) (duhamel (X + s₀ • B) B t) s₀ := by
  have h0 := hasDerivAt_exp_param (X + s₀ • B) B t
  rw [← sub_self s₀] at h0
  have h := HasDerivAt.comp_sub_const s₀ s₀ h0
  convert h using 2 with s
  congr 2
  rw [add_assoc, ← add_smul, add_sub_cancel]

theorem duhamel_zero (X B : 𝔸) : duhamel X B 0 = 0 := by simp [duhamel]

theorem continuous_duhamel_integrand (X B : 𝔸) (t : ℝ) :
    Continuous fun τ : ℝ => exp ((t - τ) • X) * B * exp (τ • X) := by
  have h1 : Continuous fun u : ℝ => exp ((t - u) • X) :=
    exp_continuous'.comp ((continuous_const.sub continuous_id).smul continuous_const)
  exact (h1.mul continuous_const).mul (continuous_exp_smul _)

/-- Norm bound for the Duhamel kernel when all exponentials are contractive. -/
theorem norm_duhamel_le (X B : 𝔸) (hX : ∀ τ : ℝ, ‖exp (τ • X)‖ ≤ 1) (t : ℝ) :
    ‖duhamel X B t‖ ≤ |t| * ‖B‖ := by
  unfold duhamel
  have h := norm_integral_le_of_norm_le_const (a := 0) (b := t) (C := ‖B‖)
    (f := fun τ => exp ((t - τ) • X) * B * exp (τ • X)) (fun τ _ => by
      calc ‖exp ((t - τ) • X) * B * exp (τ • X)‖
          ≤ ‖exp ((t - τ) • X)‖ * ‖B‖ * ‖exp (τ • X)‖ := by
            refine (norm_mul_le _ _).trans ?_
            gcongr
            exact norm_mul_le _ _
        _ ≤ 1 * ‖B‖ * 1 := by gcongr; exacts [hX _, hX _]
        _ = ‖B‖ := by ring)
  simpa [mul_comm] using h

/-- Lipschitz dependence of the exponential on the generator (contractive case). -/
theorem norm_exp_add_sub_le (X Y : 𝔸) (hX : ∀ τ : ℝ, ‖exp (τ • X)‖ ≤ 1)
    (hXY : ∀ τ : ℝ, ‖exp (τ • (X + Y))‖ ≤ 1) (t : ℝ) :
    ‖exp (t • (X + Y)) - exp (t • X)‖ ≤ |t| * ‖Y‖ := by
  rw [exp_smul_add_eq X Y t, add_sub_cancel_left]
  have h := norm_integral_le_of_norm_le_const (a := 0) (b := t) (C := ‖Y‖)
    (f := fun τ => exp ((t - τ) • X) * Y * exp (τ • (X + Y))) (fun τ _ => by
      calc ‖exp ((t - τ) • X) * Y * exp (τ • (X + Y))‖
          ≤ ‖exp ((t - τ) • X)‖ * ‖Y‖ * ‖exp (τ • (X + Y))‖ := by
            refine (norm_mul_le _ _).trans ?_
            gcongr
            exact norm_mul_le _ _
        _ ≤ 1 * ‖Y‖ * 1 := by gcongr; exacts [hX _, hXY _]
        _ = ‖Y‖ := by ring)
  simpa [mul_comm] using h

theorem exp_smul_mul_exp_neg_smul (X : 𝔸) (t : ℝ) : exp (t • X) * exp ((-t) • X) = 1 := by
  rw [← exp_add_of_commute' ((Commute.refl X).smul_left t |>.smul_right (-t)), ← add_smul,
    add_neg_cancel, zero_smul, exp_zero]

theorem duhamel_eq_mul (X B : 𝔸) (t : ℝ) :
    duhamel X B t = exp (t • X) * ∫ τ in (0:ℝ)..t, exp ((-τ) • X) * B * exp (τ • X) := by
  have hcont : Continuous fun τ : ℝ => exp ((-τ) • X) * B * exp (τ • X) := by
    exact ((exp_continuous'.comp (continuous_neg.smul continuous_const)).mul
      continuous_const).mul (continuous_exp_smul _)
  have hL := (ContinuousLinearMap.mul ℝ 𝔸 (exp (t • X))).intervalIntegral_comp_comm
    (hcont.intervalIntegrable (μ := MeasureTheory.volume) 0 t)
  simp only [ContinuousModule.End.mul_apply'] at hL
  rw [← hL]
  unfold duhamel
  congr 1
  funext τ
  simp only [ContinuousModule.End.mul_apply']
  rw [sub_eq_add_neg, add_smul, exp_add_of_commute' ((Commute.refl X).smul_left t |>.smul_right _)]
  noncomm_ring

/-- Time derivative of the Duhamel kernel: `D' = X D + B exp(tX)`. -/
theorem hasDerivAt_duhamel (X B : 𝔸) (t : ℝ) :
    HasDerivAt (duhamel X B) (X * duhamel X B t + B * exp (t • X)) t := by
  have hcont : Continuous fun τ : ℝ => exp ((-τ) • X) * B * exp (τ • X) := by
    exact ((exp_continuous'.comp (continuous_neg.smul continuous_const)).mul
      continuous_const).mul (continuous_exp_smul _)
  have hI := (hcont.integral_hasStrictDerivAt 0 t).hasDerivAt
  have hE := hasDerivAt_exp_smul_const' (𝕂 := ℝ) X t
  have h := hE.mul hI
  have hfun : duhamel X B = fun u => exp (u • X) *
      ∫ τ in (0:ℝ)..u, exp ((-τ) • X) * B * exp (τ • X) := by
    funext u; exact duhamel_eq_mul X B u
  have h' : HasDerivAt (duhamel X B) ((X * exp (t • X) *
      ∫ τ in (0:ℝ)..t, exp ((-τ) • X) * B * exp (τ • X)) +
      exp (t • X) * (exp ((-t) • X) * B * exp (t • X))) t := by
    rw [hfun]; exact h
  convert h' using 1
  rw [duhamel_eq_mul]
  have h1 : exp (t • X) * (exp ((-t) • X) * B * exp (t • X)) = B * exp (t • X) := by
    rw [← mul_assoc, ← mul_assoc, exp_smul_mul_exp_neg_smul, one_mul]
  rw [h1, mul_assoc]

end Banach

section ODE

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [CompleteSpace V]

/-- Uniqueness for the linear ODE `W' = T W`: every solution is `exp(tT) W(0)`. -/
theorem eq_exp_of_hasDerivAt (T : V →L[ℝ] V) (W : ℝ → V)
    (hW : ∀ t, HasDerivAt W (T (W t)) t) (t : ℝ) : W t = exp (t • T) (W 0) := by
  let g : ℝ → V := fun u => exp ((0 - u) • T) (W u)
  have hg : ∀ u, HasDerivAt g 0 u := by
    intro u
    have h := (hasDerivAt_exp_sub_smul T 0 u).clm_apply (hW u)
    convert h using 1
    have hc : T * exp ((0 - u) • T) = exp ((0 - u) • T) * T :=
      ((Commute.refl T).smul_right (0 - u)).exp_right.eq
    rw [ContinuousLinearMap.neg_apply, hc, ContinuousModule.End.mul_apply]
    abel
  have hconst : g t = g 0 :=
    is_const_of_deriv_eq_zero (fun u => (hg u).differentiableAt) (fun u => (hg u).deriv) t 0
  have hg0 : g 0 = W 0 := by simp [g]
  have hinv : exp (t • T) * exp ((0 - t) • T) = 1 := by
    rw [zero_sub]; exact exp_smul_mul_exp_neg_smul T t
  calc W t = (exp (t • T) * exp ((0 - t) • T)) (W t) := by rw [hinv]; rfl
    _ = exp (t • T) (g t) := rfl
    _ = exp (t • T) (W 0) := by rw [hconst, hg0]

end ODE

section Krylov

variable {V F : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Cayley–Hamilton step: if the first `dim V` moments `φ(Tᵏ x₀)` vanish, all of them do. -/
theorem moments_vanish_of_first (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V)
    (h : ∀ k < Module.finrank ℝ V, φ ((T ^ k) x₀) = 0) : ∀ k, φ ((T ^ k) x₀) = 0 := by
  set f : V →ₗ[ℝ] V := (T : V →ₗ[ℝ] V)
  set d := Module.finrank ℝ V
  have hpow : ∀ k, ((T ^ k : V →L[ℝ] V) : V →ₗ[ℝ] V) = f ^ k := by
    intro k; exact ContinuousLinearMap.coe_pow T k
  have happ : ∀ k (x : V), (T ^ k) x = (f ^ k) x := by
    intro k x; rw [← hpow k]; rfl
  have hCH := LinearMap.aeval_self_charpoly f
  have hdeg : f.charpoly.natDegree = d := LinearMap.charpoly_natDegree f
  have hmon := LinearMap.charpoly_monic f
  rw [Polynomial.aeval_eq_sum_range, hdeg, Finset.sum_range_succ] at hCH
  have hlead : f.charpoly.coeff d = 1 := by
    rw [← hdeg]; exact hmon.coeff_natDegree
  rw [hlead, one_smul] at hCH
  -- f^d = - Σ_{i<d} c_i f^i
  have hrec : ∀ m (x : V), (f ^ (m + d)) x =
      -∑ i ∈ Finset.range d, f.charpoly.coeff i • (f ^ (m + i)) x := by
    intro m x
    have h1 := congrArg (fun g : V →ₗ[ℝ] V => (f ^ m) (g x)) hCH
    simp only [LinearMap.add_apply, LinearMap.coe_sum, Finset.sum_apply, LinearMap.smul_apply,
      map_add, map_sum, map_smul, LinearMap.zero_apply, map_zero] at h1
    rw [eq_neg_iff_add_eq_zero, add_comm]
    convert h1 using 2
    · apply Finset.sum_congr rfl; intro i _; rw [pow_add, Module.End.mul_apply]
    · rw [pow_add, Module.End.mul_apply]
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    by_cases hk : k < d
    · exact h k hk
    · obtain ⟨m, rfl⟩ : ∃ m, k = m + d := ⟨k - d, by omega⟩
      rw [happ, hrec, map_neg, map_sum, neg_eq_zero]
      apply Finset.sum_eq_zero
      intro i hi
      rw [map_smul, ← happ, ih (m + i) (by simp at hi; omega), smul_zero]

/-- If all moments vanish, the whole exponential orbit is annihilated. -/
theorem exp_orbit_zero_of_moments (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V)
    (h : ∀ k, φ ((T ^ k) x₀) = 0) (t : ℝ) : φ (exp (t • T) x₀) = 0 := by
  haveI : CompleteSpace V := FiniteDimensional.complete ℝ V
  let L : (V →L[ℝ] V) →L[ℝ] F := φ.comp (ContinuousLinearMap.apply ℝ V x₀)
  have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (t • T)).mapL L
  have hz : (fun n => L (((n.factorial : ℝ)⁻¹) • (t • T) ^ n)) = fun _ => 0 := by
    funext n
    simp only [L, ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply, smul_pow,
      ContinuousLinearMap.smul_apply, map_smul, h n, smul_zero]
  rw [hz] at hs
  exact (hs.unique hasSum_zero)

theorem hasDerivAt_moment_orbit (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V) (k : ℕ) (t : ℝ) :
    HasDerivAt (fun u : ℝ => φ ((T ^ k) (exp (u • T) x₀)))
      (φ ((T ^ (k + 1)) (exp (t • T) x₀))) t := by
  haveI : CompleteSpace V := FiniteDimensional.complete ℝ V
  let L : (V →L[ℝ] V) →L[ℝ] F := (φ.comp (T ^ k)).comp (ContinuousLinearMap.apply ℝ V x₀)
  have h := L.hasFDerivAt.comp_hasDerivAt t (hasDerivAt_exp_smul_const' (𝕂 := ℝ) T t)
  convert h using 1

/-- Vanishing on an open set forces all moments at any of its points to vanish. -/
theorem moments_of_zero_on_open (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V) (U : Set ℝ)
    (hU : IsOpen U) (h : ∀ t ∈ U, φ (exp (t • T) x₀) = 0) :
    ∀ k, ∀ t ∈ U, φ ((T ^ k) (exp (t • T) x₀)) = 0 := by
  intro k
  induction k with
  | zero => intro t ht; simpa using h t ht
  | succ k ih =>
    intro t ht
    have hd := hasDerivAt_moment_orbit T φ x₀ k t
    have hev : (fun u : ℝ => φ ((T ^ k) (exp (u • T) x₀))) =ᶠ[𝓝 t] fun _ => 0 := by
      filter_upwards [hU.mem_nhds ht] with u hu
      exact ih u hu
    have h0 : HasDerivAt (fun u : ℝ => φ ((T ^ k) (exp (u • T) x₀))) 0 t :=
      (hasDerivAt_const t (0:F)).congr_of_eventuallyEq hev
    exact hd.unique h0

/-- Identity theorem for exponential orbits (no analyticity needed): vanishing on a nonempty open
set implies vanishing everywhere. -/
theorem exp_orbit_zero_of_zero_on_open (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V) (U : Set ℝ)
    (hU : IsOpen U) (hne : U.Nonempty) (h : ∀ t ∈ U, φ (exp (t • T) x₀) = 0) (t : ℝ) :
    φ (exp (t • T) x₀) = 0 := by
  obtain ⟨t₀, ht₀⟩ := hne
  have hm := fun k => moments_of_zero_on_open T φ x₀ U hU h k t₀ ht₀
  have h2 := exp_orbit_zero_of_moments T φ (exp (t₀ • T) x₀) hm (t - t₀)
  have hsplit : exp (t • T) = exp ((t - t₀) • T) * exp (t₀ • T) := by
    rw [← exp_add_of_commute' ((Commute.refl T).smul_left _ |>.smul_right _), ← add_smul,
      sub_add_cancel]
  rw [hsplit]
  exact h2

theorem moments_of_exp_orbit_zero (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V)
    (h : ∀ t : ℝ, φ (exp (t • T) x₀) = 0) (k : ℕ) : φ ((T ^ k) x₀) = 0 := by
  have := moments_of_zero_on_open T φ x₀ Set.univ isOpen_univ (fun t _ => h t) k 0 trivial
  simpa using this

/-- Krylov criterion: an exponential orbit vanishes identically iff its first `dim V` moments
vanish. -/
theorem exp_orbit_zero_iff (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V) :
    (∀ t : ℝ, φ (exp (t • T) x₀) = 0) ↔ ∀ k < Module.finrank ℝ V, φ ((T ^ k) x₀) = 0 :=
  ⟨fun h k _ => moments_of_exp_orbit_zero T φ x₀ h k,
   fun h => exp_orbit_zero_of_moments T φ x₀ (moments_vanish_of_first T φ x₀ h)⟩

/-- Exponential orbits are real-analytic. -/
theorem analyticOnNhd_exp_orbit (T : V →L[ℝ] V) (φ : V →L[ℝ] F) (x₀ : V) :
    AnalyticOnNhd ℝ (fun t : ℝ => φ (exp (t • T) x₀)) Set.univ := by
  haveI : CompleteSpace V := FiniteDimensional.complete ℝ V
  intro t _
  let L : (V →L[ℝ] V) →L[ℝ] F := φ.comp (ContinuousLinearMap.apply ℝ V x₀)
  have h1 : AnalyticAt ℝ (fun u : ℝ => u • T) t := analyticAt_id.smul analyticAt_const
  have h2 : AnalyticAt ℝ (exp : (V →L[ℝ] V) → (V →L[ℝ] V)) (t • T) :=
    NormedSpace.exp_analytic (𝕂 := ℝ) _
  exact (L.analyticAt _).comp_of_eq (h2.comp_of_eq h1 rfl) rfl

end Krylov

end Helios
