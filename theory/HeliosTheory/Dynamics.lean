/-
HeliosTheory/Dynamics.lean — derivatives of the quantum dynamics (block D of THEOREMS.md).

These connect the abstract metric/optimisation results to the actual propagator:
D1  Van Loan block-exponential identity (the cleanest route to Duhamel in Lean, no integrals needed
    for the *existence* of the derivative)
D2  Duhamel formula  ∂ᵢU(t) = −i ∫₀ᵗ U(t−τ) Gᵢ U(τ) dτ
D3  derivative of populations  ∂ᵢ p_a = 2 Re ⟨ψ, Π_a ∂ᵢψ⟩
D4  first-derivative bound    |∂ᵢ p_a(t)| ≤ 2 |t| ‖Gᵢ‖        ⇒ Fisher diagonal bound (D4')
D5  second-derivative bound   |∂ᵢ∂ⱼ p_a(t)| ≤ 4 t² ‖Gᵢ‖ ‖Gⱼ‖   ⇒ FRHM validity radius via B9
D6  real-analyticity in t and identity theorem: a Fisher-null direction on any open time window
    is null for ALL times
D7  FINITE ALGEBRAIC CRITERION for all-time null directions (Krylov / commutator conditions)

Norms: matrices carry NO default norm in Mathlib. This file opens the scoped L2 (spectral)
operator norm `Matrix.Norms.L2Operator`; the bounds D4/D5 are for that norm. If the scope name
differs in the pinned Mathlib, find the L2-operator-norm instances and open those instead — do not
switch to a different norm (the constants 2 and 4 are for the spectral norm with ‖ψ₀‖₂ = 1).
-/
import HeliosTheory.Quantum
import HeliosTheory.FisherInfo
import HeliosTheory.Heisenberg

open Matrix Complex Filter Topology
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace Helios

/-- D1. Van Loan (1978): exponential of a block upper-triangular matrix.
exp [[A, B], [0, A]] = [[exp A, F], [0, exp A]] where F = ∫₀¹ exp((1−s)A) B exp(sA) ds is the
Fréchet derivative of exp at A in direction B. In Lean, state it as: the (1,2) block of the
block exponential equals the derivative of `s ↦ exp(A + s•B)` at s = 0. -/
theorem vanLoan_block_exp {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℂ) :
    HasDerivAt (fun s : ℝ => NormedSpace.exp (A + (s : ℂ) • B))
      ((NormedSpace.exp (fromBlocks A B 0 A)).toBlocks₁₂) 0 := by
  sorry

namespace VibronicModel

variable {n P N T : ℕ} (M : VibronicModel n P N)

/-- D2. Duhamel formula for the parameter derivative of the propagator. -/
theorem hasDerivAt_prop (θ : Fin P → ℝ) (i : Fin P) (t : ℝ) :
    HasDerivAt (fun s : ℝ => M.prop (θ + s • Pi.single i 1) t)
      ((-Complex.I) • ∫ τ in (0 : ℝ)..t,
          M.prop θ (t - τ) * M.G i * M.prop θ τ) 0 := by
  sorry

/-- D3. Parameter derivative of a population. -/
theorem hasDerivAt_pop (θ : Fin P → ℝ) (i : Fin P) (a : Fin N) (t : ℝ) :
    HasDerivAt (fun s : ℝ => M.pop a t (θ + s • Pi.single i 1))
      (2 * (star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ
          (((-Complex.I) • ∫ τ in (0 : ℝ)..t, M.prop θ (t - τ) * M.G i * M.prop θ τ)
            *ᵥ M.ψ0))).re) 0 := by
  sorry

/-- The partial derivative of a population as a plain function (for stating bounds). -/
def dpop (a : Fin N) (t : ℝ) (θ : Fin P → ℝ) (i : Fin P) : ℝ :=
  deriv (fun s : ℝ => M.pop a t (θ + s • Pi.single i 1)) 0

/-- D4. Quantum-speed-limit-type bound on population sensitivity (operator norm ‖·‖):
|∂ᵢ p_a(t)| ≤ 2 |t| ‖Gᵢ‖. Uses ‖ψ₀‖ = 1, ‖Π_a‖ ≤ 1, ‖U‖ = 1. -/
theorem abs_dpop_le
    (a : Fin N) (t : ℝ) (θ : Fin P → ℝ) (i : Fin P) :
    |M.dpop a t θ i| ≤ 2 * |t| * ‖M.G i‖ := by
  sorry

/-- D4'. Hence a universal upper bound on the Fisher diagonal for white noise of s.d. σ:
I_ii ≤ (4 / σ²) · N · Σ_k t_k² · ‖Gᵢ‖². The information about a parameter is limited by the
time window and the size of its generator, whatever the molecule. -/
theorem fim_diag_le
    (ts : Fin T → ℝ) (σ : ℝ) (hσ : 0 < σ) (θ : Fin P → ℝ) (i : Fin P)
    (hdiff : DifferentiableAt ℝ (M.obs ts) θ) :
    fimAt ((σ ^ 2)⁻¹ • (1 : Matrix (Fin (N * T)) (Fin (N * T)) ℝ)) (M.obs ts) θ i i
      ≤ 4 / σ ^ 2 * N * (∑ k, ts k ^ 2) * ‖M.G i‖ ^ 2 := by
  sorry

/-- D5. Second-derivative bound: |∂ᵢ∂ⱼ p_a(t)| ≤ 4 t² ‖Gᵢ‖ ‖Gⱼ‖. Feeds Metric.B9 with an explicit
Lipschitz constant, giving the radius within which FRHM rankings are certified. -/
theorem abs_d2pop_le
    (a : Fin N) (t : ℝ) (θ : Fin P → ℝ) (i j : Fin P) :
    |deriv (fun s : ℝ => M.dpop a t (θ + s • Pi.single j 1) i) 0|
      ≤ 4 * t ^ 2 * ‖M.G i‖ * ‖M.G j‖ := by
  sorry

/-- D6. Real-analyticity in time: t ↦ ∂ᵢ p_a(t, θ) is analytic on ℝ. -/
theorem analytic_dpop (a : Fin N) (θ : Fin P → ℝ) (i : Fin P) :
    AnalyticOnNhd ℝ (fun t => M.dpop a t θ i) Set.univ :=
  M.analytic_dpopDir a θ (Pi.single i 1)

/-- D6'. Identity theorem: if a direction is null (∂ᵥ p_a = 0) on a nonempty open time window,
it is null at every time. So "unidentifiable from a short window" ⇒ "unidentifiable, period",
and lengthening the window can never create information about a direction that is exactly null
on a shorter window. -/
theorem null_on_window_imp_null_everywhere (a : Fin N) (θ : Fin P → ℝ) (i : Fin P)
    (U : Set ℝ) (hU : IsOpen U) (hne : U.Nonempty)
    (h0 : ∀ t ∈ U, M.dpop a t θ i = 0) : ∀ t, M.dpop a t θ i = 0 :=
  M.dpopDir_zero_of_zero_on_open a θ (Pi.single i 1) U hU hne h0

/-- Taylor (moment) coefficients of a population:  p_a(t) = Σ_k (t^k / k!) c_k,
c_k(θ) = Re ⟨ψ₀, (i·ad_H)^k (Π_a) ψ₀⟩, with ad_H X = H X − X H. -/
def popMoment (a : Fin N) (θ : Fin P → ℝ) (k : ℕ) : ℝ :=
  (star M.ψ0 ⬝ᵥ ((((Complex.I) • (fun X => M.ham θ * X - X * M.ham θ))^[k] (M.proj a)) *ᵥ M.ψ0)).re

theorem popMoment_eq (a : Fin N) (φ : Fin P → ℝ) (k : ℕ) :
    M.popMoment a φ k = M.expect ((M.heisGen φ ^ k) (vecM (M.proj a))) := by
  rw [popMoment, heisGen, ← vecM_iterate_comm, expect_apply, matV_vecM]

/-- The moment derivative along a direction `v` is the Krylov moment `Λ(D_k Π)`. -/
theorem hasDerivAt_popMoment (a : Fin N) (θ v : Fin P → ℝ) (k : ℕ) :
    HasDerivAt (fun s : ℝ => M.popMoment a (θ + s • v) k)
      (M.expect (derivPow (M.heisGen θ) (adV (Complex.I • M.gdir v)) k (vecM (M.proj a)))) 0 := by
  have hfun : (fun s : ℝ => M.popMoment a (θ + s • v) k) =
      (M.expect.comp (ContinuousLinearMap.apply ℝ (Vec2 n) (vecM (M.proj a)))) ∘
        (fun s : ℝ => (M.heisGen θ + s • adV (Complex.I • M.gdir v)) ^ k) := by
    funext s
    rw [Function.comp_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply,
      popMoment_eq, heisGen_line]
  rw [hfun]
  have h2 := (M.expect.comp (ContinuousLinearMap.apply ℝ (Vec2 n)
    (vecM (M.proj a)))).hasFDerivAt.comp_hasDerivAt (0:ℝ)
    (hasDerivAt_pow_param (M.heisGen θ) (adV (Complex.I • M.gdir v)) k)
  rw [ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply] at h2
  exact h2

/-- D7 in an arbitrary direction `v`. -/
theorem allTime_null_iff_moments_dir (a : Fin N) (θ v : Fin P → ℝ) :
    (∀ t, M.dpopDir a t θ v = 0) ↔
      ∀ k < 4 * n ^ 2, deriv (fun s : ℝ => M.popMoment a (θ + s • v) k) 0 = 0 := by
  rw [M.allTime_dpopDir_iff]
  apply forall₂_congr
  intro k _
  rw [(M.hasDerivAt_popMoment a θ v k).deriv]

/-- D7. FINITE ALGEBRAIC CRITERION (headline theory target). The direction eᵢ is Fisher-null for
population `a` at ALL times iff the parameter derivatives of the first K = 4n² moments vanish.
Proof sketch (THEOREMS.md D7): with Ĥ = [[H, Gᵢ],[0, H]] (2n×2n), the derivative ∂ᵢ c_k equals a
fixed linear functional of ad_Ĥ^k(diag(Π,Π)) (block-triangular functional calculus, cf. D1), so
the sequence (∂ᵢ c_k)_k satisfies a linear recurrence of order ≤ dim = (2n)² (Cayley–Hamilton for
ad_Ĥ). If the prover finds the constant must change, record it in THEOREMS.md; any explicit
finite K is the real result.
This turns "is parameter i identifiable from this experiment over an infinite window?" into a
finite, exactly checkable algebraic computation — the identifiability atlas can then be certified
symbolically, not just numerically. -/
theorem allTime_null_iff_moments (a : Fin N) (θ : Fin P → ℝ) (i : Fin P) :
    (∀ t, M.dpop a t θ i = 0) ↔
      ∀ k < 4 * n ^ 2, deriv (fun s : ℝ => M.popMoment a (θ + s • Pi.single i 1) k) 0 = 0 :=
  M.allTime_null_iff_moments_dir a θ (Pi.single i 1)

end VibronicModel

end Helios
