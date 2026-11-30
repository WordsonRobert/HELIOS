/-
HeliosTheory/Heisenberg.lean — the Heisenberg-picture (superoperator) representation of the
population dynamics, used for the exact all-time identifiability results (D6, D6', D7).

Matrices carry no global norm in Mathlib, and continuous linear maps *between matrix types* get
no normed structure.  We therefore vectorise: `Vec2 n = Fin n → Fin n → ℂ` (sup norm), which is
definitionally the same data as a matrix.  Superoperators are elements of the Banach algebra
`Vec2 n →L[ℝ] Vec2 n`.

Main results
  * `heisenberg`         U(t)† Z U(t) = exp(t · i·ad_H) Z           (Hadamard lemma, exact)
  * `pop_eq_heis`        p_a(t, θ) = Λ(exp(t 𝒜(θ)) Π_a)
  * `hasDerivAt_pop_dir` directional parameter derivative of a population (Duhamel, Heisenberg)
  * `dpopDir_eq_orbit`   the parameter derivative is an exponential orbit in a 4n²-dim space
  * `differentiable_pop` populations are Fréchet-differentiable in θ (everywhere)
-/
import HeliosTheory.Duhamel
import HeliosTheory.Quantum

open Matrix Complex NormedSpace Filter Topology
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace Helios

/-- Vectorised `n × n` complex matrices (plain functions, sup norm). -/
abbrev Vec2 (n : ℕ) := Fin n → Fin n → ℂ

variable {n : ℕ}

/-- matrix ↦ vector (identity on data). -/
def vecM (A : Matrix (Fin n) (Fin n) ℂ) : Vec2 n := fun i j => A i j

/-- vector ↦ matrix (identity on data). -/
def matV (Z : Vec2 n) : Matrix (Fin n) (Fin n) ℂ := Matrix.of Z

@[simp] theorem matV_vecM (A : Matrix (Fin n) (Fin n) ℂ) : matV (vecM A) = A := rfl
@[simp] theorem vecM_matV (Z : Vec2 n) : vecM (matV Z) = Z := rfl
@[simp] theorem vecM_add (A B : Matrix (Fin n) (Fin n) ℂ) : vecM (A + B) = vecM A + vecM B := rfl
@[simp] theorem vecM_sub (A B : Matrix (Fin n) (Fin n) ℂ) : vecM (A - B) = vecM A - vecM B := rfl
@[simp] theorem vecM_zero : vecM (0 : Matrix (Fin n) (Fin n) ℂ) = 0 := rfl
@[simp] theorem vecM_smul (r : ℝ) (A : Matrix (Fin n) (Fin n) ℂ) : vecM (r • A) = r • vecM A := rfl
@[simp] theorem matV_add (Z W : Vec2 n) : matV (Z + W) = matV Z + matV W := rfl
@[simp] theorem matV_smul (r : ℝ) (Z : Vec2 n) : matV (r • Z) = r • matV Z := rfl

/-- matrix entry as a real-linear functional. -/
def entryL (i j : Fin n) : Matrix (Fin n) (Fin n) ℂ →ₗ[ℝ] ℂ where
  toFun A := A i j
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Transfer a derivative of a matrix-valued function (L2 operator norm) to its vectorisation. -/
theorem hasDerivAt_vecM {f : ℝ → Matrix (Fin n) (Fin n) ℂ} {f' : Matrix (Fin n) (Fin n) ℂ}
    {t : ℝ} (h : HasDerivAt f f' t) : HasDerivAt (fun u => vecM (f u)) (vecM f') t := by
  rw [hasDerivAt_pi]; intro i; rw [hasDerivAt_pi]; intro j
  exact (LinearMap.toContinuousLinearMap (entryL (n := n) i j)).hasFDerivAt.comp_hasDerivAt t h

/-- The commutator superoperator `Z ↦ A Z − Z A` on vectorised matrices. -/
def adV (A : Matrix (Fin n) (Fin n) ℂ) : Vec2 n →L[ℝ] Vec2 n :=
  LinearMap.toContinuousLinearMap
    { toFun := fun Z => vecM (A * matV Z - matV Z * A)
      map_add' := fun Z W => by
        simp only [matV_add, Matrix.mul_add, Matrix.add_mul, vecM_sub, vecM_add]; abel
      map_smul' := fun r Z => by
        simp only [matV_smul, Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply]
        rw [← smul_sub]; rfl }

theorem adV_apply (A : Matrix (Fin n) (Fin n) ℂ) (Z : Vec2 n) :
    adV A Z = vecM (A * matV Z - matV Z * A) := rfl

theorem adV_add (A B : Matrix (Fin n) (Fin n) ℂ) : adV (A + B) = adV A + adV B := by
  ext Z i j
  simp only [adV_apply, ContinuousLinearMap.add_apply, Matrix.add_mul, Matrix.mul_add, vecM,
    Pi.add_apply, Matrix.add_apply, Matrix.sub_apply]
  ring

theorem adV_real_smul (r : ℝ) (A : Matrix (Fin n) (Fin n) ℂ) :
    adV ((r : ℂ) • A) = r • adV A := by
  ext Z i j
  simp only [adV_apply, ContinuousLinearMap.smul_apply, Matrix.smul_mul, Matrix.mul_smul, vecM,
    Pi.smul_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Complex.real_smul]
  ring

theorem adV_one : adV (1 : Matrix (Fin n) (Fin n) ℂ) = 0 := by
  ext Z i j; simp [adV_apply, vecM]

/-- The Hadamard lemma / Heisenberg picture, exact form:
`exp(t Y) Z exp(−t Y) = exp(t · ad_Y) Z` (vectorised), for any matrix `Y`. -/
theorem exp_conj_eq_exp_ad (Y Z : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    vecM (exp (t • Y) * Z * exp (t • (-Y))) = exp (t • adV Y) (vecM Z) := by
  let W : ℝ → Vec2 n := fun u => vecM (exp (u • Y) * Z * exp (u • (-Y)))
  have hW : ∀ u, HasDerivAt W (adV Y (W u)) u := by
    intro u
    have h1 := ((hasDerivAt_exp_smul_const' (𝕂 := ℝ) Y u).mul_const Z).mul
      (hasDerivAt_exp_smul_const (𝕂 := ℝ) (-Y) u)
    have h2 := hasDerivAt_vecM h1
    convert h2 using 1
    simp only [W, adV_apply, matV_vecM]
    congr 1
    noncomm_ring
  have := eq_exp_of_hasDerivAt (adV Y) W hW t
  simpa [W] using this

/-! ### The Krylov operator of a parameter derivative -/

section KrylovOp

variable (X B : Vec2 n →L[ℝ] Vec2 n)

/-- The block-triangular generator `(Y, Z) ↦ (X Y + B Z, X Z)` on pairs. Its exponential carries
the Duhamel kernel in its off-diagonal block (Van Loan). -/
def krylovOp : (Vec2 n × Vec2 n) →L[ℝ] (Vec2 n × Vec2 n) :=
  (X.comp (ContinuousLinearMap.fst ℝ _ _) + B.comp (ContinuousLinearMap.snd ℝ _ _)).prod
    (X.comp (ContinuousLinearMap.snd ℝ _ _))

theorem krylovOp_apply (p : Vec2 n × Vec2 n) : krylovOp X B p = (X p.1 + B p.2, X p.2) := rfl

/-- Van Loan / block-exponential identity (exact): the exponential of the block generator applied
to `(0, Z)` is `(Duhamel kernel · Z, exp(tX) Z)`. -/
theorem exp_krylovOp_apply (Z : Vec2 n) (t : ℝ) :
    exp (t • krylovOp X B) (0, Z) = (duhamel X B t Z, exp (t • X) Z) := by
  let W : ℝ → Vec2 n × Vec2 n := fun u => (duhamel X B u Z, exp (u • X) Z)
  have hW : ∀ u, HasDerivAt W (krylovOp X B (W u)) u := by
    intro u
    have h1 := (ContinuousLinearMap.apply ℝ (Vec2 n) Z).hasFDerivAt.comp_hasDerivAt u
      (hasDerivAt_duhamel X B u)
    have h2 := (ContinuousLinearMap.apply ℝ (Vec2 n) Z).hasFDerivAt.comp_hasDerivAt u
      (hasDerivAt_exp_smul_const' (𝕂 := ℝ) X u)
    have := h1.prodMk h2
    convert this using 1
  have h := eq_exp_of_hasDerivAt (krylovOp X B) W hW t
  have hW0 : W 0 = (0, Z) := by
    simp only [W, duhamel_zero]
    rw [show (0:ℝ) • X = 0 from zero_smul ℝ X, NormedSpace.exp_zero]
    rfl
  rw [hW0] at h
  exact h.symm

/-- Off-diagonal blocks of powers: `D₀ = 0`, `D_{k+1} = B Xᵏ + X D_k` (the derivative of
`(X + sB)ᵏ` at `s = 0`). -/
def derivPow : ℕ → (Vec2 n →L[ℝ] Vec2 n)
  | 0 => 0
  | k + 1 => B * X ^ k + X * derivPow k

theorem krylovOp_pow_apply (Z : Vec2 n) (k : ℕ) :
    (krylovOp X B ^ k) (0, Z) = (derivPow X B k Z, (X ^ k) Z) := by
  induction k with
  | zero => simp [derivPow]
  | succ k ih =>
    rw [pow_succ', ContinuousLinearMap.mul_apply, ih, krylovOp_apply]
    simp only [derivPow, pow_succ', ContinuousLinearMap.add_apply, ContinuousLinearMap.mul_apply]
    ext <;> simp [add_comm]

theorem hasDerivAt_pow_param (k : ℕ) :
    HasDerivAt (fun s : ℝ => (X + s • B) ^ k) (derivPow X B k) 0 := by
  induction k with
  | zero =>
    simp only [pow_zero, derivPow]
    exact hasDerivAt_const _ _
  | succ k ih =>
    have hl : HasDerivAt (fun s : ℝ => X + s • B) B 0 := by
      have := ((hasDerivAt_id (0:ℝ)).smul_const B).const_add X
      simpa using this
    have h := hl.mul ih
    have hfun : (fun s : ℝ => (X + s • B) ^ (k + 1)) =
        (fun s : ℝ => X + s • B) * fun s : ℝ => (X + s • B) ^ k := by
      funext s; simp [pow_succ']
    rw [hfun]
    convert h using 1
    rw [show (0:ℝ) • B = 0 from zero_smul ℝ B, add_zero]
    rfl

end KrylovOp

theorem finrank_vec2_prod : Module.finrank ℝ (Vec2 n × Vec2 n) = 4 * n ^ 2 := by
  rw [Module.finrank_prod]
  simp [Module.finrank_pi_fintype, Complex.finrank_real_complex]
  ring

/-! ### The vibronic model in the Heisenberg picture -/

namespace VibronicModel

variable {P N : ℕ} (M : VibronicModel n P N)

theorem ham_herm (θ : Fin P → ℝ) : (M.ham θ).IsHermitian := by
  unfold ham Matrix.IsHermitian
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_sum, M.H0_herm.eq]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [Matrix.conjTranspose_smul, (M.G_herm i).eq, Complex.star_def, Complex.conj_ofReal]

/-- Heisenberg generator `𝒜(θ) = ad_{iH(θ)}`. -/
def heisGen (θ : Fin P → ℝ) : Vec2 n →L[ℝ] Vec2 n := adV (Complex.I • M.ham θ)

/-- Generator direction `G_v = Σ vᵢ Gᵢ`. -/
def gdir (v : Fin P → ℝ) : Matrix (Fin n) (Fin n) ℂ := ∑ i, ((v i : ℂ)) • M.G i

/-- Expectation functional `Z ↦ Re ⟨ψ₀, Z ψ₀⟩`. -/
def expect : Vec2 n →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun Z => (star M.ψ0 ⬝ᵥ (matV Z *ᵥ M.ψ0)).re
      map_add' := fun Z W => by simp [Matrix.add_mulVec, dotProduct_add]
      map_smul' := fun r Z => by
        simp only [matV_smul, RingHom.id_apply, smul_eq_mul]
        rw [Matrix.smul_mulVec, dotProduct_smul, Complex.real_smul, Complex.re_ofReal_mul] }

theorem expect_apply (Z : Vec2 n) : M.expect Z = (star M.ψ0 ⬝ᵥ (matV Z *ᵥ M.ψ0)).re := rfl

theorem ham_line (θ v : Fin P → ℝ) (s : ℝ) :
    M.ham (θ + s • v) = M.ham θ + (s : ℂ) • M.gdir v := by
  simp only [ham, gdir, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Complex.ofReal_add,
    Complex.ofReal_mul, add_smul, Finset.sum_add_distrib, Finset.smul_sum, smul_smul]
  abel

theorem heisGen_line (θ v : Fin P → ℝ) (s : ℝ) :
    M.heisGen (θ + s • v) = M.heisGen θ + s • adV (Complex.I • M.gdir v) := by
  rw [heisGen, heisGen, ham_line, smul_add, adV_add, smul_comm, adV_real_smul]

theorem prop_eq_exp (θ : Fin P → ℝ) (t : ℝ) :
    M.prop θ t = exp (t • (-(Complex.I • M.ham θ))) := by
  unfold prop
  congr 1
  rw [← Complex.coe_smul, smul_neg, smul_smul, neg_smul, mul_comm]

theorem prop_conjTranspose (θ : Fin P → ℝ) (t : ℝ) :
    (M.prop θ t)ᴴ = exp (t • (Complex.I • M.ham θ)) := by
  rw [prop_eq_exp, ← Matrix.exp_conjTranspose]
  congr 1
  rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_neg, Matrix.conjTranspose_smul,
    (M.ham_herm θ).eq]
  simp

/-- Populations in the Heisenberg picture: `p_a(t, θ) = Re⟨ψ₀, exp(t𝒜(θ)) Π_a ψ₀⟩`. -/
theorem pop_eq_heis (a : Fin N) (t : ℝ) (θ : Fin P → ℝ) :
    M.pop a t θ = M.expect (exp (t • M.heisGen θ) (vecM (M.proj a))) := by
  rw [heisGen, ← exp_conj_eq_exp_ad, expect_apply, matV_vecM]
  unfold pop state
  rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec,
    Matrix.mulVec_mulVec, prop_conjTranspose, prop_eq_exp]

end VibronicModel

theorem adV_sum {ι : Type*} (S : Finset ι) (f : ι → Matrix (Fin n) (Fin n) ℂ) :
    adV (∑ i ∈ S, f i) = ∑ i ∈ S, adV (f i) := by
  classical
  induction S using Finset.induction_on with
  | empty => ext Z i j; simp [adV_apply, vecM]
  | insert a S ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, adV_add, ih]

/-- The commutator iteration used in the moment definition is the power of `ad`. -/
theorem vecM_iterate_comm (H A : Matrix (Fin n) (Fin n) ℂ) (k : ℕ) :
    vecM (((Complex.I) • (fun X => H * X - X * H))^[k] A) = (adV (Complex.I • H) ^ k) (vecM A) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', pow_succ', ContinuousLinearMap.mul_apply, ← ih, adV_apply,
      matV_vecM]
    congr 1
    simp only [Pi.smul_apply, smul_sub, Matrix.smul_mul, Matrix.mul_smul]

namespace VibronicModel

variable {P N : ℕ} (M : VibronicModel n P N)

theorem heisGen_eq (θ : Fin P → ℝ) :
    M.heisGen θ = adV (Complex.I • M.H0) + ∑ i, θ i • adV (Complex.I • M.G i) := by
  rw [heisGen, ham, smul_add, adV_add, Finset.smul_sum, adV_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [smul_comm, adV_real_smul]

/-- Populations are Fréchet-differentiable in the parameters, everywhere. -/
theorem differentiable_pop (a : Fin N) (t : ℝ) : Differentiable ℝ (M.pop a t) := by
  have hfun : M.pop a t = fun θ => M.expect (exp (t • M.heisGen θ) (vecM (M.proj a))) := by
    funext θ; exact M.pop_eq_heis a t θ
  rw [hfun]
  let L : (Vec2 n →L[ℝ] Vec2 n) →L[ℝ] ℝ :=
    M.expect.comp (ContinuousLinearMap.apply ℝ (Vec2 n) (vecM (M.proj a)))
  have hgen : Differentiable ℝ fun θ : Fin P → ℝ => t • M.heisGen θ := by
    have : (fun θ : Fin P → ℝ => t • M.heisGen θ) =
        fun θ => t • adV (Complex.I • M.H0) + ∑ i, (t * θ i) • adV (Complex.I • M.G i) := by
      funext θ; rw [heisGen_eq, smul_add, Finset.smul_sum]; simp [smul_smul]
    rw [this]
    refine (differentiable_const _).add ?_
    exact Differentiable.fun_sum fun i _ =>
      ((differentiable_const t).mul (differentiable_apply i)).smul_const _
  intro θ
  have hexp : DifferentiableAt ℝ (exp : (Vec2 n →L[ℝ] Vec2 n) → _) (t • M.heisGen θ) :=
    (NormedSpace.exp_analytic (𝕂 := ℝ) _).differentiableAt
  exact L.differentiableAt.comp θ (hexp.comp θ (hgen θ))

/-- The observation map is Fréchet-differentiable everywhere. -/
theorem differentiable_obs {T : ℕ} (ts : Fin T → ℝ) : Differentiable ℝ (M.obs ts) := by
  intro θ
  rw [differentiableAt_pi]
  intro k
  exact M.differentiable_pop _ _ θ

/-- Directional parameter derivative of a population. -/
def dpopDir (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) : ℝ :=
  deriv (fun s : ℝ => M.pop a t (θ + s • v)) 0

theorem pop_line (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) (s : ℝ) :
    M.pop a t (θ + s • v) =
      M.expect (exp (t • (M.heisGen θ + s • adV (Complex.I • M.gdir v))) (vecM (M.proj a))) := by
  rw [M.pop_eq_heis, heisGen_line]

/-- Duhamel formula for the directional derivative (Heisenberg picture). -/
theorem hasDerivAt_pop_dir (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) :
    HasDerivAt (fun s : ℝ => M.pop a t (θ + s • v))
      (M.expect (duhamel (M.heisGen θ) (adV (Complex.I • M.gdir v)) t (vecM (M.proj a)))) 0 := by
  have hfun : (fun s : ℝ => M.pop a t (θ + s • v)) =
      (M.expect.comp (ContinuousLinearMap.apply ℝ (Vec2 n) (vecM (M.proj a)))) ∘
        (fun s : ℝ => exp (t • (M.heisGen θ + s • adV (Complex.I • M.gdir v)))) := by
    funext s
    exact M.pop_line a t θ v s
  rw [hfun]
  have h1 := hasDerivAt_exp_param (M.heisGen θ) (adV (Complex.I • M.gdir v)) t
  have h2 := (M.expect.comp (ContinuousLinearMap.apply ℝ (Vec2 n) (vecM (M.proj a)))).hasFDerivAt.comp_hasDerivAt
    (0:ℝ) h1
  rw [ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply] at h2
  exact h2

/-- The Krylov data of the triple (state `a`, point `θ`, direction `v`). -/
def kOp (θ v : Fin P → ℝ) : (Vec2 n × Vec2 n) →L[ℝ] (Vec2 n × Vec2 n) :=
  krylovOp (M.heisGen θ) (adV (Complex.I • M.gdir v))

def kFun : (Vec2 n × Vec2 n) →L[ℝ] ℝ := M.expect.comp (ContinuousLinearMap.fst ℝ _ _)

/-- The directional derivative of a population is an exponential orbit in a real vector space of
dimension 4n². -/
theorem dpopDir_eq_orbit (a : Fin N) (t : ℝ) (θ v : Fin P → ℝ) :
    M.dpopDir a t θ v = M.kFun (exp (t • M.kOp θ v) (0, vecM (M.proj a))) := by
  rw [dpopDir, (M.hasDerivAt_pop_dir a t θ v).deriv, kOp, exp_krylovOp_apply]
  rfl

/-- D6 (directional form). The parameter derivative is real-analytic in time. -/
theorem analytic_dpopDir (a : Fin N) (θ v : Fin P → ℝ) :
    AnalyticOnNhd ℝ (fun t => M.dpopDir a t θ v) Set.univ := by
  have : (fun t => M.dpopDir a t θ v) =
      fun t => M.kFun (exp (t • M.kOp θ v) (0, vecM (M.proj a))) := by
    funext t; exact M.dpopDir_eq_orbit a t θ v
  rw [this]
  exact analyticOnNhd_exp_orbit _ _ _

/-- D6' (directional form). Vanishing on a nonempty open time window ⇒ vanishing for all times. -/
theorem dpopDir_zero_of_zero_on_open (a : Fin N) (θ v : Fin P → ℝ) (U : Set ℝ) (hU : IsOpen U)
    (hne : U.Nonempty) (h0 : ∀ t ∈ U, M.dpopDir a t θ v = 0) (t : ℝ) : M.dpopDir a t θ v = 0 := by
  rw [M.dpopDir_eq_orbit]
  refine exp_orbit_zero_of_zero_on_open _ _ _ U hU hne (fun u hu => ?_) t
  rw [← M.dpopDir_eq_orbit]; exact h0 u hu

/-- Krylov form of all-time nullity: the first 4n² moments of the Krylov orbit decide it. -/
theorem allTime_dpopDir_iff (a : Fin N) (θ v : Fin P → ℝ) :
    (∀ t, M.dpopDir a t θ v = 0) ↔
      ∀ k < 4 * n ^ 2, M.expect (derivPow (M.heisGen θ) (adV (Complex.I • M.gdir v)) k
        (vecM (M.proj a))) = 0 := by
  have h := exp_orbit_zero_iff (M.kOp θ v) M.kFun (0, vecM (M.proj a))
  rw [finrank_vec2_prod] at h
  simp only [← M.dpopDir_eq_orbit] at h
  rw [h]
  apply forall₂_congr
  intro k _
  rw [kOp, krylovOp_pow_apply]
  rfl

end VibronicModel

end Helios
