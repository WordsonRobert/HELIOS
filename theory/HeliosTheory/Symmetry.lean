/-
HeliosTheory/Symmetry.lean — exact (structural) Fisher null directions (block C of THEOREMS.md).

These are the *positive* identifiability results of the paper: they say, before any fitting,
which parameter combinations no population experiment of a given kind can ever recover, and why.

C1  energy-shift invariance (what the existing frhm_LEAN theorems are really about)
C2  unitary-symmetry invariance (general gauge theorem)
C3  diabatic sign gauge: λ ↦ −λ is invisible to diabatic populations
C4  PARITY SELECTION RULE: a parameter whose generator is odd under a symmetry of everything else
    has zero Fisher information (and zero cross-information) at θᵢ* = 0
C5  instance of C4 for an LVC/QVC model: off-diagonal terms even in the coupling coordinate
    (e.g. γ Q_c² σx) are Fisher-null at γ* = 0 for populations from a diabatic state ⊗ even
    vibrational state. THIS is the honest replacement for the old "Lean-verified I_γγ = 0" claim.
C6  decoupled-block theorem: parameters acting only on a block the dynamics never reaches are
    exactly unidentifiable (the SO2 "S3 block" claim, once re-validated numerically).
-/
import HeliosTheory.Quantum
import HeliosTheory.FisherInfo

open Matrix Complex
open scoped Kronecker

noncomputable section

namespace Helios

theorem dotProduct_unitary {n : ℕ} (S : Matrix (Fin n) (Fin n) ℂ)
    (hS : Sᴴ * S = 1) (x y : Fin n → ℂ) :
    star (S *ᵥ x) ⬝ᵥ (S *ᵥ y) = star x ⬝ᵥ y := by
  rw [Matrix.star_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul, hS,
    Matrix.vecMul_one]

theorem exp_smul_one {n : ℕ} (c : ℂ) :
    NormedSpace.exp (c • (1 : Matrix (Fin n) (Fin n) ℂ)) = Complex.exp c • 1 := by
  have : c • (1 : Matrix (Fin n) (Fin n) ℂ) = Matrix.diagonal (fun _ => c) := by
    ext i j; simp [Matrix.diagonal, Matrix.one_apply]
  rw [this, Matrix.exp_diagonal]
  ext i j
  simp [Matrix.diagonal, Matrix.one_apply, Complex.exp_eq_exp_ℂ]

/-- If `A` and `A'` agree on the range of `Q` (`A Q = A' Q`) and `A'` commutes with `Q`, then
`exp A` and `exp A'` agree on the range of `Q`. -/
theorem exp_mul_proj_eq {n : ℕ} (A A' Q : Matrix (Fin n) (Fin n) ℂ)
    (hAQ : A * Q = A' * Q) (hA'Q : A' * Q = Q * A') :
    NormedSpace.exp A * Q = NormedSpace.exp A' * Q := by
  have hpow : ∀ k : ℕ, A ^ k * Q = A' ^ k * Q := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      calc A ^ (k+1) * Q = A ^ k * (A * Q) := by rw [pow_succ, mul_assoc]
        _ = A ^ k * (Q * A') := by rw [hAQ, hA'Q]
        _ = (A ^ k * Q) * A' := by rw [mul_assoc]
        _ = A' ^ k * (Q * A') := by rw [ih, mul_assoc]
        _ = A' ^ (k+1) * Q := by rw [← hA'Q, ← mul_assoc, ← pow_succ]
  open scoped Matrix.Norms.Operator in
  rw [NormedSpace.exp_eq_tsum ℂ]
  open scoped Matrix.Norms.Operator in
  have h1 := (NormedSpace.expSeries_summable' (𝕂 := ℂ) A).tsum_mul_right Q
  open scoped Matrix.Norms.Operator in
  have h2 := (NormedSpace.expSeries_summable' (𝕂 := ℂ) A').tsum_mul_right Q
  simp only
  refine h1.symm.trans (Eq.trans ?_ h2)
  congr 1
  funext k
  rw [Matrix.smul_mul, Matrix.smul_mul, hpow]

/-- If a differentiable map is constant along the line `s ↦ θ + s • v`, then `v` is a null
direction at `θ`. -/
theorem isNullDir_of_const_line {m P : ℕ} (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ v : Fin P → ℝ)
    (hd : DifferentiableAt ℝ y θ) (hc : ∀ s : ℝ, y (θ + s • v) = y θ) : IsNullDir y θ v := by
  have hparam : HasDerivAt (fun u : ℝ => θ + u • v) v 0 := by
    convert (hasDerivAt_const (0:ℝ) θ).add ((hasDerivAt_id (0:ℝ)).smul_const v) using 1
    simp
  have h1 : HasDerivAt (fun u : ℝ => y (θ + u • v)) (fderiv ℝ y θ v) 0 := by
    have := hd.hasFDerivAt
    rw [show θ = θ + (0:ℝ) • v by simp] at this
    simpa [Function.comp_def] using this.comp_hasDerivAt (0:ℝ) hparam
  have h2 : HasDerivAt (fun u : ℝ => y (θ + u • v)) 0 0 := by
    simp only [hc]; exact hasDerivAt_const _ _
  have := h1.unique h2
  unfold IsNullDir jac
  rw [LinearMap.toMatrix'_mulVec]
  exact this

/-- If a differentiable map is even along the line through `θ` in direction `v`
(`y (θ + s v) = y (θ - s v)`), then `v` is a null direction at `θ`. -/
theorem isNullDir_of_even_line {m P : ℕ} (y : (Fin P → ℝ) → (Fin m → ℝ)) (θ v : Fin P → ℝ)
    (hd : DifferentiableAt ℝ y θ) (he : ∀ s : ℝ, y (θ + s • v) = y (θ - s • v)) :
    IsNullDir y θ v := by
  have hparam : HasDerivAt (fun u : ℝ => θ + u • v) v 0 := by
    convert (hasDerivAt_const (0:ℝ) θ).add ((hasDerivAt_id (0:ℝ)).smul_const v) using 1
    simp
  have h1 : HasDerivAt (fun u : ℝ => y (θ + u • v)) (fderiv ℝ y θ v) 0 := by
    have := hd.hasFDerivAt
    rw [show θ = θ + (0:ℝ) • v by simp] at this
    simpa [Function.comp_def] using this.comp_hasDerivAt (0:ℝ) hparam
  have h2 : HasDerivAt (fun u : ℝ => y (θ + u • v)) (-(fderiv ℝ y θ v)) 0 := by
    have hneg : HasDerivAt (fun u : ℝ => -u) (-1 : ℝ) 0 := hasDerivAt_neg' 0
    have h1' : HasDerivAt (fun u : ℝ => y (θ + u • v)) (fderiv ℝ y θ v) (-(0:ℝ)) := by
      simpa using h1
    have hc := h1'.scomp (0:ℝ) hneg
    have hfun : ((fun u : ℝ => y (θ + u • v)) ∘ fun u : ℝ => -u) =
        fun u : ℝ => y (θ + u • v) := by
      funext u
      simp only [Function.comp_apply, neg_smul, he u]
      rw [sub_eq_add_neg]
    rw [hfun] at hc
    simpa using hc
  have h3 := h1.unique h2
  have h4 : fderiv ℝ y θ v = 0 := by
    have : (2:ℝ) • fderiv ℝ y θ v = 0 := by
      rw [two_smul]; nth_rewrite 1 [h3]; simp
    exact (smul_eq_zero.mp this).resolve_left two_ne_zero
  unfold IsNullDir jac
  rw [LinearMap.toMatrix'_mulVec]
  exact h4

/-- A Jacobian with zero `i`-th column gives a Fisher matrix with zero `i`-th row and column
(for any weight matrix `W`, symmetric or not). -/
theorem fim_row_col_zero_of_col_zero {m P : ℕ} (W : Matrix (Fin m) (Fin m) ℝ)
    (J : Matrix (Fin m) (Fin P) ℝ) (i : Fin P) (hJ : J *ᵥ Pi.single i 1 = 0) :
    (∀ j, fim W J i j = 0) ∧ (∀ j, fim W J j i = 0) := by
  have hcol : ∀ k, J k i = 0 := by
    intro k
    have := congrFun hJ k
    simpa [Matrix.mulVec_single_one] using this
  refine ⟨fun j => ?_, fun j => ?_⟩
  · simp [fim, Matrix.mul_apply, Matrix.transpose_apply, hcol]
  · simp [fim, Matrix.mul_apply, hcol]

namespace VibronicModel

variable {n P N T : ℕ} (M : VibronicModel n P N)

theorem pop_eq_of_state_eq_smul (θ θ' : Fin P → ℝ) (t : ℝ) (z : ℂ) (hz : star z * z = 1)
    (h : M.state θ' t = z • M.state θ t) (a : Fin N) : M.pop a t θ' = M.pop a t θ := by
  unfold pop
  rw [h]
  congr 1
  simp only [star_smul, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
  rw [← mul_assoc, mul_comm z (star z), hz, one_mul]

theorem ham_add (θ w : Fin P → ℝ) :
    M.ham (θ + w) = M.ham θ + ∑ i, ((w i : ℂ)) • M.G i := by
  simp [ham, add_smul, Finset.sum_add_distrib, add_assoc]

/-- Conjugating `H(φ)` by a symmetry that is odd on `G i` and even on everything else reflects
the `i`-th parameter. -/
theorem ham_conj_reflect (i : Fin P) (S : Matrix (Fin n) (Fin n) ℂ)
    (hH0 : S * M.H0 * Sᴴ = M.H0)
    (hGodd : S * M.G i * Sᴴ = -M.G i)
    (hGeven : ∀ j, j ≠ i → S * M.G j * Sᴴ = M.G j) (φ : Fin P → ℝ) :
    S * M.ham φ * Sᴴ = M.ham (Function.update φ i (-φ i)) := by
  unfold ham
  rw [Matrix.mul_add, Matrix.add_mul, hH0, Finset.mul_sum, Finset.sum_mul]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [Matrix.mul_smul, Matrix.smul_mul]
  by_cases hj : j = i
  · subst hj; rw [hGodd]; simp
  · rw [hGeven j hj]; simp [Function.update_of_ne hj]

/-- C1. Adding a real multiple of the identity to the Hamiltonian multiplies the propagator by a
global phase and leaves every population unchanged. -/
theorem pop_energy_shift (θ θ' : Fin P → ℝ) (c : ℝ)
    (h : M.ham θ' = M.ham θ + (c : ℂ) • (1 : Matrix (Fin n) (Fin n) ℂ))
    (a : Fin N) (t : ℝ) : M.pop a t θ' = M.pop a t θ := by
  set z : ℂ := Complex.exp ((-(t * c) : ℝ) * Complex.I)
  have hprop : M.prop θ' t = z • M.prop θ t := by
    unfold prop
    rw [h, smul_add, smul_smul, Matrix.exp_add_of_commute, exp_smul_one]
    · rw [Matrix.mul_smul, Matrix.mul_one]
      congr 2
      push_cast; ring
    · exact (Commute.one_right _).smul_right _
  apply M.pop_eq_of_state_eq_smul θ θ' t z
  · dsimp [z]
    rw [← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq,
      Complex.norm_exp_ofReal_mul_I]; norm_num
  · unfold state; rw [hprop, Matrix.smul_mulVec]

/-- C1'. Consequently, if some parameter combination generates the identity
(`Σ vᵢ Gᵢ = 1`, e.g. v = e_{E1} + e_{E2} for the two diabatic energies), it is a *global* null
direction of every population observation map, on every time grid. -/
theorem energy_shift_globalNull (ts : Fin T → ℝ) (v : Fin P → ℝ)
    (hv : ∑ i, ((v i : ℂ)) • M.G i = 1)
    (hdiff : ∀ θ, DifferentiableAt ℝ (M.obs ts) θ) :
    IsGlobalNullDir (M.obs ts) v := by
  intro θ
  apply isNullDir_of_const_line _ θ v (hdiff θ)
  intro s
  funext k
  unfold obs
  apply M.pop_energy_shift θ (θ + s • v) s
  rw [ham_add]
  congr 1
  simp only [Pi.smul_apply, smul_eq_mul, Complex.ofReal_mul, ← smul_smul, ← Finset.smul_sum, hv]

/-- C2. General gauge theorem. If a unitary `S` maps `H(θ')` to `H(θ)`, commutes with every
population projector, and fixes the initial state up to a phase, then θ and θ' give identical
populations at all times. -/
theorem pop_unitary_invariance (θ θ' : Fin P → ℝ) (S : Matrix (Fin n) (Fin n) ℂ)
    (hS : S ∈ Matrix.unitaryGroup (Fin n) ℂ)
    (hH : S * M.ham θ' * Sᴴ = M.ham θ)
    (hP : ∀ a, S * M.proj a = M.proj a * S)
    (α : ℝ) (hψ : S *ᵥ M.ψ0 = Complex.exp (α * Complex.I) • M.ψ0)
    (a : Fin N) (t : ℝ) : M.pop a t θ' = M.pop a t θ := by
  have hSS : S * Sᴴ = 1 := by
    simpa [Matrix.star_eq_conjTranspose] using Matrix.mem_unitaryGroup_iff.mp hS
  have hSdS : Sᴴ * S = 1 := by
    simpa [Matrix.star_eq_conjTranspose] using Matrix.mem_unitaryGroup_iff'.mp hS
  have hSunit : IsUnit S := IsUnit.of_mul_eq_one Sᴴ hSS
  have hSinv : S⁻¹ = Sᴴ := Matrix.inv_eq_left_inv hSdS
  let A : (Fin P → ℝ) → Matrix (Fin n) (Fin n) ℂ := fun z =>
    (-(Complex.I * (t : ℂ))) • M.ham z
  have hconj : S * A θ' * Sᴴ = A θ := by
    dsimp [A]
    simp [Matrix.mul_smul, Matrix.smul_mul, hH]
  have hprop : M.prop θ t = S * M.prop θ' t * Sᴴ := by
    have hexp := Matrix.exp_conj S (A θ') hSunit
    rw [hSinv, hconj] at hexp
    exact hexp
  have hUS : M.prop θ t * S = S * M.prop θ' t := by
    rw [hprop]
    calc
      (S * M.prop θ' t * Sᴴ) * S = S * M.prop θ' t * (Sᴴ * S) := by noncomm_ring
      _ = S * M.prop θ' t := by rw [hSdS, Matrix.mul_one]
  let z : ℂ := Complex.exp (α * Complex.I)
  have hstate : S *ᵥ M.state θ' t = z • M.state θ t := by
    calc
      S *ᵥ M.state θ' t = (S * M.prop θ' t) *ᵥ M.ψ0 := by
        rw [VibronicModel.state, Matrix.mulVec_mulVec]
      _ = (M.prop θ t * S) *ᵥ M.ψ0 := by rw [hUS]
      _ = M.prop θ t *ᵥ (S *ᵥ M.ψ0) := by rw [Matrix.mulVec_mulVec]
      _ = M.prop θ t *ᵥ (z • M.ψ0) := by rw [hψ]
      _ = z • M.state θ t := by rw [VibronicModel.state, Matrix.mulVec_smul]
  have hPS : S *ᵥ (M.proj a *ᵥ M.state θ' t) = z • (M.proj a *ᵥ M.state θ t) := by
    calc
      S *ᵥ (M.proj a *ᵥ M.state θ' t) = (S * M.proj a) *ᵥ M.state θ' t := by
        rw [Matrix.mulVec_mulVec]
      _ = (M.proj a * S) *ᵥ M.state θ' t := by rw [hP a]
      _ = M.proj a *ᵥ (S *ᵥ M.state θ' t) := by rw [Matrix.mulVec_mulVec]
      _ = M.proj a *ᵥ (z • M.state θ t) := by rw [hstate]
      _ = z • (M.proj a *ᵥ M.state θ t) := by rw [Matrix.mulVec_smul]
  have hz : star z * z = 1 := by
    dsimp [z]
    rw [← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq,
      Complex.norm_exp_ofReal_mul_I]
    norm_num
  have hpop : star (M.state θ' t) ⬝ᵥ (M.proj a *ᵥ M.state θ' t) =
      star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ M.state θ t) := by
    calc
      star (M.state θ' t) ⬝ᵥ (M.proj a *ᵥ M.state θ' t) =
          star (S *ᵥ M.state θ' t) ⬝ᵥ (S *ᵥ (M.proj a *ᵥ M.state θ' t)) :=
        (dotProduct_unitary S hSdS _ _).symm
      _ = star (z • M.state θ t) ⬝ᵥ (z • (M.proj a *ᵥ M.state θ t)) := by
        rw [hstate, hPS]
      _ = star (M.state θ t) ⬝ᵥ (M.proj a *ᵥ M.state θ t) := by
        simp only [star_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
        rw [← mul_assoc, mul_comm z (star z), hz, one_mul]
  exact congrArg Complex.re hpop

/-- C4. PARITY SELECTION RULE. Suppose a unitary `S`
  * commutes with H₀ and with every generator except `G i`,
  * anticommutes with `G i`  (S Gᵢ S† = −Gᵢ),
  * commutes with every population projector,
  * fixes ψ₀ up to a phase.
Then at any θ with θᵢ = 0, the populations are even functions of θᵢ; hence the i-th column of
the Jacobian vanishes, and the whole i-th row/column of the Fisher matrix is zero. -/
theorem parity_pop_even (i : Fin P) (S : Matrix (Fin n) (Fin n) ℂ)
    (hS : S ∈ Matrix.unitaryGroup (Fin n) ℂ)
    (hH0 : S * M.H0 * Sᴴ = M.H0)
    (hGodd : S * M.G i * Sᴴ = -M.G i)
    (hGeven : ∀ j, j ≠ i → S * M.G j * Sᴴ = M.G j)
    (hP : ∀ a, S * M.proj a = M.proj a * S)
    (α : ℝ) (hψ : S *ᵥ M.ψ0 = Complex.exp (α * Complex.I) • M.ψ0)
    (θ : Fin P → ℝ) (hθ : θ i = 0) (a : Fin N) (t s : ℝ) :
    M.pop a t (θ + s • Pi.single i 1) = M.pop a t (θ - s • Pi.single i 1) := by
  apply M.pop_unitary_invariance _ _ S hS _ hP α hψ
  rw [M.ham_conj_reflect i S hH0 hGodd hGeven]
  congr 1
  funext j
  by_cases hj : j = i
  · subst hj; simp [hθ]
  · simp [hj]

theorem parity_fisher_row_zero (ts : Fin T → ℝ) (W : Matrix (Fin (N * T)) (Fin (N * T)) ℝ)
    (i : Fin P) (S : Matrix (Fin n) (Fin n) ℂ)
    (hS : S ∈ Matrix.unitaryGroup (Fin n) ℂ)
    (hH0 : S * M.H0 * Sᴴ = M.H0)
    (hGodd : S * M.G i * Sᴴ = -M.G i)
    (hGeven : ∀ j, j ≠ i → S * M.G j * Sᴴ = M.G j)
    (hP : ∀ a, S * M.proj a = M.proj a * S)
    (α : ℝ) (hψ : S *ᵥ M.ψ0 = Complex.exp (α * Complex.I) • M.ψ0)
    (θ : Fin P → ℝ) (hθ : θ i = 0) (hdiff : DifferentiableAt ℝ (M.obs ts) θ) :
    (∀ j, fimAt W (M.obs ts) θ i j = 0) ∧ (∀ j, fimAt W (M.obs ts) θ j i = 0) := by
  have hnull : IsNullDir (M.obs ts) θ (Pi.single i 1) := by
    apply isNullDir_of_even_line _ θ _ hdiff
    intro s
    funext k
    exact M.parity_pop_even i S hS hH0 hGodd hGeven hP α hψ θ hθ _ _ s
  exact fim_row_col_zero_of_col_zero W _ i hnull

/-- C6. DECOUPLED-BLOCK THEOREM. Let `Q` be an orthogonal projector such that
  * every Hamiltonian H(θ) commutes with Q (no coupling between range Q and its complement),
  * ψ₀ ∈ range Q,
  * the generators `G j`, j ∈ B, act only on the complement: Q Gⱼ = 0.
Then the populations do not depend on θⱼ for j ∈ B at all (exact, global unidentifiability). -/
theorem pop_indep_of_decoupled_block (Q : Matrix (Fin n) (Fin n) ℂ)
    (_hQh : Q.IsHermitian) (_hQi : Q * Q = Q)
    (hcomm : ∀ θ, M.ham θ * Q = Q * M.ham θ)
    (hψ : Q *ᵥ M.ψ0 = M.ψ0)
    (B : Finset (Fin P)) (hB : ∀ j ∈ B, Q * M.G j = 0)
    (θ θ' : Fin P → ℝ) (hθ : ∀ j, j ∉ B → θ j = θ' j) (a : Fin N) (t : ℝ) :
    M.pop a t θ = M.pop a t θ' := by
  have hQH : Q * M.ham θ = Q * M.ham θ' := by
    unfold ham
    rw [Matrix.mul_add, Matrix.mul_add, Finset.mul_sum, Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    rw [Matrix.mul_smul, Matrix.mul_smul]
    by_cases hj : j ∈ B
    · rw [hB j hj]; simp
    · rw [hθ j hj]
  set c : ℂ := -(Complex.I * (t : ℂ))
  have hAQ : (c • M.ham θ) * Q = (c • M.ham θ') * Q := by
    rw [Matrix.smul_mul, Matrix.smul_mul, hcomm θ, hcomm θ', hQH]
  have hA'Q : (c • M.ham θ') * Q = Q * (c • M.ham θ') := by
    rw [Matrix.smul_mul, Matrix.mul_smul, hcomm θ']
  have hexp := exp_mul_proj_eq _ _ Q hAQ hA'Q
  have hstate : M.state θ t = M.state θ' t := by
    unfold state prop
    rw [← hψ, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
    exact congrArg (· *ᵥ M.ψ0) hexp
  unfold pop
  rw [hstate]

end VibronicModel

/-! ### C3 and C5: concrete two-state vibronic instances (Kronecker structure vib ⊗ el). -/

section TwoState

variable {d : ℕ}

theorem sigmaZ_herm : σzᴴ = σz := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [σz, Matrix.conjTranspose]

theorem sigmaZ_mul_sigmaX_mul_sigmaZ : σz * σx * σz = -σx := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [σz, σx, Matrix.mul_apply, Fin.sum_univ_two]

theorem sigmaZ_mul_diag_mul_sigmaZ (D : Matrix (Fin 2) (Fin 2) ℂ) (hD : D.IsDiag) :
    σz * D * σz = D := by
  simp [Matrix.IsDiag] at hD
  have h01 : D 0 1 = 0 := hD (by decide)
  have h10 : D 1 0 = 0 := hD (by decide)
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp_all [σz, Matrix.mul_apply, Matrix.vecMul, dotProduct, Fin.sum_univ_two]

theorem sigmaZ_mul_self : σz * σz = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [σz, Matrix.mul_apply, Fin.sum_univ_two]

/-- C3. Diabatic sign gauge for two-state models: conjugating by `1 ⊗ σz` flips the sign of every
off-diagonal (σx) term and leaves diagonal terms and diabatic populations unchanged. Hence the
overall sign of the interstate coupling λ (jointly with all other σx terms) is unidentifiable. -/
theorem sigmaZ_conj_sigmaX (A : Matrix (Fin d) (Fin d) ℂ) :
    ((1 : Matrix (Fin d) (Fin d) ℂ) ⊗ₖ σz) * (A ⊗ₖ σx) * ((1 : Matrix (Fin d) (Fin d) ℂ) ⊗ₖ σz)ᴴ
      = -(A ⊗ₖ σx) := by
  rw [Matrix.conjTranspose_kronecker, Matrix.conjTranspose_one, sigmaZ_herm]
  simp only [← Matrix.mul_kronecker_mul, Matrix.one_mul, Matrix.mul_one,
    sigmaZ_mul_sigmaX_mul_sigmaZ]
  ext ⟨i, i'⟩ ⟨j, j'⟩
  simp

/-- C5. PARITY FOR A COUPLING COORDINATE. Let `R` be a unitary on the vibrational space that flips
the coupling coordinate `qc` (R qc R† = −qc), fixes the tuning coordinate `qt` and the
vibrational Hamiltonian `hv`, and fixes the initial vibrational state. Put S = R ⊗ σz. Then
  * the linear coupling `qc ⊗ σx` (λ) is EVEN under S,
  * the tuning terms `qt ⊗ D` (κ, D diagonal) are EVEN,
  * the quadratic off-diagonal term `qc² ⊗ σx` (γ) is ODD,
so C4 applies to γ: at γ* = 0, population data from |state⟩ ⊗ |even vibrational state⟩ carry
zero Fisher information about γ. -/
theorem lvc_parity_classification (R qc qt hv : Matrix (Fin d) (Fin d) ℂ)
    (hR : R ∈ Matrix.unitaryGroup (Fin d) ℂ)
    (hqc : R * qc * Rᴴ = -qc) (hqt : R * qt * Rᴴ = qt) (hhv : R * hv * Rᴴ = hv)
    (D : Matrix (Fin 2) (Fin 2) ℂ) (hD : D.IsDiag) :
    let S := R ⊗ₖ σz
    S * (qc ⊗ₖ σx) * Sᴴ = qc ⊗ₖ σx ∧
    S * (qt ⊗ₖ D) * Sᴴ = qt ⊗ₖ D ∧
    S * (hv ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) * Sᴴ = hv ⊗ₖ 1 ∧
    S * ((qc * qc) ⊗ₖ σx) * Sᴴ = -((qc * qc) ⊗ₖ σx) := by
  dsimp
  have hRdR : Rᴴ * R = 1 := by
    simpa [Matrix.star_eq_conjTranspose] using Matrix.mem_unitaryGroup_iff'.mp hR
  have hqc2 : R * (qc * qc) * Rᴴ = qc * qc := by
    calc
      R * (qc * qc) * Rᴴ = R * qc * 1 * qc * Rᴴ := by noncomm_ring
      _ = R * qc * (Rᴴ * R) * qc * Rᴴ := by rw [hRdR]
      _ = (R * qc * Rᴴ) * (R * qc * Rᴴ) := by noncomm_ring
      _ = qc * qc := by rw [hqc]; noncomm_ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Matrix.conjTranspose_kronecker, sigmaZ_herm,
      ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, hqc,
      sigmaZ_mul_sigmaX_mul_sigmaZ]
    ext ⟨i, i'⟩ ⟨j, j'⟩
    simp
  · rw [Matrix.conjTranspose_kronecker, sigmaZ_herm,
      ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, hqt,
      sigmaZ_mul_diag_mul_sigmaZ D hD]
  · rw [Matrix.conjTranspose_kronecker, sigmaZ_herm,
      ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, hhv,
      Matrix.mul_one, sigmaZ_mul_self]
    try simp
  · rw [Matrix.conjTranspose_kronecker, sigmaZ_herm,
      ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, hqc2,
      sigmaZ_mul_sigmaX_mul_sigmaZ]
    ext ⟨i, i'⟩ ⟨j, j'⟩
    simp

end TwoState

end Helios
