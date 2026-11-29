import HeliosTheory.Symmetry
open Matrix Complex
noncomputable section
namespace Helios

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

namespace VibronicModel
variable {n P N T : ℕ} (M : VibronicModel n P N)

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

theorem parity_pop_even' (i : Fin P) (S : Matrix (Fin n) (Fin n) ℂ)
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
  · simp [Function.update_of_ne hj, Pi.single_apply, hj]

end VibronicModel
end Helios
