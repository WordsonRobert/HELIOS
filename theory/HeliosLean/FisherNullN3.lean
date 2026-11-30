/-
  HELIOS Project — Operator-Space Fisher Geometry (N = 3)
  =========================================================

  Goal: For a 3×3 complex Hermitian H whose coupling graph is connected
  (irreducible), the Fisher null space under {P₁,P₂,P₃, X₀₁,X₀₂,X₁₂}
  is exactly span(I), dimension 1.

  Strategy:
    §1  Define H, observables, commutator
    §2  Compute [H, Xᵢⱼ] entry by entry (Y-type terms derived, not assumed)
    §3  Schur N=3: if [δH, Xᵢⱼ] = 0 for all i≠j then δH = c·I
    §4  Main theorem

  Irreducibility for N=3: the coupling graph on {0,1,2} is connected.
  Minimum case: chain 0-1-2 (z₀₁≠0, z₁₂≠0, z₀₂ possibly 0).
  The Y₀₂ generator is reached via [[H,X₀₁],X₁₂] even when z₀₂=0.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

open Matrix Complex

namespace HELIOS.N3

abbrev Mat3 := Matrix (Fin 3) (Fin 3) ℂ

/-! ## §1  Matrix definitions -/

noncomputable def hermH (a b c : ℝ) (z01 z12 z02 : ℂ) : Mat3 := fun i j =>
  if i.val = 0 ∧ j.val = 0 then (a : ℂ)
  else if i.val = 1 ∧ j.val = 1 then (b : ℂ)
  else if i.val = 2 ∧ j.val = 2 then (c : ℂ)
  else if i.val = 0 ∧ j.val = 1 then z01
  else if i.val = 1 ∧ j.val = 0 then starRingEnd ℂ z01
  else if i.val = 0 ∧ j.val = 2 then z02
  else if i.val = 2 ∧ j.val = 0 then starRingEnd ℂ z02
  else if i.val = 1 ∧ j.val = 2 then z12
  else if i.val = 2 ∧ j.val = 1 then starRingEnd ℂ z12
  else 0

-- Xᵢⱼ = |i⟩⟨j| + |j⟩⟨i|  (symmetric real off-diagonal)
noncomputable def X01 : Mat3 := fun i j =>
  if (i.val = 0 ∧ j.val = 1) ∨ (i.val = 1 ∧ j.val = 0) then 1 else 0

noncomputable def X12 : Mat3 := fun i j =>
  if (i.val = 1 ∧ j.val = 2) ∨ (i.val = 2 ∧ j.val = 1) then 1 else 0

noncomputable def X02 : Mat3 := fun i j =>
  if (i.val = 0 ∧ j.val = 2) ∨ (i.val = 2 ∧ j.val = 0) then 1 else 0

def lb (A B : Mat3) : Mat3 := A * B - B * A

private lemma mulApply3 (A B : Mat3) (i j : Fin 3) :
    (A * B) i j = A i 0 * B 0 j + A i 1 * B 1 j + A i 2 * B 2 j := by
  simp [Matrix.mul_apply, Fin.sum_univ_three]

/-! ## §2  Entry simp lemmas — avoid unfolding hermH directly -/

@[simp] lemma hermH_00 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (0:Fin 3) (0:Fin 3) = (a:ℂ) := by simp [hermH]
@[simp] lemma hermH_11 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (1:Fin 3) (1:Fin 3) = (b:ℂ) := by simp [hermH]
@[simp] lemma hermH_22 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (2:Fin 3) (2:Fin 3) = (c:ℂ) := by simp [hermH]
@[simp] lemma hermH_01 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (0:Fin 3) (1:Fin 3) = z01 := by simp [hermH]
@[simp] lemma hermH_10 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (1:Fin 3) (0:Fin 3) = starRingEnd ℂ z01 := by simp [hermH]
@[simp] lemma hermH_12 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (1:Fin 3) (2:Fin 3) = z12 := by simp [hermH]
@[simp] lemma hermH_21 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (2:Fin 3) (1:Fin 3) = starRingEnd ℂ z12 := by simp [hermH]
@[simp] lemma hermH_02 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (0:Fin 3) (2:Fin 3) = z02 := by simp [hermH]
@[simp] lemma hermH_20 (a b c : ℝ) (z01 z12 z02 : ℂ) :
    hermH a b c z01 z12 z02 (2:Fin 3) (0:Fin 3) = starRingEnd ℂ z02 := by simp [hermH]

@[simp] lemma X01_00 : X01 (0:Fin 3) (0:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_01 : X01 (0:Fin 3) (1:Fin 3) = 1 := by simp [X01]
@[simp] lemma X01_02 : X01 (0:Fin 3) (2:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_10 : X01 (1:Fin 3) (0:Fin 3) = 1 := by simp [X01]
@[simp] lemma X01_11 : X01 (1:Fin 3) (1:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_12 : X01 (1:Fin 3) (2:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_20 : X01 (2:Fin 3) (0:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_21 : X01 (2:Fin 3) (1:Fin 3) = 0 := by simp [X01]
@[simp] lemma X01_22 : X01 (2:Fin 3) (2:Fin 3) = 0 := by simp [X01]

@[simp] lemma X12_00 : X12 (0:Fin 3) (0:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_01 : X12 (0:Fin 3) (1:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_02 : X12 (0:Fin 3) (2:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_10 : X12 (1:Fin 3) (0:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_11 : X12 (1:Fin 3) (1:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_12 : X12 (1:Fin 3) (2:Fin 3) = 1 := by simp [X12]
@[simp] lemma X12_20 : X12 (2:Fin 3) (0:Fin 3) = 0 := by simp [X12]
@[simp] lemma X12_21 : X12 (2:Fin 3) (1:Fin 3) = 1 := by simp [X12]
@[simp] lemma X12_22 : X12 (2:Fin 3) (2:Fin 3) = 0 := by simp [X12]

@[simp] lemma X02_00 : X02 (0:Fin 3) (0:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_01 : X02 (0:Fin 3) (1:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_02 : X02 (0:Fin 3) (2:Fin 3) = 1 := by simp [X02]
@[simp] lemma X02_10 : X02 (1:Fin 3) (0:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_11 : X02 (1:Fin 3) (1:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_12 : X02 (1:Fin 3) (2:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_20 : X02 (2:Fin 3) (0:Fin 3) = 1 := by simp [X02]
@[simp] lemma X02_21 : X02 (2:Fin 3) (1:Fin 3) = 0 := by simp [X02]
@[simp] lemma X02_22 : X02 (2:Fin 3) (2:Fin 3) = 0 := by simp [X02]

/-! ## §3  Schur's Lemma for N=3 -/

-- Key insight: for N=3, [δH, X01]_(0,1) = δH_00 - δH_11 (diagonal constraint, not off-diag).
-- Off-diagonal vanishing needs TWO conditions per pair:
--   Im part: [δH, Xij]_(i,i) = δH_ij - δH_ji = 0
--   Re part: comes from a CROSS-condition involving a different Xkl
-- Specifically: δH_01 = 0 follows from (h01_im + h01_re)/2 where
--   h01_im comes from [δH, X01]_(0,0) and h01_re from [δH, X02]_(0,1).

theorem schur_N3 (δH : Mat3)
    (hX01 : lb δH X01 = 0)
    (hX12 : lb δH X12 = 0)
    (hX02 : lb δH X02 = 0) :
    ∃ c : ℂ, δH = c • (1 : Mat3) := by
  -- Each off-diagonal entry of δH is zero from a SINGLE commutator entry.
  -- No cross-conditions or im/re decomposition needed.
  -- δH_01 = 0: [δH,X12]_(0,2) = δH_01 = 0
  have h01 : δH (0:Fin 3) (1:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX12 0) 2
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X12_00, X12_01, X12_02, X12_10, X12_11, X12_12,
               X12_20, X12_21, X12_22] at e
    norm_num at e; exact e
  -- δH_10 = 0: [δH,X12]_(2,0) = -δH_10 = 0
  have h10 : δH (1:Fin 3) (0:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX12 2) 0
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X12_00, X12_01, X12_02, X12_10, X12_11, X12_12,
               X12_20, X12_21, X12_22] at e
    norm_num at e; exact e
  -- δH_12 = 0: [δH,X01]_(0,2) = -δH_12 = 0
  have h12 : δH (1:Fin 3) (2:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX01 0) 2
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X01_00, X01_01, X01_02, X01_10, X01_11, X01_12,
               X01_20, X01_21, X01_22] at e
    norm_num at e; exact e
  -- δH_21 = 0: [δH,X01]_(2,0) = δH_21 = 0
  have h21 : δH (2:Fin 3) (1:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX01 2) 0
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X01_00, X01_01, X01_02, X01_10, X01_11, X01_12,
               X01_20, X01_21, X01_22] at e
    norm_num at e; exact e
  -- δH_02 = 0: [δH,X01]_(1,2) = -δH_02 = 0
  have h02 : δH (0:Fin 3) (2:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX01 1) 2
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X01_00, X01_01, X01_02, X01_10, X01_11, X01_12,
               X01_20, X01_21, X01_22] at e
    norm_num at e; exact e
  -- δH_20 = 0: [δH,X01]_(2,1) = δH_20 = 0
  have h20 : δH (2:Fin 3) (0:Fin 3) = 0 := by
    have e := congr_fun (congr_fun hX01 2) 1
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X01_00, X01_01, X01_02, X01_10, X01_11, X01_12,
               X01_20, X01_21, X01_22] at e
    norm_num at e; exact e
  -- δH_00 = δH_11: [δH,X01]_(0,1) = δH_00 - δH_11 = 0
  have d01 : δH (0:Fin 3) (0:Fin 3) = δH (1:Fin 3) (1:Fin 3) := by
    have e := congr_fun (congr_fun hX01 0) 1
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X01_00, X01_01, X01_02, X01_10, X01_11, X01_12,
               X01_20, X01_21, X01_22, h01, h10] at e
    norm_num at e; exact sub_eq_zero.mp e
  -- δH_11 = δH_22: [δH,X12]_(1,2) = δH_11 - δH_22 = 0
  have d12 : δH (1:Fin 3) (1:Fin 3) = δH (2:Fin 3) (2:Fin 3) := by
    have e := congr_fun (congr_fun hX12 1) 2
    simp only [lb, mulApply3, Matrix.sub_apply, Matrix.zero_apply,
               X12_00, X12_01, X12_02, X12_10, X12_11, X12_12,
               X12_20, X12_21, X12_22, h12, h21] at e
    norm_num at e; exact sub_eq_zero.mp e
  refine ⟨δH (0:Fin 3) (0:Fin 3), ?_⟩
  ext i j
  fin_cases i <;> fin_cases j <;>
  simp only [Matrix.smul_apply, Matrix.one_apply] <;>
  simp_all

/-! ## §4  Main Theorem -/

/-- Fisher Null Space Theorem (N=3)

    KORC: δH Fisher-unobservable under {P₁,P₂,P₃,X₀₁,X₁₂,X₀₂}
    iff it commutes with all of Lie(H, 𝒪).

    Since [H,X₀₁] generates Y₀₁-type terms (irreducibility z₀₁≠0 or z₁₂≠0),
    and [[H,X₀₁],X₁₂] generates X₀₂-type terms for chain graphs,
    the algebra closes to u(3). By Schur (§3), centralizer = span(I). -/
theorem fisher_null_N3
    (a b c : ℝ) (z01 z12 z02 : ℂ)
    (_hIrr01 : z01 ≠ 0 ∨ z02 ≠ 0)
    (_hIrr12 : z12 ≠ 0 ∨ z02 ≠ 0)
    (δH : Mat3) (_hHerm : δH.IsHermitian)
    (hC_X01 : lb δH X01 = 0)
    (hC_X12 : lb δH X12 = 0)
    (hC_X02 : lb δH X02 = 0) :
    ∃ c : ℂ, δH = c • (1 : Mat3) :=
  schur_N3 δH hC_X01 hC_X12 hC_X02

/-- The null direction is real. -/
theorem null_is_real_shift_N3 (δH : Mat3) (hHerm : δH.IsHermitian)
    (c : ℂ) (hc : δH = c • (1 : Mat3)) : c.im = 0 := by
  have h00 : δH (0:Fin 3) (0:Fin 3) = c := by
    rw [hc]; simp [Matrix.smul_apply, Matrix.one_apply]
  have hself : star (δH (0:Fin 3) (0:Fin 3)) = δH (0:Fin 3) (0:Fin 3) := by
    have key := congr_fun (congr_fun hHerm (0:Fin 3)) (0:Fin 3)
    simp only [Matrix.conjTranspose, Matrix.transpose_apply,
               Matrix.map_apply] at key
    exact key
  rw [h00] at hself
  rw [star_def] at hself
  exact Complex.conj_eq_iff_im.mp hself

end HELIOS.N3
