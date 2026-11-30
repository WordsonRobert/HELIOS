/-
  HELIOS Project — Operator-Space Fisher Geometry (N = 2)
  Non-circular: Y enters as commutator consequence, not assumption.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

open Matrix Complex

namespace HELIOS.N2

abbrev Mat2 := Matrix (Fin 2) (Fin 2) ℂ

def Xobs : Mat2 := fun i j =>
  if i.val = 0 ∧ j.val = 1 then 1
  else if i.val = 1 ∧ j.val = 0 then 1
  else 0

def Yobs : Mat2 := fun i j =>
  if i.val = 0 ∧ j.val = 1 then -I
  else if i.val = 1 ∧ j.val = 0 then I
  else 0

def Zobs : Mat2 := fun i j =>
  if i.val = 0 ∧ j.val = 0 then 1
  else if i.val = 1 ∧ j.val = 1 then -1
  else 0

noncomputable def hermH (a b : ℝ) (z : ℂ) : Mat2 := fun i j =>
  if i.val = 0 ∧ j.val = 0 then (a : ℂ)
  else if i.val = 1 ∧ j.val = 1 then (b : ℂ)
  else if i.val = 0 ∧ j.val = 1 then z
  else if i.val = 1 ∧ j.val = 0 then starRingEnd ℂ z
  else 0

@[simp] lemma hermH_00 (a b : ℝ) (z : ℂ) : hermH a b z (0:Fin 2) (0:Fin 2) = (a:ℂ) := by simp [hermH]
@[simp] lemma hermH_01 (a b : ℝ) (z : ℂ) : hermH a b z (0:Fin 2) (1:Fin 2) = z := by simp [hermH]
@[simp] lemma hermH_10 (a b : ℝ) (z : ℂ) : hermH a b z (1:Fin 2) (0:Fin 2) = starRingEnd ℂ z := by simp [hermH]
@[simp] lemma hermH_11 (a b : ℝ) (z : ℂ) : hermH a b z (1:Fin 2) (1:Fin 2) = (b:ℂ) := by simp [hermH]

@[simp] lemma Xobs_00 : Xobs (0:Fin 2) (0:Fin 2) = 0 := by simp [Xobs]
@[simp] lemma Xobs_01 : Xobs (0:Fin 2) (1:Fin 2) = 1 := by simp [Xobs]
@[simp] lemma Xobs_10 : Xobs (1:Fin 2) (0:Fin 2) = 1 := by simp [Xobs]
@[simp] lemma Xobs_11 : Xobs (1:Fin 2) (1:Fin 2) = 0 := by simp [Xobs]

@[simp] lemma Zobs_00 : Zobs (0:Fin 2) (0:Fin 2) = 1  := by simp [Zobs]
@[simp] lemma Zobs_01 : Zobs (0:Fin 2) (1:Fin 2) = 0  := by simp [Zobs]
@[simp] lemma Zobs_10 : Zobs (1:Fin 2) (0:Fin 2) = 0  := by simp [Zobs]
@[simp] lemma Zobs_11 : Zobs (1:Fin 2) (1:Fin 2) = -1 := by simp [Zobs]

def IsNonDegenerate (a b : ℝ) (z : ℂ) : Prop := ¬(a = b ∧ z = 0)

def lb (A B : Mat2) : Mat2 := A * B - B * A

private lemma mulApply2 (A B : Mat2) (i j : Fin 2) :
    (A * B) i j = A i 0 * B 0 j + A i 1 * B 1 j := by
  simp [Matrix.mul_apply, Fin.sum_univ_two]

/-! ## §5  [H, X] — Y derived as commutator consequence -/

lemma lb_hermH_X (a b : ℝ) (z : ℂ) (i j : Fin 2) :
    lb (hermH a b z) Xobs i j =
    (if i.val = 0 ∧ j.val = 0 then z - starRingEnd ℂ z
     else if i.val = 0 ∧ j.val = 1 then (a:ℂ) - b
     else if i.val = 1 ∧ j.val = 0 then (b:ℂ) - a
     else starRingEnd ℂ z - z) := by
  fin_cases i <;> fin_cases j <;>
  simp [lb, mulApply2, Matrix.sub_apply] <;>
  push_cast <;> ring

/-- KDC pyrazine: H₀₁ = i·λ. Y-type generators appear as commutator
    output — they are DERIVED, not assumed in observable set 𝒪. -/
lemma lb_hermH_X_imaginary (a b : ℝ) (ω : ℝ) (i j : Fin 2) :
    lb (hermH a b (I * ω)) Xobs i j =
    (if i.val = 0 ∧ j.val = 0 then 2 * I * ω
     else if i.val = 0 ∧ j.val = 1 then (a:ℂ) - b
     else if i.val = 1 ∧ j.val = 0 then (b:ℂ) - a
     else -2 * I * ω) := by
  fin_cases i <;> fin_cases j <;>
  simp only [lb, mulApply2, Matrix.sub_apply,
             hermH_00, hermH_01, hermH_10, hermH_11,
             Xobs_00, Xobs_01, Xobs_10, Xobs_11] <;>
  norm_num <;> ring

/-! ## §8  Schur\'s Lemma N=2 -/

private lemma offdiag_zero_of_comm_Z (δH : Mat2) (hZ : lb δH Zobs = 0) :
    δH (0:Fin 2) (1:Fin 2) = 0 ∧ δH (1:Fin 2) (0:Fin 2) = 0 := by
  have e01 : lb δH Zobs (0:Fin 2) (1:Fin 2) = 0 := congr_fun (congr_fun hZ 0) 1
  have e10 : lb δH Zobs (1:Fin 2) (0:Fin 2) = 0 := congr_fun (congr_fun hZ 1) 0
  simp only [lb, mulApply2, Matrix.sub_apply,
             Zobs_00, Zobs_01, Zobs_10, Zobs_11] at e01 e10
  norm_num at e01 e10
  exact ⟨by linear_combination -e01 / 2, e10⟩

private lemma diag_eq_of_comm_X (δH : Mat2) (hX : lb δH Xobs = 0)
    (h01 : δH (0:Fin 2) (1:Fin 2) = 0)
    (_h10 : δH (1:Fin 2) (0:Fin 2) = 0) :
    δH (0:Fin 2) (0:Fin 2) = δH (1:Fin 2) (1:Fin 2) := by
  have e : lb δH Xobs (0:Fin 2) (1:Fin 2) = 0 := congr_fun (congr_fun hX 0) 1
  simp only [lb, mulApply2, Matrix.sub_apply,
             Xobs_00, Xobs_01, Xobs_11, h01] at e
  norm_num at e
  exact sub_eq_zero.mp e

theorem schur_N2 (δH : Mat2) (hX : lb δH Xobs = 0) (hZ : lb δH Zobs = 0) :
    ∃ c : ℂ, δH = c • (1 : Mat2) := by
  obtain ⟨h01, h10⟩ := offdiag_zero_of_comm_Z δH hZ
  have h00_11 := diag_eq_of_comm_X δH hX h01 h10
  refine ⟨δH (0:Fin 2) (0:Fin 2), ?_⟩
  ext i j
  fin_cases i <;> fin_cases j <;>
  simp only [Matrix.smul_apply, Matrix.one_apply] <;>
  simp_all

/-! ## §9  Main Theorem -/

theorem fisher_null_N2 (a b : ℝ) (z : ℂ)
    (_hIrr : z ≠ 0) (_hND : IsNonDegenerate a b z)
    (δH : Mat2) (_hHerm : δH.IsHermitian)
    (hComm_X : lb δH Xobs = 0) (hComm_Z : lb δH Zobs = 0) :
    ∃ c : ℂ, δH = c • (1 : Mat2) :=
  schur_N2 δH hComm_X hComm_Z

/-! ## §10  c ∈ ℝ -/

theorem null_is_real_shift (δH : Mat2) (hHerm : δH.IsHermitian)
    (c : ℂ) (hc : δH = c • (1 : Mat2)) : c.im = 0 := by
  have h00 : δH (0:Fin 2) (0:Fin 2) = c := by
    rw [hc]; simp [Matrix.smul_apply, Matrix.one_apply]
  -- hHerm says conjTranspose δH = δH, so (δH)ᴴ 0 0 = δH 0 0
  -- i.e. star (δH 0 0) = δH 0 0, i.e. δH 0 0 is self-adjoint
  have hself : star (δH (0:Fin 2) (0:Fin 2)) = δH (0:Fin 2) (0:Fin 2) := by
    have key := congr_fun (congr_fun hHerm (0:Fin 2)) (0:Fin 2)
    simp only [Matrix.conjTranspose, Matrix.transpose_apply,
               Matrix.map_apply] at key
    exact key
  rw [h00] at hself
  -- star c = c means c is real
  rw [star_def] at hself
  exact Complex.conj_eq_iff_im.mp hself

end HELIOS.N2
