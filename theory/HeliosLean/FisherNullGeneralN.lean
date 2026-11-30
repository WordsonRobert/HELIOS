import Mathlib.Data.Matrix.Basic
import Mathlib.Algebra.Module.Basic
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.Data.Complex.Basic
import Mathlib.Tactic

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unreachableTactic false
set_option maxRecDepth 1000

open Matrix

namespace HELIOS.GeneralN

/-!
lbN = commutator [A,B] = AB-BA.
XchainN = symmetric E_{k,k+1}+E_{k+1,k}, YchainN = antisymmetric i*E_{k,k+1}-i*E_{k+1,k}.
[δH,X]=0 ⟹ δH_{k,k+1}=δH_{k+1,k}. [δH,Y]=0 ⟹ δH_{k,k+1}=-δH_{k+1,k}. Together ⟹ =0.
-/

noncomputable abbrev lbN (N : ℕ) (A B : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ := A * B - B * A

noncomputable def XchainN (N : ℕ) (k : Fin N) (hk : k.val + 1 < N) :
    Matrix (Fin N) (Fin N) ℂ :=
  fun i j =>
    if i.val = k.val ∧ j.val = k.val + 1 then 1
    else if i.val = k.val + 1 ∧ j.val = k.val then 1
    else 0

noncomputable def YchainN (N : ℕ) (k : Fin N) (hk : k.val + 1 < N) :
    Matrix (Fin N) (Fin N) ℂ :=
  fun i j =>
    if i.val = k.val ∧ j.val = k.val + 1 then Complex.I
    else if i.val = k.val + 1 ∧ j.val = k.val then -Complex.I
    else 0

@[simp] lemma XchainN_apply (N : ℕ) (k : Fin N) (hk : k.val + 1 < N) (i j : Fin N) :
    XchainN N k hk i j =
    if i.val = k.val ∧ j.val = k.val + 1 then 1
    else if i.val = k.val + 1 ∧ j.val = k.val then 1
    else 0 := rfl

@[simp] lemma YchainN_apply (N : ℕ) (k : Fin N) (hk : k.val + 1 < N) (i j : Fin N) :
    YchainN N k hk i j =
    if i.val = k.val ∧ j.val = k.val + 1 then Complex.I
    else if i.val = k.val + 1 ∧ j.val = k.val then -Complex.I
    else 0 := rfl

private lemma entry_zero {N : ℕ} {δH O : Matrix (Fin N) (Fin N) ℂ}
    (hcomm : lbN N δH O = 0) (i j : Fin N) : lbN N δH O i j = 0 :=
  congr_fun (congr_fun hcomm i) j

/-! ## Sum helpers -/

-- Evaluate sums of the form ∑_m indicator(m) * f(m) by picking out the single nonzero term.
-- We view the summand as a function g : Fin N → ℂ and apply Finset.sum_eq_single.

private lemma fin_sum_ite_mul {N : ℕ} (c : ℕ) (hc : c < N) (f : Fin N → ℂ) :
    ∑ m : Fin N, (if m.val = c then (1 : ℂ) else 0) * f m = f ⟨c, hc⟩ := by
  have hmain : (fun m : Fin N => (if m.val = c then (1:ℂ) else 0) * f m) ⟨c, hc⟩ = f ⟨c, hc⟩ := by
    simp
  rw [← hmain]
  apply Finset.sum_eq_single_of_mem _ (Finset.mem_univ _)
  intro b _ hb
  have : b.val ≠ c := fun h => hb (Fin.ext h)
  simp [this]

private lemma fin_sum_mul_ite {N : ℕ} (c : ℕ) (hc : c < N) (f : Fin N → ℂ) :
    ∑ m : Fin N, f m * (if m.val = c then (1 : ℂ) else 0) = f ⟨c, hc⟩ := by
  have hmain : (fun m : Fin N => f m * (if m.val = c then (1:ℂ) else 0)) ⟨c, hc⟩ = f ⟨c, hc⟩ := by
    simp only [show (⟨c, hc⟩ : Fin N).val = c from rfl, if_true, mul_one]
  rw [← hmain]
  apply Finset.sum_eq_single_of_mem _ (Finset.mem_univ _)
  intro b _ hb
  have : b.val ≠ c := fun h => hb (Fin.ext h)
  simp [this]

private lemma fin_sum_ite_I_mul {N : ℕ} (c : ℕ) (hc : c < N) (f : Fin N → ℂ) :
    ∑ m : Fin N, (if m.val = c then Complex.I else 0) * f m = Complex.I * f ⟨c, hc⟩ := by
  have hmain : (fun m : Fin N => (if m.val = c then Complex.I else 0) * f m) ⟨c, hc⟩ =
      Complex.I * f ⟨c, hc⟩ := by
    simp only [show (⟨c, hc⟩ : Fin N).val = c from rfl, if_true]
  rw [← hmain]
  apply Finset.sum_eq_single_of_mem _ (Finset.mem_univ _)
  intro b _ hb
  have : b.val ≠ c := fun h => hb (Fin.ext h)
  simp [this]

private lemma fin_sum_mul_ite_I {N : ℕ} (c : ℕ) (hc : c < N) (f : Fin N → ℂ) :
    ∑ m : Fin N, f m * (if m.val = c then Complex.I else 0) = f ⟨c, hc⟩ * Complex.I := by
  have hmain : (fun m : Fin N => f m * (if m.val = c then Complex.I else 0)) ⟨c, hc⟩ =
      f ⟨c, hc⟩ * Complex.I := by
    simp only [show (⟨c, hc⟩ : Fin N).val = c from rfl, if_true]
  rw [← hmain]
  apply Finset.sum_eq_single_of_mem _ (Finset.mem_univ _)
  intro b _ hb
  have : b.val ≠ c := fun h => hb (Fin.ext h)
  simp [this]

/-! ## Column/row sums -/

-- ∑_m δH i m * X_{m, k+1} = δH i k
private lemma X_mul_col_k1 {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (i : Fin N) :
    ∑ m : Fin N, δH i m * XchainN N k hk m ⟨k.val + 1, hk⟩ = δH i k := by
  have hne : ¬(k.val + 1 = k.val) := by omega
  simp only [XchainN_apply, show (k.val + 1 : ℕ) = k.val + 1 from rfl, and_true,
             hne, and_false, ite_false]
  exact fin_sum_mul_ite k.val k.isLt (δH i)

-- ∑_m δH i m * X_{m, k} = δH i ⟨k+1, hk⟩
private lemma X_mul_col_k {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (i : Fin N) :
    ∑ m : Fin N, δH i m * XchainN N k hk m k = δH i ⟨k.val + 1, hk⟩ := by
  have hne : ¬(k.val = k.val + 1) := by omega
  simp only [XchainN_apply, hne, false_and, ite_false,
             show (k.val : ℕ) = k.val from rfl, and_true, and_false, ite_false]
  exact fin_sum_mul_ite (k.val + 1) hk (δH i)

-- ∑_m δH i m * X_{m, j} = 0 (j ≠ k, j ≠ k+1)
private lemma X_mul_col_other {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (i j : Fin N)
    (hj_k : j.val ≠ k.val) (hj_k1 : j.val ≠ k.val + 1) :
    ∑ m : Fin N, δH i m * XchainN N k hk m j = 0 :=
  Finset.sum_eq_zero (fun m _ => by
    simp only [XchainN_apply]
    split_ifs with h1 h2
    · exact absurd h1.2 hj_k1
    · exact absurd h2.2 hj_k
    · exact mul_zero _)

-- ∑_m X_{k, m} * δH m j = δH ⟨k+1, hk⟩ j
private lemma X_row_k_mul {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (j : Fin N) :
    ∑ m : Fin N, XchainN N k hk k m * δH m j = δH ⟨k.val + 1, hk⟩ j := by
  have hne : ¬(k.val = k.val + 1) := by omega
  simp only [XchainN_apply, show (k.val : ℕ) = k.val from rfl, true_and,
             hne, false_and, ite_false]
  exact fin_sum_ite_mul (k.val + 1) hk (fun m => δH m j)

-- ∑_m X_{k+1, m} * δH m j = δH k j
private lemma X_row_k1_mul {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (j : Fin N) :
    ∑ m : Fin N, XchainN N k hk ⟨k.val + 1, hk⟩ m * δH m j = δH k j := by
  have hne : ¬(k.val + 1 = k.val) := by omega
  simp only [XchainN_apply, hne, false_and, ite_false,
             show (k.val + 1 : ℕ) = k.val + 1 from rfl, true_and]
  exact fin_sum_ite_mul k.val k.isLt (fun m => δH m j)

-- ∑_m X_{i, m} * δH m j = 0 (i ≠ k, i ≠ k+1)
private lemma X_row_other_mul {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (i j : Fin N)
    (hi_k : i.val ≠ k.val) (hi_k1 : i.val ≠ k.val + 1) :
    ∑ m : Fin N, XchainN N k hk i m * δH m j = 0 :=
  Finset.sum_eq_zero (fun m _ => by
    simp only [XchainN_apply]
    split_ifs with h1 h2
    · exact absurd h1.1 hi_k
    · exact absurd h2.1 hi_k1
    · exact zero_mul _)

-- ∑_m δH i m * Y_{m, k} = -i * δH i ⟨k+1, hk⟩
private lemma Y_mul_col_k {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (i : Fin N) :
    ∑ m : Fin N, δH i m * YchainN N k hk m k = -Complex.I * δH i ⟨k.val + 1, hk⟩ := by
  have hne : ¬(k.val = k.val + 1) := by omega
  simp only [YchainN_apply, hne, and_false, ite_false,
             show (k.val : ℕ) = k.val from rfl, and_true]
  -- goal: ∑ m, δH i m * (if m.val = k.val+1 then -I else 0) = -I * δH i ⟨k+1⟩
  have neg : ∑ m : Fin N, δH i m * (if m.val = k.val + 1 then -Complex.I else 0) =
      -(∑ m : Fin N, δH i m * (if m.val = k.val + 1 then Complex.I else 0)) := by
    simp_rw [show ∀ m : Fin N, δH i m * (if m.val = k.val + 1 then -Complex.I else 0) =
        -(δH i m * (if m.val = k.val + 1 then Complex.I else 0)) from
        fun m => by split_ifs <;> ring]
    rw [Finset.sum_neg_distrib]
  rw [neg, fin_sum_mul_ite_I (k.val + 1) hk (δH i)]; ring

-- ∑_m Y_{k, m} * δH m j = i * δH ⟨k+1, hk⟩ j
private lemma Y_row_k_mul {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (j : Fin N) :
    ∑ m : Fin N, YchainN N k hk k m * δH m j = Complex.I * δH ⟨k.val + 1, hk⟩ j := by
  have hne : ¬(k.val = k.val + 1) := by omega
  simp only [YchainN_apply, show (k.val : ℕ) = k.val from rfl, true_and,
             hne, false_and, ite_false]
  exact fin_sum_ite_I_mul (k.val + 1) hk (fun m => δH m j)

/-! ## Key lemmas -/

lemma comm_X_sym {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (hX : lbN N δH (XchainN N k hk) = 0) :
    δH k ⟨k.val + 1, hk⟩ = δH ⟨k.val + 1, hk⟩ k := by
  have e := entry_zero hX k k
  change ∑ m, δH k m * XchainN N k hk m k -
         ∑ m, XchainN N k hk k m * δH m k = 0 at e
  rw [X_mul_col_k, X_row_k_mul] at e
  exact sub_eq_zero.mp e

lemma comm_X_diag {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (hX : lbN N δH (XchainN N k hk) = 0) :
    δH k k = δH ⟨k.val + 1, hk⟩ ⟨k.val + 1, hk⟩ := by
  have e := entry_zero hX k ⟨k.val + 1, hk⟩
  change ∑ m, δH k m * XchainN N k hk m ⟨k.val+1,hk⟩ -
         ∑ m, XchainN N k hk k m * δH m ⟨k.val+1,hk⟩ = 0 at e
  rw [X_mul_col_k1, X_row_k_mul] at e
  exact sub_eq_zero.mp e

lemma comm_Y_antisym {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (hY : lbN N δH (YchainN N k hk) = 0) :
    δH k ⟨k.val + 1, hk⟩ = -δH ⟨k.val + 1, hk⟩ k := by
  have e := entry_zero hY k k
  change ∑ m, δH k m * YchainN N k hk m k -
         ∑ m, YchainN N k hk k m * δH m k = 0 at e
  rw [Y_mul_col_k, Y_row_k_mul] at e
  have key : δH k ⟨k.val + 1, hk⟩ + δH ⟨k.val + 1, hk⟩ k = 0 :=
    mul_left_cancel₀ Complex.I_ne_zero (by linear_combination -e)
  linear_combination key

lemma adjacent_zero {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N)
    (hX : lbN N δH (XchainN N k hk) = 0) (hY : lbN N δH (YchainN N k hk) = 0) :
    δH k ⟨k.val + 1, hk⟩ = 0 ∧ δH ⟨k.val + 1, hk⟩ k = 0 := by
  have hsym  := comm_X_sym  δH k hk hX
  have hanti := comm_Y_antisym δH k hk hY
  have h1 : δH k ⟨k.val + 1, hk⟩ = 0 := by
    linear_combination (1/2 : ℂ) * (hsym + hanti)
  exact ⟨h1, hsym ▸ h1⟩

lemma comm_offdiag_entry {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) (hk : k.val + 1 < N) (hX : lbN N δH (XchainN N k hk) = 0)
    (i : Fin N) (hik : i.val < k.val)
    (hzero_ik : δH i k = 0) (hzero_ki : δH k i = 0) :
    δH i ⟨k.val + 1, hk⟩ = 0 ∧ δH ⟨k.val + 1, hk⟩ i = 0 := by
  have hi_ne_k  : i.val ≠ k.val      := Nat.ne_of_lt hik
  have hi_ne_k1 : i.val ≠ k.val + 1 := Nat.ne_of_lt (Nat.lt_succ_of_lt hik)
  constructor
  · have e := entry_zero hX i k
    change ∑ m, δH i m * XchainN N k hk m k -
           ∑ m, XchainN N k hk i m * δH m k = 0 at e
    rw [X_mul_col_k, X_row_other_mul δH k hk i k hi_ne_k hi_ne_k1, sub_zero] at e
    exact e
  · have e := entry_zero hX k i
    change ∑ m, δH k m * XchainN N k hk m i -
           ∑ m, XchainN N k hk k m * δH m i = 0 at e
    rw [X_mul_col_other δH k hk k i hi_ne_k hi_ne_k1, X_row_k_mul, zero_sub] at e
    linear_combination -e

/-! ## Schur -/

lemma schur_diagonal (N : ℕ) [NeZero N] (δH : Matrix (Fin N) (Fin N) ℂ)
    (hcommX : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (XchainN N k hk) = 0) :
    ∀ (m : ℕ) (hm : m < N),
    δH ⟨m, hm⟩ ⟨m, hm⟩ = δH ⟨0, Fin.pos'⟩ ⟨0, Fin.pos'⟩ := by
  intro m; induction m with
  | zero => intro; rfl
  | succ m ih =>
    intro hm
    have hm' : m < N := Nat.lt_of_succ_lt hm
    calc δH ⟨m + 1, hm⟩ ⟨m + 1, hm⟩
        = δH ⟨m, hm'⟩ ⟨m, hm'⟩ :=
          (comm_X_diag δH ⟨m, hm'⟩ hm (hcommX ⟨m, hm'⟩ hm)).symm
      _ = δH ⟨0, Fin.pos'⟩ ⟨0, Fin.pos'⟩ := ih hm'

private lemma herm_flip {N : ℕ} (δH : Matrix (Fin N) (Fin N) ℂ)
    (hHerm : Matrix.IsHermitian δH) (i j : Fin N) :
    δH j i = starRingEnd ℂ (δH i j) := by
  have key := congr_fun (congr_fun hHerm j) i
  simp only [Matrix.conjTranspose, Matrix.transpose_apply, Matrix.map_apply,
             starRingEnd_apply] at key
  exact key.symm

lemma schur_upper_tri (N : ℕ) [NeZero N] (δH : Matrix (Fin N) (Fin N) ℂ)
    (hHerm  : Matrix.IsHermitian δH)
    (hcommX : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (XchainN N k hk) = 0)
    (hcommY : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (YchainN N k hk) = 0) :
    ∀ (i j : Fin N), i.val < j.val → δH i j = 0 := by
  suffices h : ∀ (jv iv : ℕ) (hj : jv < N) (hi : iv < N),
      iv < jv → δH ⟨iv, hi⟩ ⟨jv, hj⟩ = 0 from
    fun i j hij => h j.val i.val j.isLt i.isLt hij
  intro jv
  induction jv using Nat.strong_induction_on with
  | _ jv ih =>
    intro iv hj hi hivj
    by_cases hbase : jv = iv + 1
    · subst hbase
      exact (adjacent_zero δH ⟨iv, hi⟩ hj
        (hcommX ⟨iv, hi⟩ hj) (hcommY ⟨iv, hi⟩ hj)).1
    · have hjv_pos : 0 < jv      := by omega
      have hprev   : jv - 1 < jv := Nat.sub_lt hjv_pos Nat.one_pos
      have hprev_N : jv - 1 < N  := Nat.lt_trans hprev hj
      have hivprev : iv < jv - 1 := by omega
      have hik0 : δH ⟨iv, hi⟩ ⟨jv - 1, hprev_N⟩ = 0 :=
        ih (jv - 1) hprev iv hprev_N hi hivprev
      have hki0 : δH ⟨jv - 1, hprev_N⟩ ⟨iv, hi⟩ = 0 := by
        rw [herm_flip δH hHerm, hik0, map_zero]
      have hkN : (⟨jv - 1, hprev_N⟩ : Fin N).val + 1 < N := by simp; omega
      have hjfin : (⟨jv, hj⟩ : Fin N) = ⟨(⟨jv-1,hprev_N⟩ : Fin N).val + 1, hkN⟩ :=
        Fin.ext (by simp; omega)
      rw [hjfin]
      exact (comm_offdiag_entry δH ⟨jv-1, hprev_N⟩ hkN
        (hcommX ⟨jv-1, hprev_N⟩ hkN) ⟨iv, hi⟩ (by simp; omega) hik0 hki0).1

theorem schur_generalN (N : ℕ) [NeZero N] (δH : Matrix (Fin N) (Fin N) ℂ)
    (hHerm  : Matrix.IsHermitian δH)
    (hcommX : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (XchainN N k hk) = 0)
    (hcommY : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (YchainN N k hk) = 0) :
    ∃ c : ℂ, δH = c • (1 : Matrix (Fin N) (Fin N) ℂ) := by
  use δH ⟨0, Fin.pos'⟩ ⟨0, Fin.pos'⟩
  ext i j
  simp only [Matrix.smul_apply]
  by_cases h : i = j
  · subst h
    simp only [Matrix.one_apply_eq, mul_one]
    simpa [Fin.eta] using schur_diagonal N δH hcommX i.val i.isLt
  · simp only [Matrix.one_apply_ne h, mul_zero, smul_zero]
    by_cases hij : i.val < j.val
    · exact schur_upper_tri N δH hHerm hcommX hcommY i j hij
    · have hji : j.val < i.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hij) (fun h' => h (Fin.ext h'.symm))
      rw [herm_flip δH hHerm,
          schur_upper_tri N δH hHerm hcommX hcommY j i hji, map_zero]

theorem fisher_null_generalN (N : ℕ) [NeZero N]
    (δH : Matrix (Fin N) (Fin N) ℂ)
    (hHerm  : Matrix.IsHermitian δH)
    (hcommX : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (XchainN N k hk) = 0)
    (hcommY : ∀ (k : Fin N) (hk : k.val + 1 < N), lbN N δH (YchainN N k hk) = 0) :
    ∃ c : ℂ, δH = c • (1 : Matrix (Fin N) (Fin N) ℂ) :=
  schur_generalN N δH hHerm hcommX hcommY

end HELIOS.GeneralN
