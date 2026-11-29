# HELIOS theory — theorem catalogue

Each entry has: **ID · Lean name (file)**, a statement, a proof sketch, its dependencies, a difficulty rating (★ easy to ★★★★ research-level), a priority (P0 = the paper needs it, P1 = strengthens the paper, P2 = stretch) and, where relevant, what the paper claims from it and which gate it supports.

**Status: every statement is `sorry`. Nothing here has been compiled or proved.** All statements were written from scratch. None is copied from another formalisation. The literature cited below is for the *mathematical background*, and no numerical values come from it.

Notation:
- model $y:\mathbb R^P\to\mathbb R^m$;
- Jacobian $J(\theta)$;
- noise precision $W\succ0$;
- Fisher matrix $I=J^\top W J$;
- $\mathrm{FRHM}(v)=\sqrt{v^\top I v}$;
- $\mathrm{dyn}(\theta,v)=\|y(\theta+v)-y(\theta)\|_W$.

Hamiltonian $H(\theta)=H_0+\sum_i\theta_i G_i$, propagator $U=e^{-itH}$, populations $p_a(t)=\langle\psi(t),\Pi_a\psi(t)\rangle$.

---

## Block A — Fisher information algebra (`FisherInfo.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| A1 | `fim_transpose` | $I^\top=I$ when $W^\top=W$ | ★ | P0 |
| A2 | `fim_quadForm` | $v^\top I v=\|Jv\|_W^2$ | ★ | P0 |
| A3 | `fim_posSemidef` | $W\succeq0\Rightarrow I\succeq0$ | ★ | P0 |
| A4 | `fim_mulVec_eq_zero_iff` | $W\succ0$: $Iv=0\iff Jv=0$ | ★★ | P0 |
| A5 | `posSemidef_quad_eq_zero_iff` | PSD $I$: $v^\top Iv=0\iff Iv=0$ | ★★ | P0 |
| A6 | `fim_reparam` | $I_{JA}=A^\top I_J A$ | ★ | P0 |
| A7 | `rank_fim_reparam` | invertible $A$ preserves rank | ★ | P1 |
| A8 / A8′ | `jac_comp`, `fimAt_comp` | chain rule: $I_{y\circ\phi}(\varphi)=D\phi^\top I_y(\phi(\varphi))D\phi$ | ★★ | P1 |
| A9 | `fim_stack` | stacked independent experiments: $I=I_1+I_2$ | ★★ | P0 |
| A10 | `posSemidef_add_mulVec_eq_zero_iff` | PSD: $\ker(I_1+I_2)=\ker I_1\cap\ker I_2$ | ★★ | P0 |

**Sketches.**
- A4: $Iv=0\Rightarrow v^\top Iv=\|Jv\|_W^2=0\Rightarrow Jv=0$, using $W\succ0$.
- A5: write $I=B^\top B$ (Mathlib's `PosSemidef.sqrt` or the spectral theorem), then $\|Bv\|^2=0$.
- A10: apply A5 to both summands, since $v^\top(I_1+I_2)v=0$ forces each term to be zero.

**Paper use:**
- the atlas's definition of "unidentifiable direction" as $\ker I$ (A4, A5);
- invariance of the atlas under change of units (A6, A7);
- combining experiments (A9, A10).

---

## Block B — the metric FRHM (`Metric.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| B1 | `frhm_nonneg` | $\mathrm{FRHM}\ge0$ (**proved**) | ★ | — |
| B2 | `frhm_smul` | $\mathrm{FRHM}(cv)=\lvert c\rvert\,\mathrm{FRHM}(v)$ | ★ | P0 |
| B3 | `frhm_add_le` | triangle inequality (seminorm), PSD $I$ | ★★ | P0 |
| B4 | `frhm_eq_zero_iff` | $\mathrm{FRHM}(v)=0\iff Iv=0$ | ★ | P0 |
| B5 / B5′ | `frhm_reparam`, `frhm_fim` | coordinate invariance; $\mathrm{FRHM}=\|Jv\|_W$ | ★ | P0 |
| B6 | `dyn_div_tendsto_frhm` | $\mathrm{dyn}(\theta,\varepsilon v)/\varepsilon\to\mathrm{FRHM}(v)$ as $\varepsilon\downarrow0$ | ★★ | **P0 (headline)** |
| B7 | `ranking_agreement` | finite family, distinct FRHM values $\Rightarrow\exists\varepsilon_0$ such that the dyn ranking equals the FRHM ranking for $\varepsilon<\varepsilon_0$ | ★★★ | **P0 (G5 gate)** |
| B8 | `dyn_frhm_uniform` | the B6 convergence is uniform on the unit sphere | ★★★ | P1 |
| B9 | `dyn_sub_frhm_le` | $\lvert\mathrm{dyn}-\mathrm{FRHM}\rvert\le C\frac L2\|h\|^2$ (Lipschitz $Dy$) | ★★★ | **P0** |
| B10 | `gaussKL`, `frhm_sq_eq_two_kl_linear` | for linear-Gaussian models, $\mathrm{FRHM}^2=2\,\mathrm{KL}$ | ★ | P1 |

**Sketches.**
- B3: write $I=B^\top B$, so that $\mathrm{FRHM}(v)=\|Bv\|_2$, and use Minkowski.
- B6: Fréchet differentiability gives $y(\theta+\varepsilon v)-y(\theta)=\varepsilon Jv+o(\varepsilon)$; $\|\cdot\|_W$ is continuous, so the ratio tends to $\|Jv\|_W$ = B5′.
- B7: take $\delta=\min$ gap between FRHM values. B8 gives $\varepsilon_0$ with error $<\delta/2$ for all members simultaneously, after normalising $\|v\|$, or use finiteness directly.
- B9: the mean-value/Taylor bound $\|y(\theta+h)-y(\theta)-Jh\|\le\frac L2\|h\|^2$ (Mathlib: `image_sub_le_mul_sub_of_deriv_le`-type lemmas, or integrate `HasFDerivAt` along the segment). Then the reverse triangle inequality for $\|\cdot\|_W$ and $\|r\|_W\le C\|r\|$.

**Paper claim:** "FRHM is the local (first-order) Fisher–Rao length of a parameter perturbation; its ranking of perturbations agrees with the true dynamical response inside an explicit radius (B9 + D5)." Prior art to cite: the Fisher–Rao / Mahalanobis metric, and Transtrum–Machta–Sethna's information geometry of sloppy models (Phys. Rev. E 83, 036701, 2011). The novelty is the certified radius for vibronic dynamics, not the metric itself.

---

## Block C — symmetries and structural nulls (`Symmetry.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| C1 | `pop_energy_shift` | $H(\theta')=H(\theta)+c\mathbb 1\Rightarrow p(\theta')=p(\theta)$ | ★★ | P0 |
| C1′ | `energy_shift_globalNull` | the direction generating $c\mathbb 1$ is a global null direction | ★★ | P0 |
| C2 | `pop_unitary_invariance` | unitary $S$ with $SH(\theta')S^\dagger=H(\theta)$, $[S,\Pi_a]=0$, $S\psi_0=e^{i\alpha}\psi_0$ $\Rightarrow$ equal populations | ★★ | P0 |
| C3 | `sigmaZ_conj_sigmaX` | $(1\otimes\sigma_z)(A\otimes\sigma_x)(1\otimes\sigma_z)^\dagger=-(A\otimes\sigma_x)$ | ★ | P0 |
| C4 | `parity_pop_even` | $SG_iS^\dagger=-G_i$, the other generators even, $S$-symmetric state and projectors $\Rightarrow p(\theta_i)=p(-\theta_i)$ | ★★ | **P0** |
| C4′ | `parity_fisher_row_zero` | hence $I(\theta)e_i=0$ at $\theta_i=0$ | ★★ | **P0** |
| C5 | `lvc_parity_classification` | for $S=R\otimes\sigma_z$: $q_c\otimes\sigma_x$, $q_t\otimes D$, $h_v\otimes1$ are even; $q_c^2\otimes\sigma_x$ is odd | ★★ | **P0** |
| C6 | `pop_indep_of_decoupled_block` | populations independent of parameters acting only on a block unreachable from $\psi_0$ | ★★★ | P1 |

**Sketches.**
- C1: $e^{-it(H+c)}=e^{-itc}e^{-itH}$ (`Matrix.exp_add_of_commute`), and the phase cancels in $\langle\psi,\Pi\psi\rangle$.
- C2: $e^{-itSHS^\dagger}=Se^{-itH}S^\dagger$ (conjugation commutes with exp).
- C4: apply C2 with $\theta'=\theta$ with $\theta_i$ negated.
- C4′: an even function has zero derivative at 0, so the Jacobian column $Je_i=0$, and then A4.
- C5: $R$ is the reflection $q_c\mapsto-q_c$ on the coupling-mode grid, so $Rq_cR=-q_c$ and $Rq_c^2R=q_c^2$. Combine with C3 and $\sigma_z D\sigma_z=D$ for diagonal $D$.

**Paper claim (mechanism for the γ result):** at $\gamma^*=0$, a quadratic interstate coupling $\gamma\,q_c^2\sigma_x$ is *exactly* invisible to any population experiment with an $S$-even initial state. This is a theorem, not a numerical accident. **This replaces the over-claimed statement in `frhm_LEAN`.** The existing Schur/commutant results there correspond to C1 (global energy shift) only.

---

## Block D — dynamics (`Dynamics.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| D1 | `vanLoan_block_exp` | the off-diagonal block of $\exp\begin{psmallmatrix}A&B\\0&A\end{psmallmatrix}$ is the Fréchet derivative of $\exp$ at $A$ in direction $B$ | ★★★ | P1 |
| D2 | `hasDerivAt_prop` | Duhamel: $\partial_iU(t)=-i\int_0^tU(t-\tau)G_iU(\tau)\,d\tau$ | ★★★ | P0 |
| D3 | `hasDerivAt_pop` | $\partial_ip_a=2\,\mathrm{Re}\langle\psi,\Pi_a\,\partial_i\psi\rangle$ | ★★ | P0 |
| D4 | `abs_dpop_le` | $\lvert\partial_ip_a(t)\rvert\le2\lvert t\rvert\,\|G_i\|$ | ★★ | P0 |
| D4′ | `fim_diag_le` | $I_{ii}\le\frac4{\sigma^2}N\sum_kt_k^2\|G_i\|^2$ | ★★ | P0 |
| D5 | `abs_d2pop_le` | $\lvert\partial_i\partial_jp_a\rvert\le4t^2\|G_i\|\|G_j\|$ | ★★★ | P0 |
| D6 | `analytic_dpop` | $t\mapsto\partial_ip_a(t)$ is real-analytic | ★★★ | P1 |
| D6′ | `null_on_window_imp_null_everywhere` | null on an open window $\Rightarrow$ null for all $t$ | ★★★ | P1 |
| D7 | `allTime_null_iff_moments` | all-time null $\iff\partial_ic_k=0$ for $k<4n^2$ | ★★★★ | **P1 (headline theory)** |

**Sketches.**
- D2: with $V(t)=U_\theta(t)^{-1}U_{\theta+se_i}(t)$, differentiate in $t$, or use D1 with $A=-itH$, $B=-itG_i$ and the integral form of Van Loan (Van Loan, IEEE Trans. Autom. Control 23 (1978) 395–404).
- D4: $\|\partial_iU\|\le\int_0^{|t|}\|G_i\|=|t|\|G_i\|$, so $|\partial_ip|\le2\|\Pi\|\|\psi\|\|\partial_i\psi\|\le2|t|\|G_i\|$.
- D5: differentiate Duhamel once more, which gives two nested integrals bounded by $t^2/2$ each, plus the product-rule terms; the total is $\le4t^2$.
- D6: entries of $e^{-itH}$ are entire in $t$; so are their parameter derivatives (D2 is an integral of entire functions); populations are real parts of polynomials in them. Then use the identity theorem `AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq`.
- D7: $p_a(t)=\sum_kc_kt^k/k!$ with $c_k=\mathrm{Re}\langle\psi_0,(i\,\mathrm{ad}_H)^k\Pi_a\psi_0\rangle$. $\partial_ip_a\equiv0\iff\partial_ic_k=0\ \forall k$, by analyticity. The sequence $\partial_ic_k$ is a fixed linear functional applied to $\mathrm{ad}_{\hat H}^k$ for the $2n\times2n$ block matrix $\hat H=\begin{psmallmatrix}H&G_i\\0&H\end{psmallmatrix}$. Cayley–Hamilton for $\mathrm{ad}_{\hat H}$ (dimension $(2n)^2=4n^2$) makes the sequence satisfy a linear recurrence of that order. So vanishing of the first $4n^2$ terms forces all of them to vanish. *The constant needs checking.* Context: the Krylov-type identifiability criteria of Burgarth & Yuasa (PRL 108, 080502, 2012) and Zhang & Sarovar (PRL 113, 080401, 2014).

**Paper claims:**
- D4′ gives a molecule-independent ceiling on information per parameter (this explains the window dependence seen in the runs);
- D5 + B9 give the certified ranking radius;
- D7 turns the identifiability atlas into a finite symbolic check.

---

## Block E — optimisation (`Optimization.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| E1 | `fderiv_lsLoss` | $\nabla L=J^\top Wr$ | ★★ | P0 |
| E1′ | `gaussNewton_eq_fim` | Gauss–Newton matrix = $I$ (`rfl`) | ★ | P0 |
| E2 | `lsGrad_dot_null` | $\langle\nabla L,v\rangle=0$ for $v\in\ker J$ | ★ | P0 |
| E3 | `gd_conserves_null` | GD keeps $\langle\theta_k,v\rangle$ constant for a global null $v$ | ★★ | **P0** |
| E4 | `lm_conserves_null` | so do LM / damped natural gradient | ★★★ | **P0** |
| E5 | `adam_moves_along_null` | Adam's first step changes $\langle\theta,v\rangle$ (explicit 2-parameter counterexample) | ★ | **P0** |
| E6 | `natGrad_reparam` | undamped NG is invariant under $\theta=A\varphi$ | ★★ | P1 |
| E7 | `fisherReg_invariant_null` | a Fisher-quadratic regulariser stays flat along $v$ | ★★ | P1 |
| E8 | `GaussNewtonLocalQuadratic` (Prop) | local quadratic convergence when $I(\theta^*)$ is nonsingular | ★★★ | P2 |

**Sketches.**
- E3: induction. The step is $-\eta\nabla L$, and E2 gives $\langle\nabla L,v\rangle=0$.
- E4: $v\in\ker J$, so $Iv=0$ and $(I+\mu)v=\mu v$, hence $(I+\mu)^{-1}v=v/\mu$. Symmetry gives $\langle(I+\mu)^{-1}g,v\rangle=\langle g,v\rangle/\mu=0$.
- E5: $g=(r,-2r)$ and $\Delta\propto(\tfrac{r}{|r|+\varepsilon},\tfrac{-2r}{2|r|+\varepsilon})$. Then $\langle\Delta,(2,1)\rangle\propto r\left(\tfrac{2}{|r|+\varepsilon}-\tfrac{2}{2|r|+\varepsilon}\right)\neq0$ because $|r|>0$. Plain field arithmetic.
- E6: $(A^\top IA)^{-1}=A^{-1}I^{-1}A^{-\top}$.
- E7: the loss is constant along $v$ (global null), and $I_0v=0$ (A4), so the quadratic form is unchanged.
- E8 is standard (Nocedal & Wright, *Numerical Optimization*, Gauss–Newton convergence theorem).

**Paper claims:**
- GD/LM/NG "never learn" global-null coordinates; they keep their initial value, so reporting them as recovered is meaningless;
- Adam drifts along them, which predicts an ablation result (null-coordinate drift per optimiser) testable in Phase 3;
- FRHM regularisation cannot rescue identifiability; only new data can (Block F).

---

## Block F — experiment design (`Design.lean`)

| ID | Lean | Statement | Diff | Pri |
|---|---|---|---|---|
| F1 | `fim_le_add` | $I_1\preceq I_1+I_2$ | ★ | P0 |
| F2 | `inv_add_le_inv` | $(I_1+I_2)^{-1}\preceq I_1^{-1}$ (CRB never increases) | ★★★ | P0 |
| F3 | `resolves_null_iff` | for $v\in\ker I_1$: $v\notin\ker(I_1+I_2)\iff I_2v\ne0$ | ★★ | **P0** |
| F4 | `dsInfo_mono` | the Schur complement (Ds-information) is Loewner-monotone | ★★★ | P1 |
| F5 | `symmetric_experiment_cannot_resolve` | two $S$-symmetric experiments cannot resolve an $S$-odd parameter at 0 | ★★ | **P0** |
| F6 | `crb_ratio_scale_invariant` | the CRB improvement ratio is unit-free | ★★ | P1 |

**Sketches.**
- F2: operator monotonicity of inversion, via $I_1^{-1/2}(\cdot)I_1^{-1/2}$ congruence, which reduces to $(1+X)^{-1}\preceq1$ for $X\succeq0$. Check Mathlib for `Matrix.PosDef.inv` and Loewner-order lemmas first.
- F3: A10.
- F4: the variational characterisation $v^\top(A-BD^{-1}B^\top)v=\min_w\,(v,w)^\top M(v,w)$.
- F5: C4′ for each experiment, then add the two.
- F6: $(DID)^{-1}=D^{-1}I^{-1}D^{-1}$, so diagonal entries scale by $d_i^{-2}$, which cancels in the ratio.

**Paper claim (predict → prescribe → confirm):**
- the atlas *predicts* $\ker I$;
- F3 says exactly which added experiments *resolve* it;
- F5 says the prescription *must* break the symmetry (e.g. a displaced or mixed-parity initial wavepacket, or a parity-resolving observable);
- the numerical *confirm* step then checks the predicted CRB gain (F2/F6).

---

## Block G — conjectures (`Conjectures.lean`, stated as `Prop`s)

| ID | Name | Content | Expected |
|---|---|---|---|
| G1 | `G1_symmetryBreakingSuffices` | if some moment derivative is nonzero, the zero times are finite on bounded intervals (follows from D6+D7); the open part is a checkable condition on $\psi_0$'s parity decomposition guaranteeing that | formal part true; open part research |
| G2 | `G2_quadraticOnset` | $I_{ii}(\theta+se_i)=cs^2+O(s^4)$ at a parity null | likely true (evenness of $p$ in $s$ makes $\partial_ip$ odd, so $(\partial_ip)^2$ is even with zero constant term) |
| G3 | `G3_certifiedRadius` | explicit ranking radius from B9+D5: the prover writes the statement | true; the constant is the result |
| G4 | `G4_rankSaturation` | rank of $I$ over nested windows saturates at a finite $T^*(n)$ | true for generic time grids; needs a careful statement |
| G5 | `G5_commonModeKappaIdentifiable` | a common $\kappa$ shift is identifiable (**refutes draft hypothesis H2.2**) | likely true: displacement moves the dynamics relative to the fixed $\psi_0$ |
| G6 | `G6_LMConvergesToFiber` | LM converges quadratically to the solution manifold under a local error bound (Yamashita & Fukushima, 2001) and keeps null coordinates (E4) | true; formalising it is hard |

G3–G6 are `def … : Prop := sorry` placeholders. Writing the precise statement is the first task for each.

---

## Dependency graph (prove in this order)

```
Setup ─► A1–A10 ─► B2–B5 ─► B6 ─► B8 ─► B7
                     │           └─► B9 ◄── D5
                     ├─► E1–E7
                     └─► F1–F4, F6
Quantum ─► C1–C3, C5 ─► C4 ─► C4′ ─► F5
         └─► D2 (via D1) ─► D3 ─► D4, D4′, D5 ─► D6 ─► D6′ ─► D7 ─► G1, G4
```

## Claim ↔ gate map (for the paper)

| Paper claim | Theorems | Empirical gate / experiment |
|---|---|---|
| FRHM is a local metric, with certified ranking | B6, B7, B9, D5 | G5 (ρ → 1 as ε → 0) |
| Atlas nulls = ker I, coordinate-free | A4–A7, B4, B5 | Phase 2 atlas |
| Energy-shift / gauge nulls | C1, C2 | Phase 2 expected nulls |
| γ invisible at γ*=0 by parity | C3–C5 | Phase 2 γ row; G4 run |
| Optimiser behaviour on nulls | E3–E5, E7 | Phase 3 optimiser ablation |
| Prescribed experiments resolve nulls iff symmetry-breaking | F3, F5, G1 | Phase 4 predict → prescribe → confirm |
| Information ceiling vs window | D4′, G4 | window-length ablation |
