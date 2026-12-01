# Correctness gate — pre-registration

This file fixes every acceptance criterion **before** the code that scores it
exists. A bar is never moved after a number is seen. If a bar turns out to
be badly chosen, that is recorded as a finding in `GATE_REPORT.md`, and the
verdict obtained under the original bar stands.

Path mapping: the brief's `gate/` is `benchmark/` here, and `tests/gate/` is
`benchmark/tests/gate/`.

Registration history (each entry is a separate git commit):

| Rev | Date | Content |
|---|---|---|
| R1 | 2026-11-20 | Global rules, G1, G4, G5, G6, G7. G2/G3 placeholders only. |
| R1a | 2026-11-22 | Rule 0.3′ (error of the reference setting) for everything scored after R1; G4.0 convergence bars on populations **and** on the Jacobian J. Nothing scored under R1 is re-scored. |
| R2 | 2026-11-23 | G2 registered (model, initial state, observables, tolerances with justification, convergence ladders). |
| R2a | 2026-11-23 | G2: split-operator box enlarged (user-approved, justified from post-ISC excess energy; edge bar unchanged); diagnostics D1–D3 pre-registered. R2 verdict BLOCKED stays on record. |
| R3 | 2026-11-23 | G3 registered on two published models (Worth 1996 4-mode, MCTDH; Schneider & Domcke 1988 3-mode, exact): targets, tolerances with justification, ladders, SO boxes from a stated rule, verdict. Model for G4–G6 fixed (G3b). |
| R3a | 2026-11-23 | G3b split-operator box: tail margin 3 → 5 (user-approved; edge bar, tolerances, models, targets and scoring unchanged). R3 G3b verdict BLOCKED stays on record. The proposed standing box rule is held pending the user (it gives smaller boxes than R3's). |
| R3b | 2026-11-24 | STANDING rules for all future gates and models (user-approved): rule 0.7, the split-operator box from the lower adiabatic surface at E0 + 0.5 eV plus a 5-width tail margin, verified to contain every box that held (G2 R2a, G3a R3, G3b R3a); rule 0.8, the helios environment, recorded in every manifest and enforced by scorers and the test suite. Nothing already scored is re-scored. |
| R4 | 2026-11-24 | G4 set-up: the pyrazine model becomes G3a (user instruction; it replaces R3's G3b choice before any G4 run), plus the SO2 singlet subset. Fixed: θ (9 and 14 parameters), windows, ladders, TL and FD definitions, and the "best step" and "plateau" definitions. Independent integrators: the split-operator on the R3b box for SO2, and sparse expm_multiply for G3a, whose split-operator grid does not fit. G5 and G6 are not set up. |
| R5 | 2026-11-29 | G5 set-up, written before any G5 run (user instruction): model G4P, I(θ*) = G4's I_s_ref (sha256 fixed), D_dyn by expm_multiply at L3, the 1,600 directions generated and hashed, bootstrap seed, Stage A (scored, local) / Stage B (descriptive, GPU), Table 1 rerun deferred, precision and Chebyshev spot-check BLOCK rules, execution, and the pre-registered validation of a JAX GPU Chebyshev port. Changes no G5 bar. |
| R5a | 2026-11-30 | G5 addendum (user instruction): execution on PARAM Rudra with the Chebyshev propagator as registered; parity STOP rule; precision floor; expm spot-check. Later notes: account iiser_kolkata (approved 2026-12-01), exclusive-node layout after the site job-end cleanup. No bar changed. |
| R6 | 2026-12-01 | **Post-result** G4 amendment: the R4 near-null absolute bar is below FP64 resolution for the split-operator FD; criterion for columns null by structure (code assertion, TL exactly 0, FD residue ∝ 1/h); separate re-score into `manifest/g4_amended.json`. `manifest/g4.json` (BLOCKED) stays. |
| R7 | 2026-12-01 | G6 set-up, before any G6 run: model G4P + γQ_10a²σ_x (γ* = 0, explicit 10-parameter list), generator check (current code, old bytecode, published models), cases (a)–(e2), TL and FD-sweep methods, the operational exact-zero rule, predictions including (e2) = zero, quantification, onset, basis check, parity STOP rule, verdict. Changes no R1 bar. |
| Close | 2026-12-01 | **Phase 1 closed (no registration change).** Scored: G4 R6 amended PASS (`manifest/g4_amended.json`; R4 BLOCKED stays in `manifest/g4.json`), G5 PASS (`manifest/g5.json`), G6 PASS with 7/7 case predictions confirmed (`manifest/g6.json`); G6 onset (descriptive) not ∝ γ*² over the registered four γ*. Two scorer fixes after first run, recorded in commits cb27ea8 and ce77654, neither changing a bar or rule: G4 amended scorer reads the fetched npz locally (sha256 recorded); G6 display ratio undefined when ∂y/∂λ ≡ 0 (case e1). Final table and conclusion in GATE_REPORT.md. |

---

## 0. Global rules

0.1 **Units.** Energies are in eV, time in fs, Q in dimensionless
mass-frequency-scaled normal coordinates (Q = (a + a†)/√2). ħ is computed in
code from the exact 2019-SI constants h = 6.62607015e-34 J s and
e = 1.602176634e-19 C: ħ = h/(2π e) eV s. A unit test asserts
ħ = 0.6582119569 eV fs to 1e-9 relative.

0.2 **Hamiltonian convention** (the reference implementation's only one):

    H = Σ_j ω_j (a_j† a_j + 1/2) ⊗ 1_el  +  W(Q)
    W(Q) = W0 + Σ_j W1[j] Q_j + Σ_{j,k} W2[j,k] Q_j Q_k

W0, W1[j] and W2[j,k] = W2[k,j] are Hermitian N×N electronic matrices. The
double sum over (j,k) runs over all ordered pairs. Any literature convention
(for example a factor 1/2 in front of quadratic terms) is converted to this
form in the model-definition file, with the conversion written out next to
the citation.

0.3 **Convergence error bar.** For any reported quantity X, the convergence
error bar is |X(largest basis) − X(next-largest basis)|, maximised over the
reported time window, and taken separately for the basis and the time-grid
or integrator tolerance (whichever applies). Convergence counts as
**demonstrated** only if this error bar is ≤ 1/3 of the tolerance against
which X is scored. If it is not, the verdict is BLOCKED (not PASS, not FAIL).

0.3′ **Error of the reference setting (R1a, 2026-11-22).** Applies to every
quantity scored after the R1a commit (G2–G6 and any later model). It
replaces 0.3's definition of the error bar for those quantities. It does
**not** re-score anything scored under R1: the G1.2c FAIL stands.

R1's 0.3 measured the gap between the two largest settings, which is the
error of the *smaller* one. G1.2c showed this is the wrong object. The error
bar now estimates the error of the setting whose number is actually reported
(the reference setting s_ref):

* (i) **Strictly larger setting.** E_big = max over the scored window of
  |X(s_ref) − X(s_big)|, where s_big is strictly larger in every
  discretisation dimension that applies:
  * Fock basis: n_big,j ≥ max(⌈1.25 n_ref,j⌉, n_ref,j + 4) for every mode j;
  * grid: ≥ 1.25× points and ≥ the same box;
  * time step: Δt_ref / 2;
  * MCTDH: ≥ 1.25× SPFs per mode and ≥ 1.25× primitive points.

  The reported value is X(s_ref), never X(s_big).
* (ii) **Independent integrator.** E_ind = max over the window of
  |X(s_ref) − X_ind|. X_ind comes from a method that shares no
  Hamiltonian-assembly or propagation code with s_ref: the split-operator in
  `helios_ref/grid_so.py`, itself converged by (i) in grid and Δt. If that
  method does not fit in memory (14 GB RAM on this machine; budget 8 GB per
  job), another independent method must be used, for example Quantics
  MCTDH. The method is named, and the reason it was used is stated.
* (iii) **Error bar.** The error bar is max(E_big, E_ind). Convergence is
  demonstrated only if it is ≤ tol/3, where tol is the tolerance X is scored
  against.
  * If the error bar is larger than tol/3, the verdict is BLOCKED.
  * If s_big does not fit, or no independent integrator is available, the
    verdict is BLOCKED.

  Neither case may be scored PASS or FAIL.

0.4 **Provenance labels** used in every report: (a) proven or exactly
verified, (b) numerically validated within a stated tolerance, (c) conjectured
or not yet tested. Literature numbers carry DOI + table/figure/page.
Synthetic test-model numbers are flagged `SYNTHETIC`.

0.5 **No tuning.** No model parameter, basis definition, population
convention or time window is changed after seeing a score in order to change
the score.

0.6 Every reported number is regenerated from `benchmark/manifest/*.json`,
written by a script. `pytest benchmark/tests` must pass in full before any
gate is declared PASS.

0.7 **Standing split-operator box rule (R3b, 2026-11-24, user-approved).**
Applies to every split-operator run registered after R3b, for every gate and
model. It needs no per-gate approval. Code: `scripts/box_rule_r3b.py`, which
uses the model and the initial state only, never a propagation result.

* **(a) Accessible region.** Per mode j, take the classically accessible
  region on the **lower adiabatic surface** at the initial-state energy
  + 0.5 eV:
  - V_low(Q) is the lowest eigenvalue of W(Q) + Σ_k ω_k Q_k²/2.
  - E0 = ⟨ψ0|H|ψ0⟩. For |n⟩|0…0⟩ this is W0[n,n] + Σω/2 (+ Σ_k W2[k,k,n,n]/2).
  - A_j = {Q_j : min over the other modes of V_low ≤ E0 + 0.5 eV}. Every
    well is included (the union).
  - Numerically: Q_j is scanned on a 0.05 grid over [−40, 40]. At each Q_j,
    V_low is minimised over the other modes, starting from every state's
    diabatic minimum −κ/ω, from the origin, and from the neighbouring
    solution. The two edges are then found by root-finding (xtol 1e-6). A
    region that reaches the scan edge is an error.
* **(b) Tail margin.** Add 5 initial-wavepacket widths to the region in (a):
  box_j = [⌊min A_j − 5⌋, ⌈max A_j + 5⌉]. The width is 1 in Q, from the
  ground-state amplitude e^(−Q²/2), as in R3 and R3a.
* **Grid spacing.** The user's rule fixes the box. Spacing is carried over
  from R3's form, with the same energy and margin, so that the momentum range
  matches:
  - p_j = √(2 (E0 + 0.5 − V_min)/ω_j), where V_min is the global minimum of
    V_low.
  - n_j ≥ L_j (p_j + 5)/π, rounded up to an even 2^a 3^b 5^c.
  - Check grid: n_big,j ≥ 1.25 n_j, rounded the same way (rule 0.3′(i)).
* **Validity.** The edge-norm bar stays 1e-6 (outer 4 points per axis, every
  output time). If a run still leaks past it, the verdict is **BLOCKED** and
  it is reported to the user. There is no automatic enlargement.
* **Memory.** The memory clause of 0.3′(ii) and (iii) is unchanged. A run
  that does not fit in the free RAM at launch is not started. Leaner code is
  allowed only if its arithmetic is equal, shown by a pytest.

**Verification (R3b against the boxes that held).** Numbers from
`manifest/box_rule_R3b.json`. Edge norms are the largest over each run.

| Model (held box) | Initial state | E0 → E_cap (eV) | V_min | Mode | A_j | R3b box | Held box | Contains? |
|---|---|---|---|---|---|---|---|---|
| G2 SO2 (R2a) | ¹B1 | 4.4182 → 4.9182 | −0.0047 | 7 | [−12.10, 12.65] | [−18, 18] | [−14, 14) | yes |
| | | | | 8 | [−8.08, 8.43] | [−14, 14] | [−12, 10) | yes |
| | | | | 9 | [−8.61, 8.61] | [−14, 14] | [−10, 10) | yes |
| G3a (R3) | S2 | 0.6875 → 1.1875 | −0.6142 | ν10a | [−7.67, 7.67] | [−13, 13] | [−11, 11) | yes |
| | | | | ν6a | [−6.78, 8.28] | [−12, 14] | [−11, 11) | yes |
| | | | | ν1 | [−5.75, 4.95] | [−11, 10] | [−10, 8) | yes |
| | | | | ν9a | [−5.81, 3.78] | [−11, 9] | [−9, 7) | yes |
| G3b (R3a) | S2 | 4.999 → 5.499 | 3.8601 | ν10a | [−7.22, 7.22] | [−13, 13] | [−12, 12) | yes |
| | | | | ν1 | [−5.39, 6.13] | [−11, 12] | [−10, 12) | yes |
| | | | | ν6a | [−7.38, 8.07] | [−13, 14] | [−13, 12) | yes |

The held runs had edge norms of 3.0e-10 and 5.8e-10 (G2 R2a), 8.5e-11 and
5.1e-12 (G3a), and 6.2e-14 and 3.3e-15 (G3b R3a). In every model and every
mode, the R3b box **contains** the box that held. None is reproduced
exactly: R3b is wider on at least one end of every mode.

**Why R3b is wider than the held boxes.**
* For G2, the lower adiabatic surface is the S0 (¹A1) surface. Its minimum
  lies 4.4 eV below E0, so R3b covers a region the S0 surface makes
  accessible. The paper reports no S0 population.
* For G3, the extra width comes from the +0.5 eV and the margin of 5 rather
  than 3.

**Consequences, stated before any R3b run.** Memory is estimated from the
measured bytes per grid point of the held runs (G2 lean path: 4.3–4.4 kB;
G3a low-memory path: 159–183 B; G3b lean path: 400–450 B).

| Model | R3b X_ind grid | Memory | R3b check grid | Memory |
|---|---|---|---|---|
| G2 SO2 (13 states) | 200×120×120 = 2.9 M | ~12.7 GB | 250×150×150 = 5.6 M | ~25 GB |
| G3a | 96×100×72×64 = 44.2 M | ~8.1 GB | 120×128×90×80 = 110.6 M | ~20 GB |
| G3b | 90×80×108 = 0.78 M | ~0.35 GB | 120×100×144 = 1.7 M | ~0.7 GB |

* Under R3b, a split-operator run of the 13-state SO2 model, or a converged
  split-operator pair for G3a, does **not** fit the 8 GB per-job budget.
* For such a model, 0.3′(ii) applies: another independent method must be
  used, named, with the reason stated, or the quantity is BLOCKED under
  0.3′(iii).
* Nothing already scored is re-run or re-scored. G2 (R2a), G3a (R3) and
  G3b (R3a) keep their registered boxes. The G3b R3a check rerun under 0.8
  below uses the R3a grid unchanged.

0.8 **Environment (R3b, 2026-11-24, user-approved).**
* **The env.** Every gate run and every test uses the helios conda env:
  `/home/wordson22/miniconda3/envs/helios/bin/python`, with Python 3.11.15,
  numpy 1.26.4 and scipy 1.17.1. The base `python3` (Python 3.13.11, numpy
  2.4.6) is not used.
* **Enforcement** is in `helios_ref/provenance.py`:
  - every run script and scorer calls `require_helios()` and refuses to run
    in another env;
  - `tests/conftest.py` stops the suite outside helios.
* **Manifest record.** Every manifest written from R3b on records:
  - `env`: sys.executable, sys.prefix, and the Python, numpy and scipy
    versions;
  - `git_commit`;
  - `git_worktree_clean`, whether tracked files matched HEAD.
* **Scorer refusal.** Scorers load manifests only through `load_manifest`.
  It refuses a manifest that lacks the env record or the commit, and one
  made under a different env. Pytest covers both refusals
  (`tests/gate/test_provenance.py`).
* **Runs before R3b have unrecorded env provenance.** Their manifests are
  frozen by sha256 in `manifest/pre_R3b_env_unrecorded.json` (32 files).
  They are accepted only with exactly those bytes, and are labelled
  "env provenance unrecorded (pre-R3b)" in the report.
  - The exception is `g3_G3b_R3a_so_check_base_py313.json`. Its env is
    known: base Python 3.13.11 / numpy 2.4.6. It is the G3b R3a check run,
    relaunched outside helios after the 2026-11-24 reboot. It is kept for
    comparison and is not scored.
* **G3b R3a check rerun.** The G3b R3a check run is rerun under helios, with
  registration R3a unchanged (grid 90×90×120, Δt = 0.025 fs, box R3a). The
  G3 score uses the helios run. The report gives its difference from the
  base-Python run: |ΔX|, and max |ΔP| over all states and output times.

---

## Synthetic test models (SYNTHETIC — not literature, chosen before running)

All are 2 electronic states (index 0 = "S1", index 1 = "S2") with initial
state |S2⟩ ⊗ |0…0⟩ unless stated otherwise.

* **M1 (freeze reproduction).** One mode with ω = 0.116370886464 eV (the
  ν10a value hard-coded in the old `core/wavepacket3d.py` /
  `core/hamiltonian.py`). E = (0, 0.2) eV, κ = (0, 0), λ = 0.1 eV, γ = 0.
  This is representable in the old 8-parameter pyrazine θ as
  θ = [0, 0.2, 0, 0, 0, 0, 0.1, 0], so the old code and the reference can be
  run on literally the same H.
* **M2 (1-mode LVC).** ω = 0.1 eV, E = (0, 0.2) eV, κ = (−0.1, +0.1) eV,
  λ = 0.1 eV.
* **M3 (3-mode LVC).** ω = (0.08, 0.13, 0.11) eV, E = (0, 0.4) eV,
  κ_S1 = (−0.05, 0.05, 0), κ_S2 = (0.10, −0.10, 0) eV, λ = (0, 0, 0.15) eV on
  mode 3.
* **M0 (λ = 0 control).** M2 with λ = 0.
* **MR (constant-coupling Rabi).** M2 with κ = λ = 0 and a constant coupling
  W0[0,1] = W0[1,0] = Δ = 0.05 eV.
* **MW (ω → 0 limit).** M1 with ω = 0 exactly.

Windows: T = 200 fs for M1, M2, M0, MR and MW; T = 100 fs for M3. Output
grid Δt_out = 0.5 fs.

---

## G1 — Frozen populations

PASS requires **all** of G1.1–G1.7.

* **G1.1 Root cause.** Written up with file:line evidence (bytecode line
  numbers where the source is lost). The mechanism must be **reproduced**:
  running the old code path on M1 at its default arguments gives
  max_t |P_n(t) − P_n(0)| ≤ 1e-12, while the reference propagator on the same
  M1 gives max_t P_S1(t) ≥ 0.01 over 0–200 fs. If the generating script is
  lost, the write-up states this, and labels the attribution (b) (numerically
  reproduced), not (a).
* **G1.2 Reference propagator convergence.** Fock product basis, exact
  propagation (dense eigendecomposition where it fits; otherwise
  `expm_multiply`, cross-checked against eigendecomposition on a size where
  both fit, with agreement ≤ 1e-10). Basis-size convergence tables are
  reported for M2 (n ∈ {8, 16, 24, 32, 48, 64}) and M3 (n per mode ∈
  {6, 10, 14, 18, 22, 26}). Convergence criterion: the two largest sizes
  agree to max_t |ΔP| ≤ 1e-8 (M2) and ≤ 1e-6 (M3).
* **G1.3 Independent integrator.** A fresh split-operator FFT propagator on a
  uniform position grid (Strang splitting; it shares no Hamiltonian-assembly
  code with the Fock reference), converged in grid size and Δt by the rule
  in 0.3. Bars against the converged reference: max_t |ΔP_n(t)| ≤ 1e-5 on M2,
  and ≤ 1e-4 on M3.
* **G1.4 λ = 0 ⇒ no transfer.** On M0: max_t |P_n(t) − P_n(0)| ≤ 1e-12.
* **G1.5 Rabi limits.**
  (i) MR against the closed form
  P_S1(t) = (4Δ²/(ε² + 4Δ²)) sin²(√(ε² + 4Δ²) t / (2ħ)), with ε = E2 − E1:
  max error ≤ 1e-10.
  (ii) MW (ω = 0): P_S1(t) against the ground-state-Gaussian average of the
  fixed-Q Rabi formula, ∫ |χ0(Q)|² P_Rabi(Q, t) dQ, evaluated by adaptive
  quadrature to 1e-12: max error ≤ 1e-6 at the largest basis.
* **G1.6 Structural checks** on M2 and M3: ‖H − H†‖_max ≤ 1e-14 (exact
  symmetry expected); |‖ψ(t)‖² − 1| ≤ 1e-10 at all t; time reversal
  ‖U(−T) U(T) ψ0 − ψ0‖₂ ≤ 1e-10; and for real H with real ψ0,
  max_t |P(t) − P(−t)| ≤ 1e-12.
* **G1.7 Regression test** in `benchmark/tests/gate/`: M1 and M2 must show
  max_t P_S1 ≥ 0.01; a freeze detector fails any trajectory with
  max_t |P(t) − P(0)| < 1e-10 when λ ≠ 0; and the whole suite passes.

---

## G2 — SO2 vs Plasser et al. PCCP 2019 — registered R2 (2026-11-23)

The R1 placeholder fixed three things: the paper's own quantities, tolerances
from its stated precision or else written reasoning, and no post-hoc changes.
R2 fills it in. It is written after reading the paper and the ESI, and before
any SO2 propagation with any propagator. Sources and quotes are in
`literature/plasser2019_reading_notes.md`; numbers are in
`manifest/g2_esi_diff.json`.

**Model (fixed).** The model is LVC(MR-CISD) for SO2, read verbatim from ESI
zip `ResearchData/Fig4/Params_MR-CISD/{LVC.template, V0.txt}` (md5 in the
manifest), using `helios_ref/sharc_lvc.py`. That parser follows SHARC's own
`read_SH2LVC`. These files reproduce ESI Tables S2 and S4 to printed
precision, and the zip is the more precise of the two ESI copies.

* **States:** 13 in SHARC order.
  - Singlets: ¹A1, ¹B1, ¹A2, ¹B2.
  - Triplets: ³B1, ³B2, ³A2 for M_s = −1, then 0, then +1.
* **Modes:** 7 (bend, 518.75 cm⁻¹), 8 (symmetric stretch, 1165.17 cm⁻¹) and
  9 (antisymmetric stretch b2, 1405.24 cm⁻¹).
* **Hamiltonian:** H = Σ_j ω_j (a_j†a_j + ½) + W(Q). This is paper eqn (1)
  and (7)–(9), p. 59, plus the constant diabatic SOC matrix η.
  - W0 = diag(ε) + η, using `SOC R` (no `SOC I` is present, so η is real).
  - W1[j] has κ_j on the diagonal and λ_j off the diagonal.
  - W2 = 0.
* **Units:** Hartree → eV uses scipy 1.17.1's CODATA value, 27.211386245981.
  This is consistent with the exact-SI ħ in rule 0.1.
* No parameter is rounded, dropped or rescaled. This includes the S0 κ terms,
  the 0.45 eV S0–S3 λ, and SOC elements as small as 1e-8 Eh.

**Initial state (fixed).** |¹B1⟩ ⊗ |0,0,0⟩, the harmonic ground state of V0
centred at Q = 0.
* p. 62: "the vibrational ground state wavefunction was promoted to the
  diabatic 1B1 state".
* The paper's stated zero-point energy of 0.1915 eV equals Σω/2 of V0
  (0.191504 eV), label (b).

**Observables (fixed).**
* **Diabatic populations:** P_n(t) = Σ_v |c_{n,v}(t)|² in the model's
  electronic basis. That basis is the paper's "diabatic (spectroscopic)
  representation" (p. 63), the states at the reference geometry.
* **Triplet yield:** Y(t) = sum of P_n over all 9 triplet components. Evidence
  that this is the paper's convention: the published 9-column sums are 0.31127
  in Fig. 4(f) against "31%", and 0.26739 in Fig. 4(c) against "27%".
* **Inversion time t_inv:** the first time at which D(t) = P_¹B1 − P_¹A2 goes
  from > 0 to ≤ 0. It is found by linear interpolation of D between adjacent
  output samples.
  - Output spacing is 0.05 fs on [0, 30] fs for s_ref, and 0.025 fs for s_big
    (rule 0.3′ Δt/2).
  - It is 0.5 fs on (30, 700] fs.

**Scored quantities and tolerances.**

| ID | Quantity | Target (paper p. 64, Fig. 4(f)) | PASS if |
|---|---|---|---|
| G2.1 | t_inv | 11.5 fs | \|t_inv − 11.5\| ≤ 0.5 fs |
| G2.2 | Y(700 fs) | 31% | \|Y(700) − 0.31\| ≤ 0.015 |

**Justification.** The paper, the ESI PDF and the ESI README state no MCTDH
precision, convergence test or uncertainty for these numbers. Section S5
concerns trajectory bootstrap errors for adenine and 2AP only. So the
tolerances are reasoned here:

* **G2.1 (0.5 fs).**
  - The value is stated at the 0.5 fs granularity of the published output. In
    the published file, 11.5 fs is the first sample after the crossing, which
    lies in (11.0, 11.5].
  - The tolerance is one published output interval. It also absorbs the
    unstated MCTDH truncation error.
  - It still discriminates. The MCTDH/LVC(MR-CIS) crossing (file 4(c), first
    sample 9.0 fs) is 5 tolerances away. SH/LVC(MR-CISD), "15 fs", is 7 away.
* **G2.2 (0.015).**
  - 0.005 of it covers rounding of "31%" to two digits.
  - 0.010 is an allowance for two things: the unstated truncation error of
    the 10-SPF-per-mode MCTDH, and the sensitivity of a single-time value.
    The published Y(t) itself spans 0.303–0.316 over 650–700 fs, so a small
    phase difference accumulated by 700 fs moves Y(700) by up to about 0.01.
  - It still discriminates. The MR-CIS model's 0.27 is 2.7 tolerances away;
    SH/LVC(MR-CISD)'s 0.38 is 4.7 away.

**Convergence (rule 0.3′).** Error bars must be ≤ tol/3: **0.167 fs** for
G2.1 and **0.005** for G2.2.

* **Reference method.** Fock product basis with a matrix-free H·ψ and a
  Chebyshev propagator.
  - Each step is converged to an expansion-coefficient cutoff of 1e-15.
  - Before any SO2 run, two pytest checks must pass on a small truncation of
    this same model: the matrix-free H·ψ equals the sparse `fock.py` H to
    1e-12, and the Chebyshev propagator equals `propagate_eig` to 1e-10 over
    50 fs.
  - Basis ladder over modes (7, 8, 9):
    - L1 = (28, 28, 18)
    - L2 = (36, 36, 24)
    - L3 = (46, 46, 30)
    - L4 = (58, 58, 38)

    Each rung satisfies the s_big rule for the one below it.
  - **s_ref** is the smallest rung k for which s_big = rung k+1 (with halved
    output spacing) gives E_big ≤ tol/3 for both G2.1 and G2.2. It is chosen on
    this criterion alone, never by agreement with the target.
  - If L3 against L4 fails, G2 is BLOCKED.
* **Independent integrator.** Strang split-operator FFT
  (`helios_ref/grid_so.py`).
  - Boxes: Q7 ∈ [−6, 12), Q8 ∈ [−12, 6), Q9 ∈ [−9, 9). They are asymmetric
    because the κ displacements are about +3.4 (mode 7) and −3.2 (mode 8).
    They are fixed now, from |κ/ω| in the ESI.
  - X_ind = SO(64³ points, Δt = 0.05 fs).
  - Its own check (i) is against SO(80³, Δt = 0.025 fs), and must also be
    ≤ tol/3.
  - Validity check: the norm in the outer 4 points of each axis must stay
    ≤ 1e-6 at every output time. Otherwise X_ind is invalid and G2 is BLOCKED.
  - E_ind = |X(s_ref) − X_ind|.
* **Truncation diagnostic (reported, not a bar).** The population in the top
  2 Fock levels of each mode, maximised over t, for s_ref.

**Diagnostics** (reported and labelled, never scored, never used to choose
anything):
* our curves against the published MCTDH file 4(f): max_t |ΔP| for P_¹B1,
  P_¹A2 and Y over [0, 100] and [0, 700] fs;
* the per-multiplet triplet sums, using README column order. This is
  label (c): the M_s basis of the MCTDH file is not documented;
* our t_inv against the file's interpolated 11.34 fs, and our Y(700) against
  the file's 0.31127;
* the max P_S0 and max P_S3 (the file prints 0.00000 throughout).

**Verdict.**
* PASS requires G2.1 and G2.2 both within tolerance, with convergence
  demonstrated, and `pytest benchmark/tests` passing.
* A miss with convergence demonstrated is FAIL, and is a stop condition: it is
  reported, and nothing is adjusted.
* Convergence not demonstrated is BLOCKED.

### G2 addendum R2a (2026-11-23, user-approved) — split-operator box, diagnostics D1–D3

**What R2 recorded, and what stands.** Under R2 the registered split-operator
box failed its validity check: the edge norm reached 8.5e-3 against a bar of
1e-6. The R2 verdict **BLOCKED** stands and stays on record in
`manifest/g2_R2.json`. R2a was written after seeing the R2 numbers, with the
user's explicit approval (2026-11-23). It changes only the box. Nothing else
in R2 changes: tolerances, model, state set, initial state, conventions, the
Fock ladder and s_ref (= L3, already selected), the edge bar (≤ 1e-6), the
grid point counts and the Δt values.

**New box.** Q7 ∈ [−14, 14), Q8 ∈ [−12, 10), Q9 ∈ [−10, 10).
* **Justification (energetic accessibility, not agreement with a target).**
  The initial state lies about 4.23 eV above the S0 minimum. After ISC to ³B1
  (ε = 3.35 eV), up to about 0.9 eV is vibrational.
  - In the 518.75 cm⁻¹ bend (ω = 0.0643 eV) that allows a classical amplitude
    of √(2·0.9/0.0643) ≈ 5.3 about Q7 ≈ −κ/ω ≈ −1.1. With the ground-state
    tail, density reaches about Q7 ≈ −10.
  - The R2 run's leak was at the low Q7 end. The unregistered wide-box
    diagnostic located the density: ρ > 1e-9 for Q7 ∈ [−10.2, 12.3],
    Q8 ∈ [−9.9, 5.2] and Q9 ∈ [−6.3, 6.3]. The new box encloses all three with
    a margin of at least 1.7.
* **Runs**, one at a time:
  - X_ind = SO(64³, Δt = 0.05 fs);
  - self-check = SO(80³, Δt = 0.025 fs);
  - both on the new box.
* **Scoring:** rule 0.3′ and R2, unchanged. If G2.2 misses its tolerance with
  convergence demonstrated, it is recorded as **FAIL** and nothing is adjusted.

**Diagnostics D1–D3.** These are scored as diagnostics, never as gate
verdicts. None of them may change the reference model used for the verdict.

* **D1 — main hypothesis: the published MCTDH is under-converged.**
  - **Sources:** the ESI (PDF and zip) and ref. 43 of the paper (S. Mai,
    P. Marquetand, L. González, *J. Chem. Phys.* 2014, **140**, 204302).
  - **What is sought:** the MCTDH primitive grid ranges, the DVR type and the
    SPF counts.
  - **If the ranges are stated:** rerun with our exact propagator on the full
    13-state model, restricted to that primitive basis: the stated DVR type on
    the stated range, with 32 functions per mode. There is no SPF truncation,
    so this isolates the effect of the primitive basis. Report Y(700).
  - **Prediction, registered now:** if primitive truncation explains the gap,
    Y(700) falls from 0.361 toward 0.311. "Explains" means
    |Y_D1 − 0.311| ≤ 0.025, at least half of the gap.
  - **If the ranges are not stated anywhere:** D1 is **NOT EVALUABLE**. No
    range is guessed.
  - The ESI zip was searched already: it contains no MCTDH input. The only
    MCTDH header is `#/home/sandra/for_felix/my_version/SO2_CISD/SO2/auto`
    in `Fig3/spec_MCTDH_SD.dat`.
* **D2 — state-set sensitivity**, a check on the MCTDH state count, which the
  paper does not state.
  - **Method:** Fock basis L3 (the s_ref basis), Chebyshev, 0–700 fs.
  - **Variants:**
    - D2a: without ¹A1 (S0);
    - D2b: without ¹B2 (the highest singlet);
    - D2c: without both.

    Each removes the state and every term that couples to it.
  - **Report:** Y(700) and ΔY against the full-model L3 value.
  - **Prediction:** |ΔY| ≤ 1e-3 for every variant. In the full model,
    max P_S0 and max P_S3 are ≤ 2e-10, so these states act only virtually.
* **D3 — SOC convention.**
  - **Check:** our W0 = diag(ε) + η is built exactly as SHARC defines the LVC
    `SOC R`/`SOC I` input. That covers the matrix orientation (row and column
    = bra and ket), the M_s ordering (`itnmstates`), the units (Hartree), the
    Hermiticity, and how the real and imaginary parts combine.
  - **Evidence:** cite the SHARC manual section (local
    `sharc/doc/SHARC_Manual.pdf`) and `sharc/bin/SHARC_LVC.py`
    (`read_LVC_mat`, `read_SH2LVC`), and compare element by element.
  - **Report:** Y(700), from an L3 run with the corrected convention, **only**
    if a convention error is found. Otherwise report "no convention error" and
    nothing more.

**Order of jobs (one at a time):** SO 64³ → SO 80³ → D2a → D2b → D2c → D1 (if
evaluable) → D3 (if needed). After this, G2 is written up as recorded and work
moves to G3. There is no further iteration on G2.

## G3 — Pyrazine S2 decay — registered R3 (2026-11-23)

Same rules as G2. A published model only (neither local ab-initio set). The
experimental 22 ± 3 fs TRPES lifetime is context only and is never scored.

Sources: the PDFs supplied by the user on 2026-11-23. Quotes, page numbers
and file checksums are in `literature/pyrazine_g3_reading_notes.md`, and the
transcribed tables in `literature/pyrazine_g3_tables.json`. Two papers
qualify, and both are scored.

**Models** (both: two diabatic states, index 0 = S1, index 1 = S2, pure LVC,
no γ; the literature form ω/2(−∂² + Q²) is ω(a†a + ½), so no conversion is
needed; code in `scripts/g3/common.py`, and a pytest checks it against the
JSON):

* **G3a.** Worth, Meyer & Cederbaum, JCP 105, 4412 (1996),
  doi:10.1063/1.472327, Table I and Eq. (10), p. 4414.
  - Modes (ν10a, ν6a, ν1, ν9a), with ω = (0.0936, 0.0740, 0.1273, 0.1568).
  - W0 = diag(−Δ, +Δ), with Δ = 0.4617.
  - κ(S1) = (0, −0.0964, 0.0470, 0.1594) and κ(S2) = (0, 0.1194, 0.2012, 0.0484).
  - λ = 0.1825 on ν10a.
* **G3b.** Schneider & Domcke, CPL 150, 235 (1988),
  doi:10.1016/0009-2614(88)80034-4, Table 1, p. 237, and Eq. (1).
  - Modes (ν10a, ν1, ν6a), with ω = (0.118, 0.126, 0.074).
  - W0 = diag(3.94, 4.84).
  - κ(S1) = (0, 0.037, −0.105) and κ(S2) = (0, −0.254, 0.149).
  - λ = 0.262 on ν10a.
  - The parenthesised ref. [14] values are not used.

**Initial state** (both): |S2⟩ ⊗ |0…0⟩, the ground-state Gaussian placed
impulsively on S2 (Worth p. 4418; Schneider eq. (5), p. 239).
**Observable:** the diabatic population P2(t).

**Scored quantities and tolerances.** Every X is computed on the run's own
output grid (no interpolation).

* **G3a.1** m1 = min P2(t) over t ∈ [0, 70] fs.
  - Target 0.14 ("decreases rapidly from 1 to about 0.14 over a period of
    50 fs", p. 4421). **Tol 0.03.**
* **G3a.2** p2 = max P2(t) over t ∈ [70, 100] fs, at time t_p.
  - Target 0.48 ("Between 70 and 100 fs the population rises again, to a
    value of 0.48"). **Tol 0.03.**
* **G3a.3** m3 = min P2(t) over t ∈ [t_p, 120] fs.
  - Requirement m3 < 0.20 ("after which it falls back to below 0.2"), taken
    literally, with no slack.
  - Its convergence bar is the same as G3a.1's: 0.01. The margin
    0.20 − m3 is reported.
* **G3b** Pbar = mean of P2(t) over the output samples with
  t ∈ [600, 1200] fs.
  - Target 0.3 ("For times larger than 600 fs … P2(t) is found to fluctuate
    statistically around its long-time limit of ≈0.3", p. 241). **Tol 0.05.**
  - The upper window end, 1200 fs, is our choice. The paper does not state
    one. Flagged (not literature).

**Justification of the tolerances.**
* **G3a.1 and G3a.2 (0.03 each).**
  - 0.005 of it covers rounding to two digits.
  - 0.025 is an allowance for "about" and for the unstated truncation of the
    MCTDH behind Fig. 7. It may be the 1704-configuration basis, whose
    autocorrelation shows deviations "becoming more significant at longer
    times" (p. 4419). Which basis was used is not stated, label (c).
  - It still discriminates. A frozen propagator (the G1 bug) gives P2 ≡ 1,
    which is 29 tolerances off for G3a.1. The paper's own ISH-bath curve
    (0.52 at 80 fs) is 13 off.
* **G3b (0.05).** This is half a unit in the one significant digit of
  "≈0.3". It also absorbs the finite-window fluctuation that the source
  itself describes. A frozen propagator is 14 tolerances off.

**Convergence (rule 0.3′).** Error bars must be ≤ tol/3: **0.01** for G3a.1,
G3a.2 and G3a.3, and **0.0167** for G3b. The time windows are G3a [0, 120] fs
and G3b [0, 1200] fs.

* **Reference method.** The Fock-basis matrix-free H·ψ with Chebyshev
  stepping (cutoff 1e-15), the same code as G2 (`helios_ref/cheb.py`).
  - Output and step spacing: 0.1 fs for G3a and 0.5 fs for G3b. s_big halves
    it.
  - Ladders, each rung satisfying the s_big rule for the one below:

    | Rung | G3a (ν10a, ν6a, ν1, ν9a) | G3b (ν10a, ν1, ν6a) |
    |---|---|---|
    | L1 | (20, 28, 20, 14) | (21, 16, 26), the paper's spectrum basis |
    | L2 | (26, 36, 26, 18) | (27, 21, 33) |
    | L3 | (33, 45, 33, 23) | (34, 27, 42) |
    | L4 | (42, 57, 42, 29) | (43, 34, 53) |

  - s_ref is chosen as in G2: the smallest k for which k against k+1 gives
    E_big ≤ tol/3 for every scored quantity of that model.
  - Rungs are run in order, one job at a time. A rung above k+1 is not run
    once the pair (k, k+1) passes.
  - If L3 against L4 fails, that model is BLOCKED.
* **Independent integrator.** The Strang split-operator, lean path
  (`helios_ref/grid_so.py`).
  - Boxes and grids come from the accessible-energy rule in
    `scripts/g3/box_rule.py`, which uses the model only. Output is
    `manifest/g3_box_rule.json`. The rule:
    - E_acc = E_S2 + ZPE − V_min, where V_min is the global minimum of the
      lower adiabatic surface.
    - r_j = √(2 E_acc/ω_j).
    - The centres are −κ/ω for both states, plus ±λ/ω on ν10a.
    - The tail margin is 3.
    - n_j ≥ L_j (r_j + 3)/π, so the momentum range matches the radius.
  - Resulting grids:

    | | Box | X_ind | Check grid |
    |---|---|---|---|
    | G3a | [−11, 11) × [−11, 11) × [−10, 8) × [−9, 7) | 60×64×48×40, Δt = 0.1 fs | 80×80×60×50, Δt = 0.05 fs |
    | G3b | [−10, 10) × [−8, 10) × [−11, 10) | 48×48×60, Δt = 0.05 fs | 60×60×80, Δt = 0.025 fs |

  - The check run must also be within tol/3 of X_ind.
  - Validity (as in G2): the norm in the outer 4 points of each axis is
    ≤ 1e-6 at every output time. Otherwise X_ind is invalid, and the model is
    BLOCKED.
  - Memory: if a run does not fit in the free RAM at launch, it is not
    started. This is recorded, and the model is BLOCKED under 0.3′(iii)
    until it can run. Making the code leaner without changing its arithmetic,
    with a pytest showing equality, is allowed. Changing a grid or box is
    not.
* **Truncation diagnostic** (reported, not a bar): the population in the top
  2 Fock levels per mode, max over t, for s_ref.

**Diagnostics** (reported and labelled, never scored, never used to choose
anything):
* G3a: t at m1 and t_p, against the text's "over a period of 50 fs" and
  "Between 70 and 100 fs";
* G3b: the first time P2 < 0.5, against "rapid initial decay on a timescale
  of several 10 fs";
* G3b: the L1 rung is the paper's stated spectrum basis, and its values are
  reported next to s_ref.

**Verdict.**
* G3 PASS requires G3a.1, G3a.2, G3a.3 and G3b all within tolerance, with
  convergence demonstrated for both models, and `pytest benchmark/tests`
  passing. Sub-verdicts G3a and G3b are reported separately.
* A miss with convergence demonstrated is FAIL. That is a stop condition: it
  is reported, and nothing is adjusted.
* Convergence not demonstrated is BLOCKED.

**Order of jobs** (one at a time):
1. G3b Fock L1→L2→…;
2. G3b SO X_ind, then its check;
3. G3a Fock L1→L2→…;
4. G3a SO X_ind, then its check (memory permitting).

**Model for G4–G6** (fixed here as R1 requires, before G4 runs; chosen for
cost, before any G3 result exists): the **G3b** model, initial state
|S2⟩|000⟩, T_F = 120 fs, Δt_F = 1 fs.
* θ is its seven table parameters: E1, E2, κ1(S1), κ6a(S1), κ1(S2),
  κ6a(S2) and λ.
* The "reduced G3 model" for G4 method 3 is G3b on a small Fock basis, fixed
  when G4 is set up.

### G3 addendum R3a (2026-11-23, user-approved) — G3b split-operator box

**What R3 recorded, and what stands.** Under R3 the G3b X_ind failed the
validity check. Its edge norm was 4.47e-6 against a bar of 1e-6, at the ν6a
high end, Q = +10 (`manifest/g3_G3b_so_ind.json`, commit 59aaed2).
The R3 verdict for G3b is therefore **BLOCKED** and stays on record. The R3
check run was not started.

**Change, user-approved:** for G3b only, the tail margin in the R3 box rule
goes from 3 to 5. Nothing else in the rule changes. Unchanged:
* the tolerances, models, targets, scoring and edge bar (1e-6);
* the Fock ladder and its results;
* G3a.

Resulting grids (`manifest/g3_box_rule_R3a.json`, written by
`scripts/g3/box_rule.py`):

| | Box | X_ind | Check grid |
|---|---|---|---|
| G3b R3a | [−12, 12) × [−10, 12) × [−13, 12) | 72×72×90, Δt = 0.05 fs | 90×90×120, Δt = 0.025 fs |

**Order:** both runs are queued strictly after the G3a check run finishes,
one at a time (RAM). If R3a's X_ind or check still exceeds the edge bar, the
verdict is BLOCKED and is reported. There is no further enlargement without
approval.

**Standing box rule for future gates: held, not adopted.** The user asked
for a standing rule: per mode, the box is the larger of (A) the initial
wavepacket ± 5 widths and (B) the classically accessible region at the
initial-state energy + 0.5 eV on every diabatic surface.
* Computing (B) before adoption shows it gives **smaller** boxes than R3's
  rule. For G3b, ν6a gets [−8, 9], while R3's [−11, 10) already leaked at
  +10. For G3a, ν6a gets [−7, 9], against R3's [−11, 11), which held with
  edge 8.5e-11. These numbers are in `manifest/g3_box_rule_R3a.json`,
  `standing_rule_for_comparison_not_used_for_G3`.
* The reason: a diabatic surface does not include the energy released through
  the S1–S2 coupling, and (B) carries no tail margin.
* The rule is reported back to the user for confirmation or amendment before
  it is registered. It is not used for G3.

---

## G4 — FIM validation

Definitions (frozen now):

* Observable y(θ) = diabatic populations P_n(t_k) for all states n, on
  t_k = k Δt_F, k = 1…K. The model, window T_F, Δt_F and initial state are
  those of the G3 pyrazine comparison (fixed in R2/R3, before G4 runs). The
  same construction is used on the SO2 singlet subset, with the G2 initial
  state and T_F = 100 fs, Δt_F = 1 fs.
* Noise: iid Gaussian with σ = 0.01 (absolute population units). This is a
  modelling choice, not literature. I = Jᵀ Σ⁻¹ J = Jᵀ J / σ².
* θ: every parameter of the G3 model (E_n, κ, λ, and γ where present), each
  in its natural unit (eV or eV per Q-power). The E-sum null direction is
  reported, not projected out.

Methods for J: (1) central finite differences with a relative-step sweep
h ∈ {1e-2, 3e-3, …, 1e-7} (absolute step 1e-6 eV for parameters whose value
is 0); (2) the exact tangent-linear (forward-sensitivity) derivative,
obtained by propagating the augmented system
d/dt [ψ; φ] = −(i/ħ) [[H, 0], [∂H/∂θ, H]] [ψ; φ] (this is what forward-mode
autodiff computes); (3) reverse-mode torch autograd on a model small enough
for dense `torch.linalg.matrix_exp` (M2 and a reduced G3 model), used to
validate method 2; (4) the old `core/fisher.py`, documented and compared, but
**not** part of the verdict, because it computes a different object
(frozen-nuclei electronic dynamics averaged over Wigner geometries).

**G4.0 Convergence of y and of J (R1a, 2026-11-22).** These bars are scored
first. If either is not met, G4 is BLOCKED (not FAIL), because the FIM would
not belong to the converged model. Both use rule 0.3′, with s_ref = the basis
used for G4.1–G4.3 and s_big as defined in 0.3′(i).

* **G4.0a Populations.** Error bar on y ≤ 1e-6 absolute, over all n and t_k.
* **G4.0b Jacobian.** J = ∂y/∂θ by method 2 (tangent-linear), computed at
  s_ref and at s_big. For each parameter column i:
  * Columns with max|J_big[:, i]| ≥ 1e-6 · max|J_big|:
    E_J,i = max_{n,k} |J_ref[n,k,i] − J_big[n,k,i]| / max_{n,k} |J_big[n,k,i]|.
    Bar: max_i E_J,i ≤ 1e-5.
  * Columns below that threshold (for example γ at γ* = 0, see G6): the
    absolute bar max_{n,k} |J_ref − J_big| ≤ 1e-12 · max|J_big|.
  * The independent-integrator part of 0.3′(ii) for J is a central FD of the
    converged split-operator populations at the G4.2 plateau step. It is
    reported against the same bar.

  The smallest eigenvalue of I and its eigenvector are reported at s_ref and
  s_big (descriptive, not scored).

Justification:
* An FD derivative divides a population difference by 2h. A basis error δ
  that varies with θ then enters J as roughly δ/h, not δ, so a
  population-only bar says nothing about J.
* I = JᵀJ/σ², so the relative error of each I_ij is at most about
  E_J,i + E_J,j. A per-column bar of 1e-5 therefore keeps the
  basis-truncation error of I at about 2e-5 relative.
* G4.1 and G4.2 compare methods on the **same** basis, so truncation error
  is common to both sides and cancels. G4.0b is the only bar that tests
  whether the FIM belongs to the converged model rather than to the
  truncated one.
* The same J is used in G5, whose tightest scored window is ±1 % on
  FRHM/D_dyn. FRHM scales as √I, so a 2e-5 error in I is about 1e-5 in
  FRHM, about 1/1000 of that window.
* The near-null-column threshold of 1e-6 and the absolute bar of 1e-12 match
  the G6 "exact zero" criterion. A γ column that is truly 0 must stay 0 to
  that level in both bases.

PASS requires:

* G4.1 Method 2 vs method 3 (where both apply): max element relative
  disagreement |J2 − J3| / max|J3| ≤ 1e-8.
* G4.2 Method 1 at its best step vs method 2: a plateau exists, and the best
  step gives max_{element} |I_FD − I_TL| / max|I_TL| ≤ 1e-5.
* G4.3 I symmetric to ≤ 1e-12 relative; PSD (λ_min ≥ −1e-10 · λ_max).
* G4.4 Runs on both the G3 pyrazine model and the SO2 singlet subset.

### G4 set-up R4 (2026-11-24) — models, θ, settings, independent integrators, definitions

Written before any G4 run and before the G4 scoring code. It fills in what R1
and R1a left to "when G4 is set up". It changes no G4 bar. Code:
`scripts/g4/common.py`.

**Model choice (user instruction, 2026-11-24).** The pyrazine model for G4 is
**G3a**: Worth, Meyer & Cederbaum 1996, the 4-mode model, Table I.
* This replaces R3's choice of G3b, which had been made for cost.
* No G4 result exists, so the change cannot be a choice made after seeing a
  score. R3's G3b choice stays on record.
* **G5 and G6 are not set up here.** G5 uses "exactly the G4 observable", so
  its model is decided with the user before G5 is registered.

**Models.**
* **G4P (pyrazine, G3a).**
  - Modes ν10a, ν6a, ν1, ν9a. The model is exactly G3a (R3).
  - Initial state |S2⟩|0000⟩.
  - Window T_F = 120 fs (the G3a window), Δt_F = 1 fs, so K = 120.
  - y = (P_S1, P_S2)(t_k): 240 entries.
* **G4S (SO2 singlet subset).**
  - States ¹A1, ¹B1, ¹A2, ¹B2 of LVC(MR-CISD): SHARC indices 0–3 of the R2
    model, with their W0 and W1 blocks exactly.
  - Removed: the 9 triplet components and all singlet–triplet SOC. The
    singlet–singlet SOC block is zero, and an assert checks this.
  - Initial state |¹B1⟩|000⟩ (the G2 initial state). T_F = 100 fs,
    Δt_F = 1 fs, so K = 100.
  - y = the 4 populations at t_k: 400 entries.
* **Noise.** σ = 0.01, and I = JᵀJ/σ² (as R1).

**θ, each parameter in its natural unit (eV).** For an off-diagonal entry,
the (a,b) and (b,a) elements move together.
* **G4P: 9 parameters.**
  - E_S1 = −0.4617 and E_S2 = +0.4617. The published single Δ is split into
    the two diagonal energies, so the E-sum direction exists and is
    reported.
  - κ_S1 and κ_S2 for each of ν6a, ν1 and ν9a: 6 entries.
  - λ on ν10a.
  - Not in θ: the ω (fixed), and κ(ν10a) = 0, which is fixed by symmetry and
    is not a table entry. This is R3's convention for G3b ("its seven table
    parameters").
* **G4S: 14 parameters.**
  - ε for the 4 singlets. ε(¹A1) = 0, so it uses the absolute FD step of
    1e-6 eV at every sweep point (R1).
  - Every nonzero κ: modes 7 and 8, 8 entries.
  - Every nonzero λ: mode 9, ¹A1–¹B2 and ¹B1–¹A2.
* **M2 (SYNTHETIC, method 3 only).**
  - 5 parameters: E_S1, E_S2, κ_S1, κ_S2, λ.
  - Initial |S2⟩|0⟩, T = 120 fs, Δt = 1 fs.
* A pytest checks that θ* maps back to the published model exactly.

**Reference basis and ladders (rule 0.3′).**
* **Method.** The Fock basis with matrix-free H·ψ and Chebyshev stepping
  (`helios_ref/cheb.py`).
  - s_ref uses a Chebyshev step of Δt_F = 1 fs. s_big uses 0.5 fs, sampled at
    the same t_k.
  - The plain series is cut at |J_k(R)| < 1e-15 for k > R.
* **G4P ladder.** R3's rungs L2 (26,36,26,18), L3 (33,45,33,23) and
  L4 (42,57,42,29).
* **G4S ladder.**
  - R2's rungs L1 (28,28,18), L2 (36,36,24), L3 (46,46,30) and L4 (58,58,38).
  - Plus a new rung L5 (73,73,48), which satisfies the s_big rule for L4.
* **Choosing s_ref.** s_ref is the smallest rung k for which the pair
  (k, k+1) meets both the G4.0a and the G4.0b E_big bars.
  - Rungs are run in order. A rung above k+1 is not run once the pair
    (k, k+1) passes.
  - If the top pair fails, that model's G4.0 is BLOCKED.
* **Spectral bounds.** For each basis they are computed once at θ* (as in G2
  and G3), and every perturbed-θ run in that basis reuses them, so FD
  differences share the same Chebyshev expansion.

**Method 2 (tangent-linear).** Code: `helios_ref/tangent.py`.
* The augmented generator A = [[H, 0], [∂H/∂θ_i, H]] is applied matrix-free
  to the block (ψ, φ_1…φ_P).
* Chebyshev stepping uses the bounds of H, since the spectrum of A is that of
  H.
* Because the φ blocks carry derivatives of the polynomial, the series is cut
  only once k² |J_k(R)| < 1e-15 for k > R.
* J[n,k,i] = 2 Re Σ_v ψ*_{n,v}(t_k) φ_{i,n,v}(t_k). The ψ block also
  supplies y.
* **Before any G4 run, pytest must show on small models:**
  - TL equals a dense block-matrix exponential, scipy `expm` of the augmented
    matrix, to 1e-10;
  - TL agrees with a central FD of dense-eig populations;
  - the matrix-free ∂H/∂θ_i equals `fock.py`'s `dH` to 1e-12.

**Method 1 (FD).**
* Central differences: J ≈ [y(θ* + h_i e_i) − y(θ* − h_i e_i)]/(2h_i).
  - h_i = r |θ*_i| for r ∈ {1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6,
    1e-6, 3e-7, 1e-7}.
  - h_i = 1e-6 eV at every r when θ*_i = 0.
* The runs use s_ref and its Chebyshev step.
* **Best step and plateau.** These are R1's undefined terms, defined here
  before any run:
  - e(r) = max_element |I_FD(r) − I_TL| / max|I_TL|.
  - r* = argmin_r e(r).
  - A plateau exists iff r* has a neighbour r′ in the sweep with
    max|I_FD(r*) − I_FD(r′)| / max|I_FD(r*)| ≤ 1e-5. This is FD
    self-consistency and does not use method 2.
  - **G4.2 passes iff a plateau exists and e(r*) ≤ 1e-5.**
  - h* = r* (with the zero-value rule) is "the G4.2 plateau step" used
    below.

**Method 3 (reverse-mode torch, torch 2.5.1, complex128).**
* The dense H(θ) = H(θ*) + Σ (θ_i − θ*_i) V_i is built from `fock.py`'s
  sparse H and its `dH`.
* U = `torch.linalg.matrix_exp`(−i H Δt/ħ), with Δt = 1 fs.
* ψ_k = U^k ψ0, y = the populations, and J comes from reverse-mode autograd.
* **Models.** M2 (Fock n = 40) and G4P_red, the G4P model on Fock (6,6,4,4)
  (dimension 1152). This fixes R1's "reduced G3 model".
* Method 2 is run on the same bases.
* **G4.1:** max |J2 − J3| / max|J3| ≤ 1e-8, on both models.

**Method 4 (old `core/fisher.py`).** It is documented and run as it stands
where it runs, and its object and numbers are reported next to ours. It is
not part of the verdict, as in R1.

**Independent integrator for G4.0, rule 0.3′(ii).**
* **G4S: the split-operator** (`helios_ref/grid_so.py`, lean path) on the
  standing R3b box and grid (`manifest/g4_box_G4S.json`, written by
  `scripts/g4/box_g4s.py` from the model only):
  - box [−18,18] × [−14,14] × [−14,14];
  - X_ind on 200×120×120 points with Δt = 0.005 fs;
  - check on 250×150×150 points with Δt = 0.0025 fs;
  - **Δt choice.** The G2 R2a split-operator runs show a Strang error over
    0–100 fs of about 1.7e-5 at Δt = 0.05 fs and 4.4e-6 at 0.025 fs, measured
    against Fock L4. Scaled as Δt², 0.005 fs gives about 2e-7, under the
    1e-6 bar with margin. This is a G2 result, not a G4 one.
  - Validity: edge norm ≤ 1e-6. The check must agree with X_ind to ≤ 1e-6 on
    every y entry.
* **G4P: the split-operator does not fit**, so 0.3′(ii) names another
  method.
  - Under R3b the G4P (G3a) grid is 96×100×72×64 = 44.2 M points (~8.1 GB),
    and its check grid is 110.6 M points (~20 GB). Both exceed the 8 GB
    per-job budget (rule 0.7 consequences).
  - **Method:** `fock.py`'s sparse Hamiltonian, assembled by Kronecker
    products, with scipy `expm_multiply` (Al-Mohy & Higham), applied as a
    real-sparse LinearOperator.
  - It shares no Hamiltonian-assembly or propagation code with the
    matrix-free Chebyshev reference.
  - X_ind is this method at the s_ref rung. Its own convergence check (i) is
    the same method at s_big.
* **The independent J, R1a's G4.0b part (ii).**
  - G4S: a central FD of the X_ind split-operator populations at h*.
  - G4P: a central FD of the X_ind `expm_multiply` populations at h*.
  - Both are compared with J at s_ref against the G4.0b per-column bar of
    1e-5.

**G4.3.** It is evaluated on I_TL at s_ref, for both models.
* Symmetry: max|I − Iᵀ| / max|I| ≤ 1e-12.
* PSD: λ_min ≥ −1e-10 λ_max, from `eigvalsh` of I once symmetry holds.
* I_FD(r*) is reported as well.

**Descriptive, not scored.**
* λ_min of I and its eigenvector at s_ref and s_big;
* I·u for the normalised E-sum direction u;
* the condition number of I.

**Verdict.**
* G4.0a and G4.0b are scored first, per model. If either is not met, that
  model is BLOCKED.
* G4 PASS requires G4.0–G4.4 for both models, and the full pytest suite
  passing in the helios env.
* A miss on G4.1–G4.3 with G4.0 met is FAIL, a stop condition. It is
  reported, and nothing is adjusted.

**Execution.**
* Every run uses the helios env and records it (rule 0.8).
* Independent propagations, such as FD points, may run as concurrent jobs.
  Each job must fit 8 GB, and the total must fit the free RAM at launch.
  Every job's arithmetic is the same as when run alone.
* Order:
  1. G4 pytest;
  2. method 3 against method 2 (M2, G4P_red);
  3. G4S: the TL ladder, the FD sweep at s_ref, split-operator X_ind and
     check, and the split-operator FD at h*;
  4. G4P: the TL ladder, the FD sweep at s_ref, expm X_ind and check, and the
     expm FD at h*;
  5. method 4.

### G4 amendment R6 (2026-12-01, user instruction) — **POST-RESULT**: G4S near-null columns that are null by structure

**This amendment is written after the G4 result.** `manifest/g4.json` (G4 BLOCKED, with G4S BLOCKED
on G4.0b) stays on record unchanged and is never re-scored. R6 adds a criterion and a separate
re-score, written to `manifest/g4_amended.json`. GATE_REPORT shows both verdicts. No other bar
changes: the relative per-column bar of 1e-5, G4.0a, G4.1–G4.4 and the R4 FD definitions all stand.

**Why the R4 absolute bar cannot be met in FP64 (arithmetic from `manifest/g4.json`).**
* R1a/R4 near-null-column bar: max_{n,k} |J_ind − J_ref| ≤ 1e-12 · max|J_big| = 1e-12 × 7.2219 =
  7.2219e-12.
* For these columns J_ref is exactly 0 (below), so the bar applies to J_ind itself. J_ind is a
  central FD, J_ind = Δp / (2h) with Δp = p(θ*+h) − p(θ*−h). The bar therefore needs
  |Δp| ≤ 2h · 7.2219e-12, for every one of the 400 population entries.
* With the registered G4.2 plateau steps h* (r* = 1e-6):

| column | h* (eV) | needed max|Δp| = 2h*·7.22e-12 | in ulps of a population in [0.5, 1) (1.11e-16) | observed max|Δp| (R4 run) | E_J (R4) |
|---|---|---|---|---|---|
| eps_1A1 | 1.000e-6 | 1.44e-17 | 0.13 | 2.99e-14 | 1.49e-8 |
| eps_1B2 | 8.404e-6 | 1.21e-16 | 1.09 | 6.99e-14 | 4.16e-9 |
| kappa_1A1_mode7 | 1.764e-8 | 2.55e-19 | 0.002 | 6.24e-14 | 1.77e-6 |
| kappa_1B2_mode7 | 1.306e-7 | 1.89e-18 | 0.017 | 2.22e-14 | 8.50e-8 |
| kappa_1A1_mode8 | 2.491e-8 | 3.60e-19 | 0.003 | 8.82e-14 | 1.77e-6 |
| kappa_1B2_mode8 | 4.637e-7 | 6.70e-18 | 0.060 | 7.58e-14 | 8.18e-8 |
| lambda_1A1_1B2_mode9 | 4.515e-7 | 6.52e-18 | 0.059 | 6.18e-14 | 6.85e-8 |

* The populated states ¹B1 and ¹A2 have populations of order 0.1–1, and the spacing of doubles in
  [0.5, 1) is 2⁻⁵³ ≈ 1.11e-16. For 6 of the 7 columns the bar needs the ± runs to agree **below one
  ulp** of an O(1) population. For eps_1B2 it needs agreement to about one ulp. Both runs take
  20,000 Strang steps (100 fs / 0.005 fs), whose accumulated round-off is the observed 2–9e-14.
  The residue sits entirely in P(¹B1) and P(¹A2); P(¹A1) and P(¹B2) stay ≤ 1e-29 in every run.
  The bar is below FP64 resolution for this integrator: it is a badly chosen bar (the finding R1's
  preamble provides for), not a defect of the model or of J.

**Why these columns are null (decoupled-block theorem C6).**
* The 7 columns are exactly the ¹A1/¹B2 block: ε(¹A1), ε(¹B2), κ(¹A1) and κ(¹B2) on modes 7 and 8,
  and λ(¹A1–¹B2) on mode 9.
* In the G4S model W0 and every W1[j] have no element between {¹A1, ¹B2} and {¹B1, ¹A2}. H is then
  block-diagonal, H = H_AB ⊕ H_BA. The start |¹B1⟩|000⟩ lies in the {¹B1, ¹A2} block, so
  ψ(t) = e^{−iH_{BA}t/ħ}ψ0 never leaves it. H_BA contains none of the 7 parameters, so ψ(t), and with
  it every population, is independent of them to all orders. J columns are exactly 0, and the
  {¹A1, ¹B2} populations are exactly 0.
* This is theorem C6 (`pop_indep_of_decoupled_block`, `benchmark/theory/THEOREMS.md`). The
  argument above is elementary, label (a). Its Lean formalisation is still open, and R6 does not
  depend on it.

**New criterion: a near-null column that is null by structure.** In G4.0b part (ii), the
independent-integrator J, a column below the R1a threshold (max|J_big[:, i]| < 1e-6 · max|J_big|)
is **null by structure** and passes iff all three hold:
1. **(i) Code assertion.** In the scored model object, W0[a,b] = 0 and W1[j,a,b] = 0 exactly for every
   a ∈ {¹A1, ¹B2}, b ∈ {¹B1, ¹A2} and every mode j. The parameter's generator ∂H/∂θ_i has its
   electronic matrix entirely inside {¹A1, ¹B2}, and the initial state lies entirely in {¹B1, ¹A2}.
   A pytest asserts this (`tests/gate/test_g4s_blocks.py`), and the R6 scorer re-checks it.
2. **(ii) TL exactly zero.** The tangent-linear column is exactly 0.0 (max abs = 0.0, no tolerance) at
   every rung and step already run: L1 dt 1, L2 dt 1 and 0.5, L3 dt 1 and 0.5, L4 dt 1 and 0.5,
   L5 dt 0.5.
3. **(iii) The split-operator FD residue is round-off, scaling as 1/h.**
   * Runs: the R4 X_ind split-operator (R3b box, 200×120×120, Δt = 0.005 fs). Central FD at absolute
     steps h ∈ {1e-4, 1e-5, 1e-6, 1e-7} eV, for two representative columns: eps_1A1 (a W0 generator)
     and kappa_1A1_mode7 (a W1 generator). That is 16 propagations.
   * E_J(h) = max_{n,k} |J_FD(h)|, since the reference is exactly 0.
   * Pass iff, for each of the two columns: (a) the least-squares slope of log10 E_J against
     log10 h lies in [−1.25, −0.75]; and (b) max|Δp| = 2h·E_J ≤ 1e-12 at every h (round-off scale,
     10⁶ below the G4.0a population bar).
   * E_J·h is reported for each h (descriptive; it should be roughly constant).
   * For the other 5 null columns, (iii) is not run separately (scope set by the user). Their R4 h*
     runs show the same round-off level (max|Δp| 2.2–8.8e-14), and this is reported (descriptive).

A null-by-structure column that fails any of (i)–(iii) keeps the R4 result. Non-null columns are
scored exactly as in R4.

**Amended re-score (`scripts/g4/g4_amend_score.py`, written before the R6 runs).**
* It reads `manifest/g4.json` and the R4/R6 run manifests.
* G4S G4.0b(amended) = (ladder pair L4/L5 passes as in R4) and (every non-null J_ind column meets
  1e-5) and (every near-null column is null by structure and passes (i)–(iii)) and (the
  split-operator FD edge norm ≤ 1e-6).
* G4S(amended) = PASS iff G4.0a, G4.0b(amended), G4.2 and G4.3 all pass, using R4's values.
* G4(amended) = PASS iff G4P (R4 verdict), G4S(amended), G4.1, G4.4 (both models scored) and the full
  pytest suite (re-run) all pass.
* Label (b).

**Execution.** One exclusive cpu node on PARAM Rudra (R5a rules: account iiser_kolkata, group
wrapper `sbatch <script> 1`), 16 srun steps of 2 CPUs and 3 GB each, checkpointed. Code:
`scripts/g4/r6_scaling.py`, outputs `manifest/g4_G4S_r6so_*.json`.

---

## G5 — Small-Δθ test

At θ* (G3 model), using exactly the G4 observable, σ, initial state and time
grid:

* Scales ε ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1}; 200 directions
  per scale, numpy `default_rng` seed 20261120 + scale index.
* δθ_i = ε s_i u_i, where u is uniform on the unit sphere and
  s_i = |θ*_i|, or 0.01 (in the parameter's unit) when θ*_i = 0. Flagged as
  a modelling choice.
* FRHM = √(δθᵀ I(θ*) δθ); D_dyn = ‖y(θ* + δθ) − y(θ*)‖₂ / σ.
* Per scale: Spearman ρ with a 2000-resample bootstrap 95% CI, and the median
  of FRHM / D_dyn.

PASS requires: at ε = 1e-4 and 3e-4, ρ ≥ 0.99 with the CI lower bound
≥ 0.98, **and** the median ratio in [0.99, 1.01]. Descriptive, not scored:
the breakdown scale is the smallest ε at which the median ratio leaves
[0.9, 1.1] or ρ < 0.9. If PASS fails, the cause is diagnosed before anything
else.

Table 1 rerun: the original 200-Hamiltonian protocol (strata construction
recovered from `frhm.pyc`, all six metrics) on the reference propagator.
Reported next to the old values. No bar, no target.

### G5 set-up R5 (2026-11-29) — set-up, written before any G5 run

Written before any G5 run and before the G5 scoring code
(`scripts/g5/g5_score.py`, committed with this amendment). It fills in what
R1 left open and **changes no G5 bar**. Code: `scripts/g5/`. Record:
`manifest/g5_setup.json`.

**Model and observable (user instruction, 2026-11-29).** Exactly G4P:
G3a pyrazine, θ* with its 9 parameters (R4), initial state |S2⟩|0000⟩,
T_F = 120 fs, Δt = 1 fs, y = (P_S1, P_S2)(t_k) for k = 1…120 (240 entries;
t = 0 excluded, as in G4), σ = 0.01.
* G4P is PASS in `manifest/g4.json`. G4's overall verdict is BLOCKED by G4S
  alone, and G5 uses no G4S quantity.
* The scorer refuses to run unless `g4.json` still has G4P verdict PASS
  with s_ref = L3.

**Definitions.**
* FRHM = √(δθᵀ I(θ*) δθ).
* D_dyn = ‖y(θ* + δθ) − y(θ*)‖₂ / σ over the 240 entries.
* ‖Δy‖ below means ‖y(θ* + δθ) − y(θ*)‖₂ over the same entries.

**I(θ*).** G4's `I_s_ref` for G4P (tangent-linear at L3), read from
`manifest/g4.json`.
* sha256 of the 9×9 float64 C-order bytes:
  `19a1671d65f7cafb34ea1b4c259f9e2480084a4e79c78e4a6310d913f6d90200`.
* sha256 of `g4.json` at set-up: `4e9f7670374f911331eb161698c591af85eab6e50a3cd9a08f5e045583c5df79`.
* The scorer refuses a different I.

**Propagator for D_dyn: scipy `expm_multiply` at L3 (33,45,33,23).** This is
`helios_ref/expm_ind.py`, the method G4 validated as X_ind for G4P:
* E_ind_y = 8.45e-13 against TL at L3;
* its FD Jacobian passed G4.0b, with E_ind_J_max = 2.12e-7.

Measured cost, from G4 manifests (`wall_s_this_process`):

| Method | G4 runs | Wall per run (s) | Median (s) |
|---|---|---|---|
| expm_multiply, `G4P_expmfd_L3_*` | 18 | 1,880–2,373 | 2,359 |
| Chebyshev, `G4P_fd_L3_*` | 198 | 2,195–6,981 | 4,420 (upper quartile 5,716) |

* The expm runs took 1,880–1,888 s with 3 concurrent jobs and about 2,360 s
  with 4 (`logs/g4_driver.log`).
* The Chebyshev runs ran under the heavier G4 load.
* At equal load, expm is about 2× cheaper per run. Its throughput rose only
  from 5.7 to 6.1 runs/h going from 3 to 4 concurrent jobs, so it is
  memory-bandwidth bound.

**y(θ*) for Stage A: G4's `G4P_expm_L3` run is reused**, because its settings
are identical:
* the same function, `populations_expm`;
* model G4P at θ*, basis L3, |S2⟩, dt_out = 1 fs, K = 120;
* `ONENORMEST_SEED` 20261124, 2 BLAS threads, helios env;
* the arithmetic sources `expm_ind.py`, `fock.py`, `model.py`, `units.py`
  and `scripts/g3/common.py` are unchanged since commit 5f5f171, which is
  before that run.

Its npz sha256 is `53ccc564d09ead670fa4d63b8df22da0f9e7d58632de688a5c9a0ad63c77df08`,
and the scorer checks it. A 2 fs smoke test of the repeat job in the
scratchpad (not a G5 result) reproduced it bit for bit.

**Directions.**
* All 8 × 200 δθ are generated now by `scripts/g5/make_directions.py`.
* For scale index k = 0…7, in the registered order 1e-4 … 3e-1:
  - rng = numpy `default_rng(20261120 + k)`;
  - g = rng.standard_normal((200, 9)), in one call;
  - u = g / ‖g‖ row-wise, which is uniform on the unit sphere;
  - δθ = ε_k s ⊙ u, with s_i = |θ*_i|. No G4P parameter is 0, so the 0.01
    rule is unused.
* The file is written with a byte-deterministic zip writer (fixed timestamps,
  no compression).
* **g5_directions.npz sha256 `5895c3482b5a3e59c7602a269018a38fb8573704fc00a6469a3c7c01668d3e57`.**
* `tests/gate/test_g5_setup.py` regenerates the file from the seeds and
  requires identical bytes and this sha256.

**Statistics.** Per scale, over its 200 directions:
* Spearman ρ(FRHM, D_dyn) is `scipy.stats.spearmanr`, with average ranks for
  ties.
* **Bootstrap:** 2000 resamples. The seed, which R1 does not name, is fixed
  now at **20261120**:
  - a fresh `default_rng(20261120)` for each scale;
  - idx = rng.integers(0, 200, size=(2000, 200)), in one call;
  - ρ on each resample;
  - 95% CI = numpy percentiles 2.5 and 97.5 (default linear).
* The median of FRHM/D_dyn.

**Stages.**
* **Stage A (scored): ε = 1e-4 and 3e-4.**
  - 400 directions, run locally with expm_multiply.
  - Scored as soon as they finish, into `manifest/g5_stageA.json`.
  - The G5 verdict is the Stage A verdict.
* **Stage B (descriptive): the other 6 scales.**
  - 1,200 directions, run on an A100 by the GPU path below.
  - Scored by the same `g5_score.py` into `manifest/g5_stageB.json`.
  - Gives the breakdown scale over all 8 scales.
  - No Stage B number can change the Stage A verdict.
* **The Table 1 rerun is deferred.** It is not run or registered under R5.

**Precision check (Stage A; BLOCK rule).**
* **Noise floor** = max(a, b):
  - (a) ‖y_rep − y_G4‖₂, where y_rep is one repeat of the same expm job at θ*
    (`G5_expm0_rep`);
  - (b) ‖y_expm(L3) − y_expm(L4)‖₂ from G4's `G4P_expm_L3` and
    `G4P_expm_L4` manifests, = **7.82e-8** (max abs 2.62e-8).
* (b) is the basis error of y itself. Most of it cancels in Δy, so using it
  is conservative.
* The smallest ‖Δy‖ at ε = 1e-4 is reported against the floor.
* If **any** of the 400 scored directions has ‖Δy‖ < 100 × floor (≥ 7.82e-6),
  Stage A is **BLOCKED**, not FAIL.

**Chebyshev spot-check (scored; BLOCK rule).**
* The ε = 1e-4 directions with fixed indices 0, 20, …, 180 are also run with
  the matrix-free Chebyshev reference at L3 (`helios_ref/cheb.py`). The
  settings are exactly those of G4's FD runs: step 1 fs, the θ* bounds of
  `g4_G4P_tl_L3_dt1.0.json`, and the cut |J_k| < 1e-15.
* D_cheb = ‖y_cheb(θ* + δθ) − y_cheb(θ*)‖₂ / σ.
  - y_cheb(θ*) comes from one extra plain Chebyshev run at θ* (`G5_cheb0`).
  - G4 has no plain Chebyshev θ* run: the TL run's ψ block uses the TL term
    cut.
* Bar: |D_expm − D_cheb| / D_cheb ≤ 1e-3 for all 10, or Stage A is
  **BLOCKED**.
* This is the independent-integrator part of rule 0.3′(ii) for D_dyn. expm
  and Chebyshev share no assembly or propagation code.
* The basis part is inherited from G4, label (b): G4.0b gives J at L3 equal
  to L4 within 9.82e-7 per column, so D_dyn's basis error at small ε is about
  1e-6 relative, far inside the ±1 % window. No new bar.

**Stage A verdict.**
* **PENDING** while any job is missing.
* **BLOCKED** if the precision check or the spot-check fails.
* Otherwise **PASS** iff ε = 1e-4 and 3e-4 each have ρ ≥ 0.99, CI lower
  bound ≥ 0.98, and median ratio in [0.99, 1.01] (the R1 bars).
* Otherwise **FAIL**, and the cause is diagnosed before anything else (R1).

**Execution.**
* **Pattern:** the G4 driver pattern (`scripts/g5/driver.py`, `scripts/g5/runs.py`):
  - per-job manifests `manifest/g5_<tag>.json` with the helios env record
    (rule 0.8);
  - data and 30-min checkpoints in `benchmark_data/g5/`, with fingerprint =
    arguments, threads, env, and sha256 of the arithmetic sources and of the
    direction file;
  - a job killed by a signal resumes from its checkpoint; an error exit is
    not retried.
* **Jobs (412):**
  - `G5_cheb0`;
  - the 5 GPU-validation directions;
  - `G5_expm0_rep`;
  - the 10 Chebyshev spot-checks;
  - the remaining 395 expm directions.

  This is a priority order only.
* **Memory gate (as G4):** MemAvailable − (memory still to be claimed by
  running jobs) − estimate ≥ 1,536 MB. The estimates are 1.15 × the largest
  measured G4 maxrss for the same job type: 1,065 MB for expm (925.5 MB
  measured) and 571 MB for Chebyshev (496.4 MB measured).
* **Concurrency, chosen now:**
  - nproc = 16 (Ryzen 7 7735HS, 8 cores × 2 threads); at set-up 8.9 GB
    available of 15.2 GB, with 3.0/4.1 GB swap in use.
  - **Cap: 7 jobs × 2 BLAS threads.** expm is single-threaded sparse
    work, so this is about 7 busy cores, leaving 1 for the desktop and the
    1-thread GPU-path test.
  - 7 × 1,065 MB + 1,536 MB ≈ 9.0 GB, which is the RAM available now.
  - More jobs would add memory risk for little speed (see the 3 → 4 job
    throughput above).
* **Launch:** `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1 setsid nohup
  systemd-inhibit --what=sleep:shutdown:idle --mode=block <helios python> -B
  scripts/g5/driver.py`, with a timestamped stdout log.
* **At the end**, the driver runs `g5_score.py stageA` and `render_report.py`.

**GPU path for Stage B (pre-registered; used for no number until validated).**
* **Code:** `helios_ref/cheb_jax.py`, a JAX FP64 (`jax_enable_x64`) port of
  `cheb.py`'s matrix-free propagator. It keeps:
  - the same Kronecker-structured H·ψ ([W0 | W1…] on the electronic index,
    exact single-mode Q elements, harmonic diagonal);
  - the same spectral bounds (the G4P TL L3 θ* bounds, as every Stage A
    Chebyshev run);
  - the same term cut, with coefficients computed by the same numpy and scipy
    code as `cheb.py`;
  - the same 1 fs step.

  It is batched over directions with a leading batch axis and per-direction
  electronic matrices. The batch size is set from free GPU memory, at about
  14 states of 2,254,230 complex128 values (about 36 MB each) per direction.
* **Not reused:** `~/GIT_REPOS/HELIOS/helios/jaxprop.py`. It builds dense H
  and dense `expm`, which is impossible at dim 2,254,230.
* **Environment.** Rule 0.8 cannot hold for this path, because the Colab
  runtime is not the helios env. That exception applies to Stage B only,
  which is descriptive.
  - **Local CPU-JAX:** a venv layered on helios (`~/venvs/helios-jax`:
    Python 3.11.15, numpy 1.26.4, scipy 1.17.1, **jax 0.6.2 / jaxlib 0.6.2**,
    the newest JAX that resolves with numpy 1.26.4), limited to 1 core.
  - **Colab:** `jax[cuda12]==0.6.2`.
  - Every GPU-path manifest records Python, numpy, scipy, jax, jaxlib,
    device, GPU name, driver, CUDA, the git commit and the directions sha256.
  - `merge_stageB.py` checks these records and hashes in place of
    `load_manifest`.
* **Validation, bars fixed now.** It runs first on CPU JAX locally, then again
  on the GPU before any Stage B direction:
  - **V1.** y_jax(θ*) at L3 against helios_ref Chebyshev (`G5_cheb0`):
    max abs over the 240 entries ≤ **1e-10**.
  - **V2.** Three saved G4 FD runs, chosen now: `G4P_fd_L3_r0_p0_p`,
    `G4P_fd_L3_r4_p4_m` and `G4P_fd_L3_r8_p8_p`. Their θ is recomputed from
    their manifests, and y_jax is compared with their npz populations: max
    abs ≤ **1e-10** each.
  - **V3.** Five Stage A directions, ε = 1e-4 with indices 0, 40, 80, 120 and
    160. D_jax = ‖y_jax(θ* + δθ) − y_jax(θ*)‖₂/σ against D_expm:
    |D_jax − D_expm|/D_expm ≤ **1e-3** each.
  - If any check fails, the GPU path is not used, and the report says why.
  - The reference numbers for the GPU rerun go in `manifest/g5_gpu_ref.npz`,
    with the sha256 of every source npz. That file holds populations only,
    from `G5_cheb0`, the 3 G4 FD runs, the 5 expm directions and G4's expm
    y(θ*). It is written once those runs exist.
* **Stage B run:** `scripts/g5/run_stageB_gpu.py`, driven by
  `notebooks/g5_stageB_A100.ipynb`. It:
  - checks out a pinned commit;
  - verifies the directions sha256;
  - reruns V1–V3 on the GPU and stops if any fails;
  - then runs the 1,200 Stage B directions in resumable chunks, writing
    per-chunk npz files and manifests to Google Drive.
* **Stage B D_dyn** uses y_jax(θ*) from the same GPU run.
* **Merge:** `scripts/g5/merge_stageB.py` checks every hash and the
  validation record, then runs `g5_score.py stageB`.
* **Breakdown scale** (R1, descriptive): the smallest ε over all 8 scales,
  with Stage A from expm and Stage B from the GPU, at which the median ratio
  leaves [0.9, 1.1] or ρ < 0.9.

### G5 addendum R5a (2026-11-30, user instruction) — execution on PARAM Rudra, Chebyshev as registered

Written before any PARAM Rudra run and before any G5 number is scored. It
**changes no bar**: the R1 bars, the precision BLOCK rule (100 × floor), the
spot-check bar (1e-3) and the breakdown rule are as above. Where R5 and R5a
differ, R5a governs.

**What changes.**
* **Propagator for D_dyn: the reference matrix-free Chebyshev at the G4P L3
  rung (33,45,33,23)**, as G5 was originally registered: `helios_ref/cheb.py`
  with exactly G4's FD-run settings (step 1 fs, the θ* bounds of
  `g4_G4P_tl_L3_dt1.0.json`, cut |J_k| < 1e-15). This is `scripts/g5/runs.py
  cheb`, unchanged. It is used for all 8 × 200 directions, both stages.
* **Execution moves to PARAM Rudra**, host `paramrudra.bose.res.in` (login
  nodes login02/login03), SLURM partition `cpu` (Xeon Gold 6240R, 48 cores
  and 192 GB per node), account `param_old_account`. One array of 1,600
  tasks, one direction per task, 2 cores, 3 GB and 8 h per task,
  `OMP/OPENBLAS/MKL_NUM_THREADS=2`, at most 96 concurrent tasks. Task i is
  scale i // 200, direction i % 200, so the scored scales come first.
  Checkpoints every 30 min as in R5; a requeued task resumes.
* **Unchanged from R5:** model and observable (exactly G4P: |S2⟩|0000⟩,
  T_F = 120 fs, Δt = 1 fs, y = (P_S1, P_S2)(t_k), k = 1…120, σ = 0.01);
  I(θ*) = `I_s_ref` from `manifest/g4.json` (float64 sha256
  `19a1671d65f7cafb34ea1b4c259f9e2480084a4e79c78e4a6310d913f6d90200`; g4.json
  sha256 `4e9f7670374f911331eb161698c591af85eab6e50a3cd9a08f5e045583c5df79`,
  checked unchanged today); the directions file `manifest/g5_directions.npz`
  (sha256 `5895c3482b5a3e59c7602a269018a38fb8573704fc00a6469a3c7c01668d3e57`);
  the statistics, with the bootstrap seed **20261120**.
* **y(θ*) for D_dyn** is `G5_cheb0` run on PARAM Rudra (`runs.py cheb0`),
  replacing G4's expm y(θ*).
* **Laptop R5 runs** (`G5_cheb0`, `G5_cheb_s0_d000`, `_d020`, `G5_expm0_rep`,
  `G5_expm_s0_d000…d160`, the CPU-JAX validation) are kept as records. The
  local driver was stopped on 2026-11-30 at 01:46 with 8 of 412 jobs done.
  None of them enters a G5 number. The single exception is the laptop
  `G5_cheb0`, which is the parity reference below.
* **The GPU path is not used.** Stage B is the same Chebyshev on PARAM Rudra,
  so rule 0.8 holds for both stages.

**Environment (rule 0.8 on PARAM Rudra).** Prefix
`/home/param_user/wordson/env`, which `provenance.py` accepts as a
second helios prefix. It mirrors the laptop helios env: conda for Python
3.11.15, then the same pip wheels (numpy 1.26.4 and scipy 1.17.1 with their
bundled OpenBLAS, pytest 9.1.1, PyYAML 6.0.3, matplotlib 3.10.9; torch
2.5.1 CPU wheel for the torch test). The gate pytest suite must pass there
inside a SLURM job. The code on the cluster is `git archive` of a committed
HEAD. `GIT_COMMIT` and `CODE_SHA256SUMS` stand in for `.git`, so manifests
still carry `git_commit` and `git_worktree_clean`.

**Parity check (before the array; STOP rule).** One small SLURM job
recomputes y(θ*) (`G5_cheb0`) and the G4P FD runs `G4P_fd_L3_r0_p0_p` and
`G4P_fd_L3_r4_p4_m` with G4's own `scripts/g4/runs.py fd`. Each must match
its laptop value (laptop `G5_cheb0`; the G4 FD npz) to **max abs ≤ 1e-12**
over all 121 × 2 populations. If any does not, the hardware changed the
numbers: nothing is launched, and this is reported. Record:
`manifest/g5_param_parity.json`.

**Precision check (BLOCK rule, bar unchanged).** Noise floor = max(a, b):
* (a) ‖y_rep − y_cheb0‖₂, where y_rep is one re-run of y(θ*) on PARAM Rudra
  (`G5_cheb0_rep`, the same job);
* (b) = 7.82e-8, as in R5.

The smallest ‖Δy‖ at ε = 1e-4 is reported against the floor. If any of the
400 scored directions has ‖Δy‖ < 100 × floor, Stage A is **BLOCKED**.

**Independent-integrator spot-check (BLOCK rule, bar unchanged).** The roles
of R5 are swapped. The ε = 1e-4 directions 0, 20, …, 180 are also run with
scipy `expm_multiply` at L3 (`runs.py expm`), together with one expm y(θ*)
(`runs.py expm0`, tag `G5_expm0_rep`), all on PARAM Rudra (an 11-task
array). D_expm = ‖y_expm(θ* + δθ) − y_expm(θ*)‖₂/σ. If |D_expm − D_cheb| /
D_cheb > 1e-3 for any of the 10, Stage A is **BLOCKED**.

**Account (2026-12-01, user-approved).** The account `param_old_account` has a
SLURM billing limit of 0 (QOS GrpTRESMins billing=0, 2,578,520 used), so every
submission under it is refused (`QOSGrpBillingMinutes`). No G5 job ran under
it. the PI approved the group account **`iiser_kolkata`** on 2026-12-01 at
00:21 (WhatsApp), with submission through the group's `sbatch` wrapper
(`~/.bashrc`, which feeds project 1 = `iiser_kolkata` to
`/home/apps/snapshots/i_sbatch`). Every G5 job therefore runs under
`iiser_kolkata`. Every option is an `#SBATCH` line in the job script, and the
job is submitted as `sbatch <script> 1`. The wrapper passes only the script
path, so arrays and throttles are `#SBATCH` lines too: main array `%88`,
expm spot-check array `%8`, at most 96 concurrent. PARAM Rudra's MaxArraySize is 1001, so the 1,600-task array is two arrays of
800 (`array.sbatch`, tasks 0–799; `array_b.sbatch`, tasks 800–1599), both named `g5_cheb` with
`--dependency=singleton`, so the second starts only after the first has ended. Each submission and its
method are logged in `~/wordson/JOBS.txt`. This changes no bar.

**Layout change (2026-12-01, user-approved): exclusive nodes.** The first
launch ran one direction per array task, 2 CPUs each, many tasks per node:
* arrays 260924 (tasks 0–799) and 261013 (tasks 800–1599), the expm array
  260915, and the resubmission 261032.

On PARAM Rudra, whenever one of our jobs ended, every other task of ours on
that node was killed by SIGKILL in the same second (state FAILED, exit 0:9,
no SLURM or OOM message, MaxRSS about 470 MB of 3 GB):

| Node | Our job that ended | Our tasks killed |
|---|---|---|
| rbcn122 | 260924_85 at 01:19:36 | 15 |
| rbcn090 | 260924_26 and _28 at 01:30:21 | 22 |
| rbcn117 | 260924_52 at 01:30:46 | 23 |
| rbcn016 | 260924_22 at 01:30:50 | 23 |
| rbcn040 | 260915_0 at 01:39:07 | 23 (7 expm, 16 Chebyshev) |

The cause is the site's job-end cleanup, which kills all processes of the
job's Unix user on the node. The account is shared, so every task is the same
user.
* No other job of this user ran after 00:00 on 2026-12-01, so no other group
  job was affected.
* The four jobs were cancelled at 01:59.
* 7 runs finished: G5_cheb_s0_d016, d022, d026, d028, d052, d085 and
  G5_expm0_rep. Each npz sha256 was checked against its manifest. d016 wrote
  its manifest and npz completely and was killed while exiting.
* 67 Chebyshev and 7 expm runs had 30-min checkpoints. They resume.
* The logs are `logs/param_run1/`.

**The relaunch is the launch.** It is not the one allowed resubmission,
because the cause was the site cleanup and not our code. The resubmit-once
rule still applies to real failures.

New layout:
* `scripts/g5/param/node.sbatch` takes one whole node (`--exclusive`, 24 ×
  2 CPUs, 1,536 MB per CPU, 6 h). It runs items 48j…48j+47 of
  `worklist.txt` as `srun` steps, 24 at a time, each with 2 CPUs and 3 GB,
  and waits for all of them. No job of ours therefore ends while our own work
  is still running on its node, and no two of our jobs share a node.
* `worklist.txt` lists the 10 expm spot-check directions, then the 1,600
  Chebyshev tasks in task order, so the scored scales come first.
* There are 34 node jobs, in batches of 4 (`%4`), all named `g5_node` with
  `--dependency=singleton`. At most 4 nodes run at once, which is 96
  directions.
* At most 2 batches (8 array elements) are queued or running at once.
  SLURM sets no job-count limits on `iiser_kolkata` (`GrpJobs`,
  `GrpSubmitJobs`, `MaxJobsPU` and `MaxSubmitJobsPU` are all unlimited). The
  reported group policy is 12 running jobs, 15 nodes and 24 queued, and the
  group had 14 running jobs at 02:05. Our ≤ 8 keeps the group within 24
  queued + running.
* Submission is unchanged: the group wrapper, logged in `JOBS.txt`.

This changes no bar and no arithmetic.

**Outputs.** Cluster manifests are copied back to `manifest/g5_param/`, and
their npz files to `benchmark_data/g5_param/`. The sha256 of each npz is
checked against its manifest. `g5_score.py stageA | stageB | final` writes
`g5_stageA.json`, `g5_stageB.json` and `manifest/g5.json`. `g5.json` holds
the Stage A verdict, all scales, the breakdown scale, and the 5 directions
per scale with the largest |log(FRHM/D_dyn)| (descriptive).

---

## G6 — I_γγ at γ* = 0

Steps: state how γ enters H in (i) the current `core/hamiltonian.py`,
(ii) the old 30 May `hamiltonian.py` (bytecode) used by `wavepacket3d`, and
(iii) the published pyrazine and butatriene models (cited). Then compute
I_γγ at γ* = 0 with methods 1 and 2 of G4 for the cases: (a) |S2⟩,
populations; (b) |S1⟩; (c) (|S1⟩ + |S2⟩)/√2; (d) a vibrationally excited
start along the coupling mode, both |1⟩ and a coherent displaced state
(displacement 1.0); (e) a non-population observable, Re ρ_12(t) and the
autocorrelation |⟨ψ0|ψ(t)⟩|².

Classification rule:
* "Exact zero" means the tangent-linear |∂y/∂γ| ≤ 1e-12 · max|∂y/∂λ| **and**
  the FD estimate decreases as O(h²) or reaches round-off over the sweep.
  Otherwise the case is nonzero.
* If ∂H/∂γ|_{γ=0} ≡ 0 in the implemented parameterisation, the result is a
  **parameterisation artefact** and is labelled so.
* If ∂H/∂γ|_{γ=0} ≠ 0 and only some cases vanish, the mechanism is
  identified and demonstrated by breaking it (for example breaking the
  symmetry and showing I_γγ become nonzero).

Pre-registered hypothesis, label (c), **to be tested, not assumed**: with
off-diagonal γ Q_c² σ_x (Q_c the b1g coupling mode), H at γ = 0 commutes
with Π = (Q_c → −Q_c) ⊗ σ_z, while Q_c² σ_x anticommutes with σ_z. Then
∂⟨A⟩/∂γ = 0 for Π-even observables A whenever ψ0 is a Π eigenstate:
predicted zero for (a), (b) and (d)-|1⟩; nonzero for (c), (d)-coherent and
Re ρ_12.

### G6 set-up R7 (2026-12-01, user instruction) — written before any G6 run

This fills in what §G6 (R1) leaves open. It changes no G6 bar or rule: the "exact zero" rule, the
parameterisation-artefact rule, the mechanism rule and the label-(c) hypothesis are R1's. Code:
`helios_ref/g6ext.py`, `scripts/g6/` (`g6common.py`, `runs.py`, `generator_check.py`, `g6_score.py`). Pytest:
`tests/gate/test_g6_setup.py`.

**Model.**
* G4P (pyrazine G3a, Worth, Meyer & Cederbaum 1996, the G4/G5 model) at θ*, plus
  γ · Q_c² ⊗ σ_x with Q_c = ν10a (the b1g coupling mode) and γ* = 0.
* Q_c² uses the exact single-mode matrix elements of `fock.py` (`q2_op`), not the square of the truncated Q.
  ∂H/∂γ = σ_x ⊗ Q_c² for every γ.
* θ has 10 entries, enumerated explicitly: G4P's 9 (E_S1, E_S2, κ_S1/κ_S2 on 6a, 1 and 9a, λ on 10a) and
  γ_nu10a = 0.0. No "nonzero parameters only" helper is used; a pytest asserts the list.
* Basis and propagation: G4P's s_ref, L3 = (33, 45, 33, 23), with Chebyshev steps of 1 fs.
* Time grid, σ and window are identical to G4P: t_k = 1…120 fs, σ = 0.01 in the absolute units of each
  observable.
* Spectral bounds: computed once per rung as the union over γ ∈ {−0.03, 0, +0.03} at θ*, and used by every G6
  run on that rung. The extreme eigenvalues of H₀ + γV are concave/convex in γ, so this union bounds every
  |γ| ≤ 0.03; a pytest checks this on a small basis.

**Generator check (R1 step 1)**, run by `scripts/g6/generator_check.py` before any propagation, written to
`manifest/g6_generator.json`:
* (i) **Current `core/hamiltonian.py`.** `build_H(Q, E_s, kappa, lam)` has no γ: it is read from the h5 file by
  `load_params` and never enters H. So ∂H/∂γ ≡ 0. Under R1, any I_γγ = 0 from this code is a
  **parameterisation artefact**.
* (ii) **Old 30 May bytecode** (`_ham30.pyc`, `build_H_KDC_general`). The bytecode is run in an isolated
  subprocess, and a central difference in γ is compared with Q_j² on the off-diagonal: the coupling is
  Σλ Q_j + Σγ Q_j², so γ enters linearly and ∂H/∂γ = Q_j² σ_x ≠ 0. This is not an artefact. In the old
  frozen-nuclei propagators it is evaluated at fixed sampled Q, and it vanishes at Q = 0 (the G1 root cause).
* (iii) **Published models.**
  * Pyrazine: Worth et al. 1996, Eq. (10), and Schneider & Domcke 1988, Eq. (1), have no quadratic term.
  * Hahn & Stock 2001, Eqs. (17)–(18), have only diagonal quadratic terms, γ₁₀ₐ⁽¹⁾ = γ₁₀ₐ⁽²⁾ = −0.0180 eV, and
    S1–S2 coupling λq₁₀ₐ only.
  * Butatriene cation: Cattarius et al. 2001 use linear, quadratic and bilinear couplings. Whether an
    off-diagonal torsion² term appears in their tables is not verified here, label (c).
  * Selection rule, (a) given the D2h assignments: B3u × B2u = B1g, and Q_10a² is ag, so an off-diagonal
    Q_c² coupling is symmetry-forbidden. The same holds for the butatriene X̃/Ã pair with the au torsion.
  * In the published models, γ (off-diagonal) is therefore a forbidden term, not a parameter. Added as a
    parameter, as here, its generator is nonzero.
* (iv) **The G6 model.** ∂H/∂γ = σ_x ⊗ Q_10a² ≠ 0, checked against `fock.py`'s W2 assembly. So no G6 zero
  can be a parameterisation artefact. If some cases vanish, the mechanism is to be identified and
  demonstrated by breaking it (R1).

**Cases.**

| case | start | observable y(t_k), k = 1…120 |
|---|---|---|
| (a) | \|S2⟩\|0000⟩ | P_S1, P_S2 (240 entries; the G4P y) |
| (b) | \|S1⟩\|0000⟩ | P_S1, P_S2 |
| (c) | (\|S1⟩ + \|S2⟩)/√2 ⊗ \|0000⟩ | P_S1, P_S2 |
| (d1) | \|S2⟩ ⊗ \|1⟩₁₀ₐ\|000⟩ (one quantum in ν10a) | P_S1, P_S2 |
| (d2) | \|S2⟩ ⊗ coherent state on ν10a with ⟨Q₁₀ₐ⟩ = 1.0 (α = 1/√2; `fock.py` construction, renormalised after truncation) ⊗ \|000⟩ | P_S1, P_S2 |
| (e1) | \|S2⟩\|0000⟩ | Re ρ₁₂(t), ρ₁₂ = Σ_v c_S1,v c*_S2,v (120 entries) |
| (e2) | \|S2⟩\|0000⟩ | \|⟨ψ₀\|ψ(t)⟩\|² (120 entries) |

Cases (a), (e1) and (e2) share the same propagations. Every run records P, ρ₁₂ and ⟨ψ₀|ψ⟩ at every t_k.

**Methods.**
* **TL (G4 method 2).** The augmented generator from each start, with all 10 columns, at L3 and a 1 fs step,
  with the k²-weighted series cut. The derivatives of ρ₁₂ and of the autocorrelation come from the same
  tangent block (formulas in `g6ext.py`, checked by pytest against a dense augmented exponential and FD).
* **FD (G4 method 1).** Central differences in γ at absolute steps h ∈ {1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5,
  1e-5, 3e-6, 1e-6, 3e-7, 1e-7} eV. γ* = 0, so R4's zero rule (1e-6 eV at every sweep point) would give no
  sweep; R1's G6 rule needs one, so the R4 step values are used as absolute eV steps. The FD uses plain
  Chebyshev at L3 with the same bounds: 5 starts × 11 × 2 = 110 propagations.

**The "exact zero" rule (R1), made operational.**
* TL part (R1, verbatim): max|∂y/∂γ|_TL ≤ 1e-12 · max|∂y/∂λ|_TL, with the same case and observable, λ on 10a.
* FD part, "decreases as O(h²) or reaches round-off over the sweep":
  * (α) round-off: max|y(+h) − y(−h)| ≤ 1e-12 at every h; or
  * (β) O(h²): the LS slope of log₁₀ max|J_FD(h)| on log₁₀ h over the three largest h is ≥ 1.8, and the
    round-off condition holds for every h ≤ 1e-5.
* "Exact zero" iff both parts hold; otherwise the case is "nonzero" (R1).
* If the TL part and the FD part disagree, the case is recorded as **TL/FD inconsistent**: a method failure,
  diagnosed, with nothing adjusted.
* For nonzero cases, method validation uses the G4.2 bar on the γ column:
  min_h max|J_FD(h) − J_TL| / max|J_TL| ≤ 1e-5.

**Pre-registered predictions, label (c), to be tested.** Π = (Q_c → −Q_c) ⊗ σ_z. A pytest checks that
ΠH(γ)Π = H(−γ) exactly, and that the (a), (b) and (d1) starts are Π eigenstates while the (c) and (d2) starts
are not.
* Zero: (a), (b) and (d1) (R1).
* Nonzero: (c), (d2) and (e1) (R1).
* **(e2), stated now:** **zero**. The amplitude derivative is
  ∂⟨ψ₀|ψ(t)⟩/∂γ = −(i/ħ)∫⟨ψ₀|U(t−s) V U(s)|ψ₀⟩ ds, with V = Q_c²σ_x Π-odd. U(s)ψ₀ stays in ψ₀'s Π sector,
  V maps it to the other sector, U(t−s) keeps it there, and the overlap with ψ₀ vanishes. Equivalently, the
  projector |ψ₀⟩⟨ψ₀| is Π-even.

**Symmetry-breaking quantification (descriptive; the F3/F5 "prescribe" result).** For each nonzero case:
* I_γγ = Σ_k(∂y/∂γ)²/σ²;
* the CRB on γ, both γ-only (1/I_γγ) and multiparameter (1/Schur complement over the other 9, pseudo-inverse
  rcond 1e-10 for the E-sum null direction);
* the design-gain ratio CRB(a + case)/CRB(a), with I(a + case) = I(a) + I(case) (independent data). If (a) is
  exact zero, CRB(a) = ∞ and the ratio is 0.

**Quadratic onset (descriptive; conjecture G2).** Case (a) at γ* = s ∈ {1e-3, 3e-3, 1e-2, 3e-2} eV, using the TL
γ column. Report I_γγ(s), and the LS slope of log I_γγ on log s; "∝ s²" iff the slope is in [1.8, 2.2]. By Π,
y(γ) = y(−γ) for Π-symmetric starts, so the sign of γ is invisible and only |γ| shows at second order.

**Basis check (descriptive).** For each start, TL γ and λ columns at L4 (42, 57, 42, 29) with a 0.5 fs step,
compared with L3.

**Parity STOP rule (as R5a).** Before the main runs, plain Chebyshev at γ = 0 from |S2⟩ (the G6 code and G6
bounds) is compared with G4P y(θ*) (`manifest/g5_param/g5_G5_cheb0.json`). Max abs ≤ 1e-12, or stop and report.

**Verdict (`scripts/g6/g6_score.py`, written before any result).**
* BLOCKED if the parity check fails.
* FAIL if any case is TL/FD inconsistent, or a nonzero case misses the 1e-5 FD/TL agreement.
* Otherwise PASS.
* Each case is reported as CONFIRMED or CONTRADICTED against its prediction. A contradiction is diagnosed and
  nothing is adjusted. Labels: classifications (b); the Π mechanism (a) where it applies; the predictions
  were (c).

**Execution.** PARAM Rudra under the R5a rules: account iiser_kolkata, group wrapper, exclusive whole-node jobs,
at most 4 nodes in total (with the R6 job), checkpointed (`benchmark_data/g6/ckpt`), `--requeue`.
1. A set-up job: bounds for L3 and L4, then the parity run.
2. After parity passes: 124 work items in 3 node jobs (5 TL L3 all-column runs, 5 TL L4 γ/λ runs, 4 onset TL
   runs and 110 FD runs), each item an srun step of 2 CPUs.

---

## G7 — Lean

`lake build` in `frhm_LEAN`, log saved to `benchmark/logs/lake_build_gate.log`.
PASS = exit status 0 with no `error:` lines. Record the theorem statements
that compiled, and whether they formalise the γ² parameterisation or a real
mechanism (compared against the G6 classification). No proof fixing.
