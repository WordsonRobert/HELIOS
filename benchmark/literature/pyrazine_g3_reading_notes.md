# G3 reading notes — pyrazine S2 decay sources (read 2026-11-23)

All quotes were read from the PDFs the user put in `benchmark_data/literature/`
on 2026-11-23. Page numbers are journal page numbers.

## Inventory of the 14 supplied files

| File | Paper | Qualifies for G3? |
|---|---|---|
| `PDF.js viewer6.pdf` | Worth, Meyer, Cederbaum, JCP 105, 4412 (1996), doi:10.1063/1.472327 | **Yes (G3a).** Table I gives a 4-mode model; Fig. 7 gives its S2 population, with values in the text. |
| `PII_ 0009-2614(88)80034-4 …pdf` (scanned) | Schneider, Domcke, CPL 150, 235 (1988), doi:10.1016/0009-2614(88)80034-4 | **Yes (G3b).** Table 1 gives a 3-mode model; Fig. 5 gives its exact P2(t), with the long-time limit in the text. |
| `PDF.js viewer.pdf` | Hahn, Stock, PCCP 3, 2331 (2001), doi:10.1039/b100168j | No. Table 1 gives a 4-mode, 5-state model with γ, but the paper shows only photoelectron spectra (Figs. 3, 4), no population. |
| `PDF.js viewer2.pdf` (scanned) | Stock, Domcke, J. Phys. Chem. 97, 12466 (1993) | No. Fig. 4 shows exact P2(t), but the parameters are "given in ref 43" (p. 12467), not in the paper, and the start is a 20-fs pump pulse rather than impulsive. |
| `PDF.js viewer3.pdf` (scanned) | Woywod, Domcke, Sobolewski, Werner, JCP 100, 1400 (1994) | Not needed (ab initio PES; source of later parameters). |
| `PDF.js viewer4.pdf` | Stock, Woywod, Domcke, Swinney, Hudson, JCP 103, 6851 (1995) | No. Resonance Raman spectra only. |
| `PDF.js viewer5.pdf` | Raab, Worth, Meyer, Cederbaum, JCP 110, 936 (1999) | No. 24-mode model; spectra only for its 4-mode comparison (Fig. 2). |
| `PDF.js viewer7.pdf` | Mai, Marquetand, González, JCP 140, 204302 (2014) | SO2, not pyrazine. |
| `PDF.js viewer8.pdf` | Cattarius, Worth, Meyer, Cederbaum, JCP 115, 2088 (2001) | Butatriene cation, not pyrazine. |
| `PDF.js viewer9.pdf` | Suzuki, Fuji, Horio, Suzuki, JCP 132, 174302 (2010) | Experiment (TRPEI). Context only. |
| `Full observation … 044306_1_online.pdf` + `044306_1_supplements.zip` | Horio et al., JCP 145, 044306 (2016), doi:10.1063/1.4955296 | Experiment. Context only. |
| `Benchmarking … d3cp03964a.pdf` + `d3cp03964a1_suppl.pdf` | Gómez, Spinlove, Worth, PCCP 26, 1829 (2024) | Ethene/DMABN/fulvene, not pyrazine. |

## G3a — Worth, Meyer, Cederbaum 1996

* **Model.** Table I, p. 4414: "Parameters for the 4-mode system Hamiltonian,
  taken from Krempl et al. (Ref. 4). All values are in eV." Eq. (10), p. 4414:
  H = Σ_V (ω_V/2)(−∂²/∂Q_V² + Q_V²) + [[−Δ,0],[0,Δ]] + Q_10a [[0,λ],[λ,0]]
  + Σ_{T=6a,1,9a} Q_T [[κ_T^(1),0],[0,κ_T^(2)]]. Values are in
  `pyrazine_g3_tables.json`. The text says the 2Δ is "the difference in energy
  between the two states at Q0".
* **Initial state.** §III C, p. 4418: "The initial wave function is the
  vibrational ground state for the S0 potential energy surface … At the start
  of the calculation this function is then placed on the S2 surface."
* **Primitive basis.** p. 4418: Hermite DVR with "32, 42, 32 and 22
  functions" for ν10a, ν6a, ν1, ν9a, so "the population of the end points
  remained less than 1×10⁻⁶". "all propagations were made for 120 fs".
* **Convergence.** §IV A, p. 4418:
  * Multi-packet MCTDH with 7, 12, 6, 5 (S1) and 7, 11, 5, 4 (S2) SPFs is
    "a total of 4060 configurations". Its autocorrelation "agrees completely
    with that from the exact numerical calculations of Krempl et al."
  * A smaller set, 6, 10, 5, 4 / 6, 7, 4, 3 (1704 configurations), shows "Only
    minor deviations … becoming more significant at longer times" (p. 4419).
    "This latter, smaller set of single-particle functions were then used to
    describe the system in all the following calculations which use the
    multi-packet formalism."
  * **Not stated:** whether Fig. 7's full line (4-mode system) came from the
    4060- or the 1704-configuration run. Label (c).
* **Target statements.** §IV B 3, p. 4421: "The population of the S2
  diabatic state with respect to time … is shown in Fig. 7. The full line is
  that for the 4-mode system … In the isolated system, the population
  decreases rapidly from 1 to about 0.14 over a period of 50 fs. Between 70
  and 100 fs the population rises again, to a value of 0.48, after which it
  falls back to below 0.2. The population of the S1 state mirrors this curve."
  Fig. 7 caption, p. 4424: "Population of the S2 state with time for the
  pyrazine 4-mode system (full line), …". Axis 0–120 fs.

## G3b — Schneider, Domcke 1988

* **Model.** Eq. (1a,b), p. 236, and Table 1, p. 237: "The corresponding
  parameters of ref. [14] are included in parentheses for comparison. All
  quantities are in eV." Only the unparenthesised values are this paper's
  model.
* **Initial state and observable.** p. 239: "we assume that the S2 state is
  populated at t = 0 by excitation from the vibrationless S0 state with an
  ideally short laser pulse, yielding |Ψ(0)⟩ ∝ |φ2⟩|0,0,0⟩ (5)",
  "P2(t) = ⟨Ψ(t)|φ2⟩⟨φ2|Ψ(t)⟩ (6)".
* **Method.** p. 239: "To obtain fully converged results for the vibronic
  spectrum … we have to choose N10a = 21, N1 = 16, N6a = 26". The time
  dependence is solved "directly in the finite-dimensional vibronic
  configuration space using a finite-differences method". **Not stated:**
  whether the time-dependent run used the same N. Label (c).
* **Target statement.** p. 241: "the population probability P2(t) defined
  in eq. (6) is shown for the first 600 fs. The population of the S2 state
  exhibits a slightly oscillatory rapid initial decay on a timescale of
  several 10 fs, followed by strong recurrences … For times larger than
  600 fs (not shown in fig. 5) P2(t) is found to fluctuate statistically
  around its long-time limit of ≈0.3."

## Observations (c), not used for anything

* Hahn & Stock 2001's Table 1 has ν1 κ = −0.0470 / −0.2012. Worth's is
  +0.0470 / +0.2012. A sign flip of one tuning mode's κ on both states is
  the reflection Q1 → −Q1, which leaves populations from a symmetric start
  unchanged. Their ν10a frequencies also differ (0.1133 against 0.0936), and
  Hahn & Stock include γ. These are different models.
