# Plasser et al. 2019: reading notes for G2 (not a registration)

**Source read in this session.** F. Plasser, S. Gómez, M. F. S. J. Menger,
S. Mai, L. González, *Phys. Chem. Chem. Phys.* 2019, **21**, 57–69,
doi:10.1039/C8CP05662E.

- **Copy:** version of record, CC BY 3.0, from the Loughborough figshare
  record 9391028, file `Plasser - 2018 PCCP - LVC Surface Hopping.pdf`.
- **md5:** `81adbaf58a2bc72497ec8f27c7ed7006`. It matches the repository
  listing.
- **Stored at:**
  `/media/wordson22/Expansion/projects2/benchmark_data/literature/plasser2019/`.
  The text was extracted with `pdftotext -layout`.
- **Page numbers:** journal page = PDF page + 56.

**ESI: read (supplied by the user, 2026-11-23).** Stored next to the paper:
- `c8cp05662e2_suppl.pdf` (5 pages, md5 `9005644e924bffd294759439fe455539`):
  Tables S1–S4, section S5. Text in `esi.txt` (`pdftotext -layout`).
- `c8cp05662e1_suppl.zip` (md5 `fc454db7bb56221184df849fab9b3e3b`): research
  data per figure, extracted to `esi_zip/`. `Fig4/` holds the SHARC-format
  parameter files for both models and the population curves of every panel of
  Fig. 4, including `pop_diab_MCTDH-SD.out` = Fig. 4(f), the G2 target run.
- The user also supplied the publisher PDF of the paper (md5
  `4cb6b37b4a04e828ff2eb8be36bc562b`). The quotes below are from the figshare
  VoR read earlier.

## Verbatim quotes

**The two target numbers.** MCTDH, LVC(MR-CISD), p. 64 (PDF p. 8), §3.1:

> "The MCTDH results computed using the LVC(MR-CISD) potentials are presented
> in Fig. 4(f). In this case, the 1B1/1A2 inversion occurs after 11.5 fs and
> the triplet yield after 700 fs amounts to 31%."

The other methods quote different numbers. These must not be confused with
the targets:

* **SHARC on-the-fly MR-CIS, Fig. 4(a), p. 63:** "making 1A2 the dominant
  state character already after 10 fs … after 700 fs the total triplet
  population amounts to 55%."
* **SHARC/LVC(MR-CIS), Fig. 4(b), p. 63:** "The initial inversion between the
  1B1 and 1A2 characters occurs at exactly 10 fs. … after 700 fs only 38%
  triplet population is reached."
* **MCTDH/LVC(MR-CIS), Fig. 4(c), p. 63:** "the triplet yield is somewhat
  lowered (only 27% after 700 fs)."
* **SHARC/LVC(MR-CIS), NAC-parallel rescaling, Fig. 4(d), p. 64:** "the
  triplet population after 700 fs is raised to 61%".
* **SHARC/LVC(MR-CISD), Fig. 4(e), p. 64:** "the 1B1/1A2 inversion happens
  somewhat slower and the populations are equal only after 15 fs owing to the
  fact that the magnitude of the λ value coupling these two states is reduced
  from 0.20 eV to 0.15 eV (cf. Tables S1 and S2, ESI†). Otherwise the
  dynamics is very similar, giving 38% triplet population after 700 fs."
* **Lévêque et al., ref. 44, p. 64:** "a triplet yield of about 30% after
  700 fs is reported" (a different, extended model).

**Set-up** (p. 62, PDF p. 6, §2.6):

> "For MCTDH,30 the vibrational ground state wavefunction was promoted to the
> diabatic 1B1 state and the dynamics was propagated for 700 fs using 10
> single particle functions per normal mode, each expressed through 32
> Legendre polynomials."

> "4 singlet and 3 triplets states were considered in the dynamics"

This sentence is in the surface-hopping paragraph. The paper does not state
the MCTDH state count separately.

**Population definition** (p. 63):

> "To be able to compare results between SHARC and MCTDH we use the diabatic
> (spectroscopic) representation,39 i.e., we expand the time-dependent
> electronic wavefunctions in terms of the electronic states of the symmetric
> equilibrium geometry using a procedure described in more detail in ref. 43."

Fig. 4 caption: "Time evolution of the diabatic singlet and triplet state
populations of SO2 …".

**Not stated in the paper:**
- how the triplet M_s components are summed into "triplet yield";
- any MCTDH convergence or precision statement;
- the MCTDH integrator tolerances;
- an uncertainty on 11.5 fs or 31%.

These may be in the ESI or ref. 43. They are not quoted here, because I have
not read them.

**Electronic structure** (p. 61, §2.6):

> "(i) … [MR-CIS(6,6)/VDZP] following ref. 43, and (ii) MR-CI with single and
> double excitations using a larger (12,9) active space and a polarized
> triple-ζ basis set75 [MR-CISD(12,9)/VTZP]."

**Parameter tables.** The main text has only Table 1 (vertical energies).
Every LVC parameter is in the ESI: "(see Tables S1–S4, ESI†)" (p. 62), and
"cf. Tables S1 and S2" (p. 64). That implies MR-CIS in S1 and MR-CISD in S2,
which I have **not verified**.

**Table 1** (p. 62), vertical excitation energies in eV, with oscillator
strengths in parentheses, as printed:

| State | MR-CIS | MR-CISD |
|---|---|---|
| S1 ¹B1 | 4.463 (0.0029) | 4.227 (0.0055) |
| S2 ¹A2 | 4.848 | 4.595 |
| S3 ¹B2 | 6.805 (0.0931) | — |
| T1 ³B1 | 3.650 | 3.350 |
| T2 ³B2 | 4.478 | 4.211 |
| T3 ³A2 | 4.627 | 4.356 |

## Local files vs the paper

* **`molecules/so2_3state/data/so2_3state_kdc.h5`.**
  - Its attributes say `method = MR-CIS(6,6)/ANO-RCC-VDZP` and
    `source = … ESI Table S1`.
  - E_s = (4.462792, 4.847730, 6.805345) eV agrees with the **MR-CIS** column
    of Table 1 to its 3 printed decimals.
  - λ_b2(1B1–1A2) = 0.199193 eV agrees with the paper's "0.20 eV" for MR-CIS.
  - So it is the **MR-CIS model, not the MR-CISD model** the target numbers
    belong to.
  - It is singlet-only (3 states, γ = 0).
* **`molecules/so2_3state/data/so2_soc_mrcis.h5`.** Attributes say
  `MR-CIS(6,6)/ANO-RCC-VDZP` and `ESI Table S3`, with 8 SOC elements. This is
  also **MR-CIS**.
* **The element-by-element diff against the ESI cannot be done**, because the
  ESI is not read.

## A candidate that is NOT the ESI (not used)

`sharc/examples/SHARC_LVC/{V.txt, LVC.template}` (SHARC checkout, commit
bbd8db8) is an SO2 LVC model: 4 singlets including S0, 3 triplets, SOC,
atomic units.

Converting its ε values with 1 Eh = 27.211386245988 eV (CODATA 2018) gives:
- singlets 4.2267, 4.5951 and 8.4039 eV;
- triplets 3.3499, 4.2109 and 4.3563 eV;
- λ(¹B1–¹A2, mode 9) = −0.1513 eV.

The singlet and triplet energies match the **MR-CISD** column of Table 1 to
its printed precision, and the λ value matches the text's "0.15 eV".

It is therefore probably the LVC(MR-CISD) model. But it is a software example
file, not the paper's ESI. Under the brief's hard rule it is **not** used as
literature data unless the user approves that, or supplies the ESI for a
diff.

## ESI findings (2026-11-23)

Every number below is in `manifest/g2_esi_diff.json` (script
`scripts/g2/esi_diff.py`). The PDF tables are transcribed in
`literature/plasser2019_esi_tables.json`.

**Fig4/README (zip), verbatim:**
> pop_diab_MCTDH-SD.out ** Dynamics using MCTDH/LVC(MR-CISD) (f)
> ** Columns: Time (fs) | S0 | S1 | S2 | S3 | T1 | T1 | T1 | T2 | T2 | T2 | T3 | T3 | T3
> Params_MR-CISD LVC(MR-CISD) parameters

**PDF tables against the zip parameter files** (a): every element agrees to
the printed precision.
* Table S2 against `Params_MR-CISD/LVC.template`: 23 ε/κ/λ elements. Max
  |diff| is 4.98e-7 eV (under half a last printed digit) when converted with
  SHARC's own 27.211396132 eV/Eh (`sharc/bin/SHARC_LVC.py:57`). With CODATA
  (scipy 1.17.1, 27.211386245981) 7 elements are off by up to 3.3e-6 eV. So the
  PDF tables were made from these files with SHARC's constant. Neither table nor
  template has a term the other lacks.
* Table S4 against the template's `SOC R` (×219474.6): max |diff| is
  3.0e-5 cm⁻¹. There is no `SOC I` block, so the SOC matrix is real.
  It is exactly symmetric, and the singlet–singlet block is zero.
* Table S1 and S3 against `Params_MR-CIS`: also agree, with the same pattern.
* Frequencies: `V0.txt` gives 518.7500, 1165.1700 and 1405.2400 cm⁻¹, against
  the ESI's 518.75, 1165.17 and 1405.24. The V0 file is identical for both
  models.
* **Mode identity, from V0's normal-mode vectors** (b):
  - mode 7 (518.75 cm⁻¹) = bend (angle changes, bonds do not);
  - mode 8 (1165.17) = symmetric stretch;
  - mode 9 (1405.24) = antisymmetric stretch, the b2 mode that carries every λ.
  The κ columns "κ1a1, κ2a1" of S1/S2 correspond to modes 7 and 8; that is the
  only assignment under which all 23 elements match.
  - **Typo in the ESI:** the footnote labels the frequencies "ω1a1, ω1a2,
    ω1a1".
  - **Mislabel in the local file:** `so2_3state_kdc.h5` has
    `mode_labels = ['1a1_sym_stretch', '2a1_bend', …]`, which swaps bend and
    stretch. This is a label error only; its values match S1.
* **Basis typo:** the Table S4 caption says MR-CISD(12,9)/ANO-RCC-**VDZP**,
  while Table S2 and the main text say VTZP. Recorded as printed.

**Local files against the ESI** (a):
* `so2_3state_kdc.h5`: its 10 values match Table S1 **exactly** (MR-CIS).
* `so2_soc_mrcis.h5`: its 8 elements match Table S3 exactly. But Table S3 has
  23 nonzero elements, and 15 are missing from the local file:
  - every triplet–triplet SOC (±49.62, ±52.71, ±17.69 cm⁻¹);
  - ¹A1–³B2(−) = 1.04;
  - ¹B2–³A2(0) = 0.01;
  - ¹B2–³B1(+) = −0.01.

  Both local files are MR-CIS, so neither is used for G2.
* SHARC example `sharc/examples/SHARC_LVC/LVC.template`: **identical** to the
  ESI `Params_MR-CISD` model (Δ = 0 in ω, W0 and W1, in Hartree).

**Published MCTDH/LVC(MR-CISD) curve, Fig. 4(f)** (a, read off the file):
- 1401 rows on a 0.5 fs grid from 0 to 700 fs, printed to 5 decimals;
- the norm stays within [0.99997, 1.00002];
- P(¹A2) first exceeds P(¹B1) at the **11.5 fs** sample: (0.51747, 0.47480)
  at 11.0 fs and (0.48608, 0.50597) at 11.5 fs. Linear interpolation puts the
  crossing at 11.34 fs.
- The sum of the 9 triplet columns at 700 fs is **0.31127**. It ranges over
  0.311–0.316 in 690–700 fs and over 0.303–0.316 in 650–700 fs.
- The S0 and S3 columns are 0.00000 throughout.
- **Cross-check, Fig. 4(c)** (MCTDH/LVC(MR-CIS)): the 9-column sum at 700 fs
  is 0.26739, against the text's "27%". Both models therefore confirm that
  "triplet yield" means the sum over all 9 triplet components (b).

**Initial state** (b): p. 62 says the MCTDH spectra were "shifted by the
zero-point energy of 0.1915 eV", and Σ ω/2 for V0 gives 0.191504 eV. So "the
vibrational ground state" is the ground state of V0, i.e. |0,0,0⟩ centred at
Q = 0. It is not the S0 diabat, which is displaced in this model (footnote b of
Table S2).

## Ref. 43 and SHARC manual (read 2026-11-23, for R2a diagnostics D1 and D3)

**Ref. 43:** S. Mai, P. Marquetand, L. González, *J. Chem. Phys.* 2014, **140**,
204302, doi:10.1063/1.4875036 (DOI from Crossref).
* **Copy read:** arXiv:1302.1438v2, the submitted version, which OpenAlex
  lists as the only open copy. md5 `907e2a89e0e9a6244c1b31aa8fcbf3d1`, stored
  in `benchmark_data/literature/mai2014_ref43/`.
* **Not read:** the version of record, which is paywalled.
* **No MCTDH:** the extracted text contains no occurrence of "MCTDH",
  "multiconfiguration" or "multi-configuration". The paper is SHARC surface
  hopping only. So it gives no MCTDH primitive basis, grid ranges, DVR or SPF
  count.
* **Spectroscopic basis** (p. 3), verbatim: "the overlap matrix S … also
  allows to transform the coefficients into a diabatic reference basis, which
  can be chosen to coincide with the 'spectroscopic' states", via
  c_spec(t_i) = S(spec,0) Π S(t_{j−1},t_j) U(t_i) c_diag(t_i).
* **M_s summation** (p. 7), verbatim: "For simplicity, the populations of the
  three MS components of each triplet state were summed up."

**D1 sources searched.**
* Paper p. 62: "10 single particle functions per normal mode, each expressed
  through 32 Legendre polynomials". No range is given.
* ESI PDF: nothing on MCTDH.
* ESI zip: no MCTDH input. The only header is
  `#/home/sandra/for_felix/my_version/SO2_CISD/SO2/auto`.
* Ref. 43: no MCTDH.

So D1 is **NOT EVALUABLE**: the primitive grid ranges are stated nowhere.

**SHARC manual** (local `sharc/doc/SHARC_Manual.pdf`, md5
`74cfe2b3691b2c56e5ea09ba295c4393`, 2021 build):
* **§6.9.1 (pp. 80–81).** "LVC.template Contains the state-specific
  information: ε_i, κ_i(n), λ_j(m,n), η_mn … for multiplets ε_i, κ_i(n), and
  λ_j(m,n) are shared between the multiplet components, whereas in the SOC and
  dipole moment matrices the multiplet components need to be considered
  explicitly."
* **§8.16, eqs (8.84)–(8.88), p. 159.** V = V0·1 + W; V0 = Σ ω_i/2 Q_i²;
  W_αα = ε_α + Σ κ_i(α) Q_i; W_αβ = η_αβ + Σ λ_i(αβ) Q_i.
* **Eq. (8.90).** η_αβ = H^MCH_αβ(Q = 0).
* **The manual's example template is the ESI MR-CIS file.** It has the same
  ε(1,2) = 0.1640045037 and SOC R element −1.086e−04. But the example also
  shows a `SOC I` block, which neither ESI template contains.
* **Writer rule** (`sharc/bin/create_LVCparam.py:79, 253–283`): a `SOC I`
  block is written only if some |Im η| > 1e-5 Eh (`pthresh = 1.e-5**2`). An
  absent block therefore bounds every omitted imaginary part at ≤ 1e-5 Eh
  (2.2 cm⁻¹). This is the local checkout's writer, not necessarily the 2018
  one, so it is label (c).
