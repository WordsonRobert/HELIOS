# G3 source search (2026-11-23) — no qualifying source read yet

**Requirement (REGISTRATION.md G3; brief).** A *published* pyrazine model
Hamiltonian is needed. Neither local file may be used:
- `molecules/pyrazine/pyrazine_kdc.h5`, whose `source` attribute says "Hahn &
  Stock, Phys. Chem. Chem. Phys. 3, 2331 (2001)";
- `pyrazine/data/pyrazine_kdc_vcham.h5`, whose source is "VCHAM from
  pyr_vchfit.op".

The source must give both:
1. a full parameter table for a small model (≤ about 4 modes, so that the
   reference propagator can treat it exactly); and
2. a published S2 (diabatic) population curve for that same model, computed
   with an exact or MCTDH method.

**What was read in this session, and why each fails:**

| Paper | Copy read | Why it fails |
|---|---|---|
| T. Grinev, "Coherent quantum control of S2 ↔ S1 internal conversion in pyrazine…" (arXiv:1505.02470; J. Phys. B 48, 174004 (2015)) | md5 db35c31d…, `benchmark_data/literature/g3_candidates/cand_a.pdf` | Uses the 24-mode model through its ref. [12] and mentions "a simplified four-mode model … [9]" only as prior work. No parameter table. |
| M. Kanno et al., arXiv:2102.13617 (J. Chem. Phys. 2021, doi:10.1063/5.0048900) | md5 655a235e…, `cand_b.pdf` | Two-mode ab-initio grid PES, not a published parametric vibronic model. |
| R. J. Gordon, arXiv:1409.6360 | `arxiv_1409.6360.pdf` | Experimental coherent-control paper. No model. |

**Not accessible to automated fetch:**
- doi:10.1063/1.5084961 (403);
- doi:10.1021/acs.jctc.2c01211 (403);
- doi:10.1063/1.3535541 (permission-denied redirect);
- pubs.rsc.org PDFs (403 earlier in this session).

**Not found open access through OpenAlex:** the original small-model papers.
Candidate names to be **verified from the PDF itself**; their contents are not
asserted here:
- Hahn & Stock, PCCP 2001, the source the local h5 claims;
- Schneider & Domcke, Chem. Phys. Lett. 1988;
- Woywod, Domcke, Sobolewski, Werner, J. Chem. Phys. 1994;
- Stock, Woywod, Domcke et al., J. Chem. Phys. 1995.

**Status:** G3 cannot be registered until the user supplies a PDF that
satisfies (1) and (2). This is a stop condition under the brief.

## Resolved (2026-11-23, later the same day)

The user supplied 14 files in `benchmark_data/literature/`. Two qualify:
Worth, Meyer & Cederbaum, JCP 105, 4412 (1996) (G3a), and Schneider & Domcke,
CPL 150, 235 (1988) (G3b). The inventory, with reasons for each file, is in
`pyrazine_g3_reading_notes.md`. G3 is registered as R3 in REGISTRATION.md.
