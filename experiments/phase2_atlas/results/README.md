# Phase 2 results — NONE YET

**No numbers in this folder are results. Nothing here has been run.**

Expected artefacts once Phase 2 runs (per cell, written by the driver, never by hand):
- `cells/<molecule>/<observable>/<init>/<window>/<noise>.json` — FIM, spectrum, rank, CRB SDs, provenance
- `atlas_table.csv` — one row per cell (rank, smallest/largest eigval, named null directions)
- `fig_atlas_heatmap.png` — rank per molecule × observable, one panel per window

Placeholder table (filled only by `run_atlas.py`):

| molecule | observable | init | window | rank / P | null directions |
|---|---|---|---|---|---|
| pyrazine_4mode_wmc1996 | diabatic_pops | S2×|0⟩ | 0–200 fs | — | — |
| so2_lvc_mrcisd_plasser2019 | diabatic_pops | ¹B1×|0⟩ | 0–700 fs | — | — |
