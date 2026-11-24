"""Benchmark molecule registry.

Each entry records WHERE its parameters come from and WHETHER they have been
transcribed and gate-checked. Rule (project-wide, non-negotiable): no parameter
enters this file unless it was transcribed from the cited paper/ESI and checked
(see benchmark/literature/*.json for the gate's transcriptions). Entries without
transcribed parameters are listed with status "todo" and `load()` refuses them.

Data root for files that cannot live in git (paper PDFs, ESI zips):
    $HELIOS_DATA  (default: ./benchmark_data)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("HELIOS_DATA", ROOT / "benchmark_data"))


@dataclass(frozen=True)
class Entry:
    key: str
    molecule: str
    states_x_modes: str
    citation: str
    doi: str
    status: str          # "gate-validated" | "transcribed" | "todo"
    notes: str = ""


REGISTRY: dict[str, Entry] = {e.key: e for e in [
    Entry("pyrazine_4mode_wmc1996", "pyrazine", "2 x 4",
          "Worth, Meyer, Cederbaum, J. Chem. Phys. 105, 4412 (1996), Table I",
          "10.1063/1.472327", "gate-validated",
          "G3a PASS: S2 population min 0.1383 / peak 0.4843 vs 0.14 / 0.48 (MCTDH)."),
    Entry("pyrazine_3mode_sd1988", "pyrazine", "2 x 3",
          "Schneider, Domcke, Chem. Phys. Lett. 150, 235 (1988), Table 1",
          "10.1016/0009-2614(88)80034-4", "gate-validated",
          "G3b PASS: mean S2 population 600-1200 fs 0.3357 vs ~0.3."),
    Entry("so2_lvc_mrcisd_plasser2019", "SO2", "4 singlets + 3 triplets (SOC) x 3",
          "Plasser, Gomez, Menger, Mai, Gonzalez, PCCP 21, 57 (2019), ESI Params_MR-CISD",
          "10.1039/C8CP05662E", "gate-validated",
          "G2: inversion time PASS (11.349 vs 11.5 fs); triplet yield 0.361 vs published 0.31 "
          "(FAIL, converged; published MCTDH convergence not stated). Needs the ESI zip in $HELIOS_DATA."),
    Entry("butatriene_cation_cattarius2001", "butatriene cation", "2 x up to 18",
          "Cattarius, Worth, Meyer, Cederbaum, J. Chem. Phys. 115, 2088 (2001)",
          "10.1063/1.1384872", "todo", "Transcribe a reduced (<=5-mode) model + register a gate."),
    Entry("ethene_lvc_gsw2024", "ethene (IC model 1)", "LVC (see ESI S1)",
          "Gomez, Spinlove, Worth, PCCP 26, 1829 (2024), ESI S1", "10.1039/D3CP03964A", "todo",
          "Open access; ESI has the quantum-chemistry data defining the Ibele-Curchod models."),
    Entry("dmabn_lvc_gsw2024", "DMABN (IC model 2)", "LVC (see ESI S2)",
          "Gomez, Spinlove, Worth, PCCP 26, 1829 (2024), ESI S2", "10.1039/D3CP03964A", "todo"),
    Entry("fulvene_lvc_gsw2024", "fulvene (IC model 3)", "LVC (see ESI S3)",
          "Gomez, Spinlove, Worth, PCCP 26, 1829 (2024), ESI S3", "10.1039/D3CP03964A", "todo"),
]}


def get(key: str) -> Entry:
    return REGISTRY[key]


def load(key: str):
    """Return a helios_ref VibronicModel for a gate-validated entry."""
    e = REGISTRY[key]
    if e.status != "gate-validated":
        raise RuntimeError(f"{key}: status '{e.status}'. Transcribe from {e.doi} and register "
                           "a gate before using it (no un-sourced parameters, ever).")
    bench = ROOT / "benchmark"
    for p in (bench, bench / "scripts" / "g3"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if key.startswith("pyrazine"):
        import common as g3  # benchmark/scripts/g3/common.py: the registered G3 models
        return g3.load_model("G3a" if key == "pyrazine_4mode_wmc1996" else "G3b")
    if key.startswith("so2"):
        # Same reader + constant as benchmark/scripts/g2/common.py (registered R2), but the
        # path comes from $HELIOS_DATA because the ESI is not redistributed in this repo.
        import scipy.constants as sc
        from helios_ref import sharc_lvc
        tpl = DATA / "literature/plasser2019/esi_zip/ResearchData/Fig4/Params_MR-CISD/LVC.template"
        if not tpl.exists():
            raise FileNotFoundError(f"{tpl} missing: download the Plasser 2019 ESI (doi:{e.doi}).")
        eh_ev = sc.physical_constants["Hartree energy in eV"][0]
        return sharc_lvc.read(tpl).to_model(eh_ev, note="LVC(MR-CISD) SO2, ESI Fig4/Params_MR-CISD")
    raise KeyError(key)
