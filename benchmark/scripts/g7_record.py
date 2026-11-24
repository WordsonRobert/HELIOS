"""G7 (REGISTRATION.md R1): record the `lake build` result in frhm_LEAN. Record only, no proof fixing.
Reads logs/lake_build_gate.log (the registered command) and logs/lake_build_gate_HeliosLean_DIAG.log
(diagnostic: the explicit library target), and the theorem statements from the sources.
Writes manifest/g7.json."""
import json
import re
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))
from helios_ref.provenance import record, require_helios  # noqa: E402

LEAN = BENCH.parent / "frhm_LEAN"


def parse(log):
    s = log.read_text()
    m = re.search(r"EXIT STATUS (\d+)", s)
    return {"log": str(log.relative_to(BENCH)), "exit_status": int(m.group(1)) if m else None,
            "error_lines": len(re.findall(r"^error:|\berror:", s, re.M)),
            "sorry_warnings": len(re.findall(r"declaration uses 'sorry'", s)),
            "warning_lines": len(re.findall(r"^warning:", s, re.M)),
            "nothing_to_build": "Nothing to build." in s,
            "no_default_target_warning": "no targets specified and no default targets configured" in s,
            "build_completed": bool(re.search(r"Build completed successfully \((\d+) jobs\)", s)),
            "modules": re.findall(r"(?:Built|Replayed) (HeliosLean[\w.]*)", s),
            "toolchain": next((ln for ln in s.splitlines() if ln.startswith("Lean (version")), None)}


def theorems():
    out = []
    for f in sorted((LEAN / "HeliosLean").glob("*.lean")):
        lines = f.read_text().splitlines()
        for i, ln in enumerate(lines):
            if ln.startswith("theorem "):
                stmt = [ln]
                j = i + 1
                while j < len(lines) and ":=" not in stmt[-1]:
                    stmt.append(lines[j]); j += 1
                out.append({"file": f"frhm_LEAN/HeliosLean/{f.name}", "line": i + 1,
                            "statement": " ".join(x.strip() for x in stmt).split(":=")[0].strip()})
    return out


def main():
    require_helios()
    reg = parse(BENCH / "logs/lake_build_gate.log")
    diag = parse(BENCH / "logs/lake_build_gate_HeliosLean_DIAG.log")
    lakefile = (LEAN / "lakefile.lean").read_text()
    verdict = "PASS" if reg["exit_status"] == 0 and reg["error_lines"] == 0 else "FAIL"
    out = {"script": "scripts/g7_record.py", "registration": "R1 (G7)",
           "registered_command": "lake build (in frhm_LEAN)", "registered": reg,
           "verdict": verdict,
           "finding_vacuous": bool(reg["nothing_to_build"]),
           "finding_text": ("The registered command built nothing: lakefile.lean declares lean_lib HeliosLean "
                            "without @[default_target], so `lake build` reports 'no targets specified and no "
                            "default targets configured ... Nothing to build.' Exit 0 with no error lines meets "
                            "the R1 bar, but vacuously; the bar is not moved (rule: a badly chosen bar is "
                            "recorded as a finding, the verdict under it stands)."),
           "lakefile_has_default_target": "default_target" in lakefile,
           "diagnostic_explicit_target": {"command": "lake build HeliosLean", **diag,
                                          "label": "diagnostic, not the registered command, not scored"},
           "lean_sources_git_status": subprocess.run(["git", "status", "--porcelain", "frhm_LEAN"], cwd=BENCH.parent,
                                                     capture_output=True, text=True).stdout.strip() or "clean",
           "theorems": theorems(),
           "axioms_DIAG": {"log": "logs/lean_print_axioms_DIAG.log",
                           "lines": [ln for ln in (BENCH / "logs/lean_print_axioms_DIAG.log").read_text().splitlines()
                                     if "depends on axioms" in ln],
                           "sorryAx_used": "sorryAx" in (BENCH / "logs/lean_print_axioms_DIAG.log").read_text()},
           "what_is_formalised": (
               "Schur-type linear algebra for N = 2, N = 3 and general N: a Hermitian δH that commutes with a "
               "set of observable matrices (X/Z for N = 2; X01, X12, X02 for N = 3; adjacent X and Y chains for "
               "general N) equals c·I with c real. It neither formalises the γ² parameterisation nor a "
               "vibronic mechanism: no γ, no nuclear coordinates and no dynamics appear. The step 'Fisher-null "
               "direction ⇔ δH commutes with the observables' is assumed through the hypotheses, not proved, "
               "and the irreducibility hypotheses of fisher_null_N2/N3 are unused (underscore-prefixed). The "
               "content matches the energy-shift null direction that G4 reports descriptively."),
           "G6_comparison": "pending: G6 has not been run, so there is no G6 classification to compare against"}
    out.update(record())
    (BENCH / "manifest/g7.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("verdict", "finding_vacuous")} |
                     {"diag_completed": diag["build_completed"], "diag_errors": diag["error_lines"],
                      "diag_sorry": diag["sorry_warnings"], "n_theorems": len(out["theorems"])}, indent=1))


if __name__ == "__main__":
    main()
