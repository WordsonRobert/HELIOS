"""R4: split-operator box and grid for the G4S (SO2 singlet subset) model from the standing
R3b rule (REGISTRATION.md 0.7). Model and initial state only. Writes manifest/g4_box_G4S.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

sys.path.insert(0, str(c.BENCH / "scripts"))
import box_rule_r3b as r3b  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402


def main():
    require_helios()
    f = c.g4s()
    res = r3b.rule(f.base, f.init_state, "G4S")
    res.update({"script": "scripts/g4/box_g4s.py", "rule": "R3b (REGISTRATION.md 0.7)"})
    res.update(record())
    (c.BENCH / "manifest/g4_box_G4S.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("E0_initial_state", "E_cap", "V_min_lower_adiabatic", "box", "npts",
                                          "npts_big", "grid_points", "grid_points_big")}, indent=1))


if __name__ == "__main__":
    main()
