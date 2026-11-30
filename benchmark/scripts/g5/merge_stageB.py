"""Merge the Stage B GPU outputs back and score them (REGISTRATION.md R5). Run in the helios env:

  python -B scripts/g5/merge_stageB.py --src <local copy of the Drive folder> --commit <pinned commit>

Checks, all required:
  * every chunk json: commit == --commit, directions sha256 == R5, npz sha256 == the json's, and its session
    has a validation.json with pass == True, the same commit, and a y_val.npz whose sha256 matches;
  * the 1,200 Stage B (scale, direction) pairs appear exactly once, each with the registered theta;
Then copies the chunk and session files to benchmark_data/g5/stageB/ (sha256 rechecked after the copy),
writes manifest/g5_stageB_chunks.json and runs g5_score.py stageB -> manifest/g5_stageB.json.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402
import gpu_path as gp  # noqa: E402

from helios_ref.provenance import record, require_helios  # noqa: E402

DEST = g.DATA / "stageB"


def main():
    require_helios()
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    src = Path(a.src)
    D = g.load_directions()
    want = {(k, d): D["theta_star"] + D["dtheta"][k, d] for k in g.STAGE_B for d in range(g.N_DIR)}

    sessions = {}
    for vj in sorted(src.glob("sessions/*/validation.json")):
        v = json.loads(vj.read_text())
        yv = vj.parent / "y_val.npz"
        ok = (v["pass"] and v["commit"] == a.commit and v["directions_sha256"] == gp.DIRECTIONS_SHA256
              and yv.exists() and g.sha256_file(yv) == v["y_val_sha256"])
        sessions[v["session"]] = {"pass": bool(ok), "dir": vj.parent, "V1": v["V1"], "V2": v["V2"], "V3": v["V3"],
                                  "gpu": v["env"].get("nvidia_smi"), "jax": v["env"]["jax"],
                                  "cuda": v["env"].get("cuda_version")}
    chunks, seen, errors = [], {}, []
    for cj in sorted(src.glob("chunks/chunk_*.json")):
        c = json.loads(cj.read_text())
        cn = cj.parent / c["file"]
        s = sessions.get(c["session"])
        if c["commit"] != a.commit or c["directions_sha256"] != gp.DIRECTIONS_SHA256:
            errors.append(f"{cj.name}: commit or directions differ")
        if not cn.exists() or g.sha256_file(cn) != c["sha256"]:
            errors.append(f"{cj.name}: npz missing or sha256 differs")
            continue
        if s is None or not s["pass"]:
            errors.append(f"{cj.name}: session {c['session']} has no passing GPU validation")
        z = np.load(cn)
        for k, d, th in zip(z["scale"], z["dir"], z["theta"]):
            key = (int(k), int(d))
            if key in seen:
                errors.append(f"{key} appears twice ({seen[key]}, {cj.name})")
            seen[key] = cj.name
            if key not in want or not np.array_equal(th, want[key]):
                errors.append(f"{key}: theta differs from the registered direction")
        chunks.append((c, cn))
    missing = [k for k in want if k not in seen]
    if missing:
        errors.append(f"{len(missing)} Stage B directions missing, e.g. {missing[:3]}")
    if errors:
        sys.exit("merge refused:\n  " + "\n  ".join(errors[:40]))

    DEST.mkdir(parents=True, exist_ok=True)
    idx = {"script": "scripts/g5/merge_stageB.py", "registration": "R5", "commit": a.commit,
           "directions_sha256": gp.DIRECTIONS_SHA256, "chunks": [], "sessions": {}}
    used = sorted({c["session"] for c, _ in chunks})
    for sid in used:
        s = sessions[sid]
        dst = DEST / f"y_val_{sid}.npz"
        shutil.copy2(s["dir"] / "y_val.npz", dst)
        idx["sessions"][sid] = {k: v for k, v in s.items() if k != "dir"} | {"y_val_file": dst.name,
                                                                            "y_val_sha256": g.sha256_file(dst)}
    for c, cn in chunks:
        dst = DEST / cn.name
        shutil.copy2(cn, dst)
        if g.sha256_file(dst) != c["sha256"]:
            sys.exit(f"{dst}: sha256 changed in the copy")
        idx["chunks"].append({"file": dst.name, "sha256": c["sha256"], "session": c["session"], "n": c["n"]})
    idx["gpu"] = "; ".join(sorted({str(idx["sessions"][s]["gpu"]) for s in used}))
    idx["gpu_validation"] = {"pass": all(idx["sessions"][s]["pass"] for s in used), "sessions": used}
    idx.update(record())
    (g.MAN / "g5_stageB_chunks.json").write_text(json.dumps(idx, indent=1))
    print(f"merged {len(chunks)} chunks from {len(used)} session(s); scoring", flush=True)
    r = subprocess.run([sys.executable, "-B", "scripts/g5/g5_score.py", "stageB"], cwd=g.BENCH)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
