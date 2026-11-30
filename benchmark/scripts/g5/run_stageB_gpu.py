"""G5 Stage B on a GPU (REGISTRATION.md R5). Run from benchmark/ in a checkout of the pinned commit, with
jax[cuda12]==0.6.2. Every session:

  1. checks HEAD == --commit and a clean tracked tree, and the direction file sha256 against R5;
  2. reruns V1-V3 on this GPU against manifest/g5_gpu_ref.npz and STOPS (exit 2) if any fails;
     -> <out>/sessions/<session>/validation.json, y_val.npz (y_jax(theta*) of this session, used for D_dyn);
  3. runs the 1,200 Stage B directions (scales 3e-4 < eps: indices 2..7, 200 each) in 20 fixed chunks of 60,
     each in sub-batches of B; a chunk is written as <out>/chunks/chunk_XX.npz + chunk_XX.json (sha256,
     session, commit, env, wall) via temporary files and rename; a chunk whose json and npz already match is
     skipped, so a disconnected session resumes at the next chunk.

  --timing   compile, run ONE sub-batch of B Stage B directions (nothing written), print the projected hours.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402
import gpu_path as gp  # noqa: E402

CHUNK = 60


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_atomic_npz(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return sha(path)


def write_atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def make_prop(B):
    """Compile at batch B; on device out-of-memory halve B and retry."""
    while True:
        try:
            p = gp.Propagator(B)
            tc = p.compile()
            return p, tc
        except Exception as e:                                   # XlaRuntimeError RESOURCE_EXHAUSTED
            if "RESOURCE_EXHAUSTED" not in str(e) and "out of memory" not in str(e).lower() or B == 1:
                raise
            print(f"batch {B} does not fit ({type(e).__name__}); trying {B // 2}", flush=True)
            B //= 2


def run_batch_safe(prop, thetas):
    while True:
        try:
            return prop, prop.propagate(thetas)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" not in str(e) or prop.B == 1:
                raise
            print(f"batch {prop.B} ran out of memory; recompiling at {prop.B // 2}", flush=True)
            prop, _ = make_prop(prop.B // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder (Google Drive)")
    ap.add_argument("--commit", required=True, help="the pinned commit")
    ap.add_argument("--batch", default="auto")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()

    env = gp.env_record()
    if env["git_commit"] != a.commit:
        sys.exit(f"HEAD {env['git_commit']} != pinned {a.commit}")
    if not env["git_worktree_clean"]:
        sys.exit("tracked files differ from the pinned commit")
    if g.sha256_file(g.DIR_FILE) != gp.DIRECTIONS_SHA256:
        sys.exit("direction file sha256 differs from R5")
    if not env["x64"]:
        sys.exit("jax_enable_x64 is off")
    print(json.dumps(env, indent=1), flush=True)
    D = g.load_directions()
    B, mem = gp.auto_batch(CHUNK) if a.batch == "auto" else (int(a.batch), {"note": "set by hand"})
    prop, tc = make_prop(B)
    print(f"batch {prop.B} (memory {mem}); compile {tc:.1f} s; {prop.info}", flush=True)

    pts = gp.stageB_points(D)
    if a.timing:
        t0 = time.time()
        prop, _ = run_batch_safe(prop, [p[2] for p in pts[:prop.B]])
        tb = time.time() - t0
        nb = -(-len(pts) // prop.B) + 1                            # + the validation batch
        print(f"TIMING: one batch of {prop.B} directions took {tb:.1f} s ({tb / prop.B:.2f} s per direction); "
              f"projected Stage B total {nb * tb / 3600:.2f} h on {env.get('nvidia_smi')}", flush=True)
        return

    out = Path(a.out)
    session = time.strftime("%Y%m%d_%H%M%S")
    sd = out / "sessions" / session
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    sd.mkdir(parents=True, exist_ok=True)

    # ---- 2. validation on this GPU (R5 V1-V3)
    vp = gp.val_points(D)
    t0 = time.time()
    prop, Y = run_batch_safe(prop, [th for _, th in vp])
    yj = {lab: Y[i] for i, (lab, _) in enumerate(vp)}
    ysha = write_atomic_npz(sd / "y_val.npz", labels=np.array([l for l, _ in vp]), pops=Y,
                            thetas=np.array([th for _, th in vp]))
    res = gp.compare(yj)
    res.update({"session": session, "commit": a.commit, "env": env, "batch": prop.B, "compile_s": tc,
                "wall_s": time.time() - t0, "y_val_sha256": ysha, "cheb_info": prop.info,
                "directions_sha256": gp.DIRECTIONS_SHA256})
    write_atomic_json(sd / "validation.json", res)
    print(json.dumps({k: res[k] for k in ("V1", "V2", "V3", "pass")}, indent=1), flush=True)
    if not res["pass"]:
        print("GPU VALIDATION FAILED: the GPU path is not used (R5). Stopping.", flush=True)
        sys.exit(2)

    # ---- 3. Stage B chunks
    nchunks = -(-len(pts) // CHUNK)
    for c in range(nchunks):
        cj, cn = out / "chunks" / f"chunk_{c:02d}.json", out / "chunks" / f"chunk_{c:02d}.npz"
        if cj.exists() and cn.exists() and json.loads(cj.read_text())["sha256"] == sha(cn):
            print(f"chunk {c:02d}: done earlier", flush=True)
            continue
        part = pts[c * CHUNK:(c + 1) * CHUNK]
        t0 = time.time()
        prop, P = run_batch_safe(prop, [p[2] for p in part])
        s = write_atomic_npz(cn, scale=np.array([p[0] for p in part]), dir=np.array([p[1] for p in part]),
                             theta=np.array([p[2] for p in part]), pops=P)
        write_atomic_json(cj, {"chunk": c, "file": cn.name, "sha256": s, "n": len(part), "session": session,
                               "commit": a.commit, "directions_sha256": gp.DIRECTIONS_SHA256, "batch": prop.B,
                               "wall_s": time.time() - t0, "env": env})
        print(f"chunk {c:02d}/{nchunks - 1}: {len(part)} directions, {time.time() - t0:.0f} s", flush=True)
    print("STAGE B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
