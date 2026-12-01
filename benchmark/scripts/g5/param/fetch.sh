#!/bin/bash
# Laptop: copy PARAM Rudra outputs back (R5a). Manifests -> benchmark/manifest/g5_param/,
# npz -> $HELIOS_DATA/g5_param/ (default /media/.../benchmark_data/g5_param), then check each npz sha256
# against its manifest (G4 FD manifests carry no data_sha256: sha256 recorded by param_parity.py).
# Usage: fetch.sh <rsync wrapper>   (rsync with the strict, retrying ssh transport)
set -euo pipefail
RS=${1:-rsync}
BENCH=$(cd "$(dirname "$0")/../../.." && pwd)
LD=${HELIOS_DATA:-/media/wordson22/Expansion/projects2/benchmark_data}/g5_param
mkdir -p "$BENCH/manifest/g5_param" "$LD"
"$RS" -a --include='g5_G5_*.json' --include='g4_G4P_fd_L3_r0_p0_p.json' --include='g4_G4P_fd_L3_r4_p4_m.json' \
     --exclude='*' param:/home/param_user/wordson/benchmark/manifest/ "$BENCH/manifest/g5_param/"
"$RS" -a --include='G5_*.npz' --exclude='*' param:/scratch/param_user/wordson/g5_data/g5/ "$LD/"
"$RS" -a --include='G4P_fd_L3_r0_p0_p.npz' --include='G4P_fd_L3_r4_p4_m.npz' --exclude='*' \
     param:/scratch/param_user/wordson/g5_data/g4/ "$LD/"
python3 - "$BENCH/manifest/g5_param" "$LD" <<'PY'
import hashlib, json, sys
from pathlib import Path
man, data = Path(sys.argv[1]), Path(sys.argv[2])
ok = bad = 0
for m in sorted(man.glob("g5_G5_*.json")):
    d = json.loads(m.read_text())
    p = data / Path(d["data"]).name
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == d["data_sha256"]:
        ok += 1
    else:
        bad += 1; print("SHA256 MISMATCH or missing npz:", m.name)
print(f"fetched: {ok} manifests with matching npz sha256, {bad} bad")
sys.exit(1 if bad else 0)
PY
