#!/bin/bash
# Laptop: copy the R6 (G4S scaling) and R7 (G6) outputs back from PARAM Rudra and verify every npz by sha256.
#   manifests -> benchmark/manifest/ (g4_G4S_r6so_*.json, g6_G6_*.json)
#   npz       -> $HELIOS_DATA/g4/ and $HELIOS_DATA/g6/ (default the Expansion drive's benchmark_data)
# sha256 is computed on PARAM first (sha256sum on the login node, a light command) and compared with the local copy;
# g6 manifests also carry data_sha256, which is checked as well.
# Usage: fetch_phase1.sh <rsync wrapper> <ssh wrapper>
set -euo pipefail
RS=$1; SSH=$2
BENCH=$(cd "$(dirname "$0")/../../.." && pwd)
LD=${HELIOS_DATA:-/media/wordson22/Expansion/projects2/benchmark_data}
S=/scratch/param_user/wordson/g5_data
mkdir -p "$LD/g4" "$LD/g6"
"$RS" -a --include='g4_G4S_r6so_*.json' --include='g6_G6_*.json' --exclude='*' \
     param:/home/param_user/wordson/benchmark/manifest/ "$BENCH/manifest/"
"$RS" -a --include='G4S_r6so_*.npz' --exclude='*' param:$S/g4/ "$LD/g4/"
"$RS" -a --include='G6_*.npz' --exclude='*' param:$S/g6/ "$LD/g6/"
"$SSH" "cd $S/g4 && sha256sum G4S_r6so_*.npz; cd $S/g6 && sha256sum G6_*.npz" > "$BENCH/logs/phase1_remote_sha256.txt"
python3 - "$BENCH" "$LD" <<'PY'
import hashlib, json, sys
from pathlib import Path
bench, ld = Path(sys.argv[1]), Path(sys.argv[2])
remote = dict(reversed(l.split()) for l in (bench / "logs/phase1_remote_sha256.txt").read_text().splitlines() if l.strip())
ok = bad = 0
for name, h in sorted(remote.items()):
    sub = "g4" if name.startswith("G4S_") else "g6"
    p = ld / sub / name
    got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    m = bench / "manifest" / (("g4_" if sub == "g4" else "g6_") + name.replace(".npz", ".json"))
    mh = json.loads(m.read_text()).get("data_sha256") if m.exists() else None
    if got == h and (mh is None or mh == h) and m.exists():
        ok += 1
    else:
        bad += 1; print("MISMATCH or missing:", name, got, h, mh)
print(f"phase1 fetch: {ok} npz with matching sha256 (remote = local = manifest where recorded), {bad} bad")
sys.exit(1 if bad else 0)
PY
