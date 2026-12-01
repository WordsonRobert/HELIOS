#!/bin/bash
# Laptop: stage the code for PARAM Rudra (R5a) from a committed HEAD with `git archive` (code only: no logs,
# figures, notebooks, literature, theory/.lake, no npz except the sha256-checked directions file).
# Writes GIT_COMMIT and CODE_SHA256SUMS (read by provenance.py in place of .git). Usage: make_tree.sh <out_dir>
set -euo pipefail
OUT=${1:?out dir}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
git -C "$REPO" diff --quiet HEAD -- benchmark ':!benchmark/logs' ':!benchmark/manifest' ':!benchmark/figures' \
    ':!benchmark/GATE_REPORT.md' || { echo "benchmark code differs from HEAD; commit first"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
git -C "$REPO" archive HEAD benchmark | tar -x -C "$OUT"
B=$OUT/benchmark
rm -r "$B/logs" "$B/figures" "$B/notebooks" "$B/GATE_REPORT.md"   # literature/ (44 KB of tables) is read by tests
find "$B/manifest" -name '*.npz' ! -name g5_directions.npz -delete
rm -f "$B"/manifest/g5_G5_*.json "$B/manifest/g4_G4P_fd_L3_r0_p0_p.json" "$B/manifest/g4_G4P_fd_L3_r4_p4_m.json"
git -C "$REPO" rev-parse HEAD > "$B/GIT_COMMIT"
(cd "$B" && find . -type f ! -path './manifest/*' ! -name GIT_COMMIT ! -name CODE_SHA256SUMS -printf '%P\n' | sort \
   | xargs -d '\n' sha256sum > CODE_SHA256SUMS)
echo "staged $(cat "$B/GIT_COMMIT") in $B: $(wc -l < "$B/CODE_SHA256SUMS") code files, $(ls "$B/manifest" | wc -l) manifest files"
