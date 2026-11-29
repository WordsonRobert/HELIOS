#!/usr/bin/env bash
# Refresh the repo snapshot from the working directory (read-only on the source).
# Usage: tools/sync_gate.sh [/path/to/working/HELIOS]   (default ~/projects/HELIOS)
#   benchmark/          <- $SRC/benchmark/            (gate: code, tests, manifests, logs, figures)
#   theory/             <- $SRC/benchmark/theory/     (Lean theory; build outputs excluded)
#   frhm_LEAN/          <- $SRC/frhm_LEAN/            (audited in G7)
set -euo pipefail
SRC="${1:-$HOME/projects/HELIOS}"
DST="$(cd "$(dirname "$0")/.." && pwd)"
COMMON_EXCL=(--exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.npz' --exclude '*.h5'
             --exclude 'checkpoints/' --exclude '.lake/' --exclude 'build/')
# gate snapshot (theory/ is synced separately to the repo root)
rsync -a --delete "${COMMON_EXCL[@]}" --exclude 'theory/' "$SRC/benchmark/" "$DST/benchmark/"
# Lean theory (scratch files excluded)
if [ -d "$SRC/benchmark/theory" ]; then
  mkdir -p "$DST/theory"
  rsync -a --delete "${COMMON_EXCL[@]}" --exclude 'Scratch.lean' \
        "$SRC/benchmark/theory/" "$DST/theory/"
fi
for f in HeliosLean.lean lakefile.lean lean-toolchain lake-manifest.json; do
  cp "$SRC/frhm_LEAN/$f" "$DST/frhm_LEAN/$f"
done
rsync -a "$SRC/frhm_LEAN/HeliosLean/" "$DST/frhm_LEAN/HeliosLean/"
echo "synced from $SRC  ($(cd "$SRC" && git rev-parse --short HEAD 2>/dev/null || echo 'no git'))"
