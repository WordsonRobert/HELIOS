#!/usr/bin/env bash
# Refresh the Phase-1 snapshot from the working directory (read-only on the source).
# Usage: tools/sync_gate.sh [/path/to/working/HELIOS]   (default ~/projects/HELIOS)
set -euo pipefail
SRC="${1:-$HOME/projects/HELIOS}"
DST="$(cd "$(dirname "$0")/.." && pwd)"
rsync -a --delete \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.npz' --exclude '*.h5' \
  --exclude 'checkpoints/' \
  "$SRC/benchmark/" "$DST/benchmark/"
for f in HeliosLean.lean lakefile.lean lean-toolchain lake-manifest.json; do
  cp "$SRC/frhm_LEAN/$f" "$DST/frhm_LEAN/$f"
done
rsync -a "$SRC/frhm_LEAN/HeliosLean/" "$DST/frhm_LEAN/HeliosLean/"
echo "synced from $SRC  ($(cd "$SRC" && git rev-parse --short HEAD 2>/dev/null || echo 'no git'))"
