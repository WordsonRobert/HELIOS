#!/usr/bin/env bash
# Refresh the repo from the working copy (read-only on the source).
# Usage: tools/sync_gate.sh [/path/to/working/HELIOS]   (default ~/projects/HELIOS)
#   benchmark/                 <- $SRC/benchmark/              (gate; theory/ excluded)
#   theory/HeliosTheory/ etc.  <- $SRC/benchmark/theory/       (Lean sources + logs)
#   theory/HeliosLean/         <- $SRC/frhm_LEAN/HeliosLean/   (G7 legacy library)
# Repo-owned (never overwritten): theory/lakefile.lean, README.md, STATUS.md, LEGACY_G7.md, SCOREBOARD.md
set -euo pipefail
SRC="${1:-$HOME/projects/HELIOS}"
DST="$(cd "$(dirname "$0")/.." && pwd)"
EXCL=(--exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.npz' --exclude '*.h5'
      --exclude 'checkpoints/' --exclude '.lake/' --exclude 'build/')
rsync -a --delete "${EXCL[@]}" --exclude 'theory/' "$SRC/benchmark/" "$DST/benchmark/"
mkdir -p "$DST/theory/HeliosTheory" "$DST/theory/HeliosLean"
rsync -a --delete "${EXCL[@]}" "$SRC/benchmark/theory/HeliosTheory/" "$DST/theory/HeliosTheory/"
for f in HeliosTheory.lean lean-toolchain lake-manifest.json THEOREMS.md PROOF_GUIDE.md PROOF_LOG.md .gitignore; do
  [ -f "$SRC/benchmark/theory/$f" ] && cp "$SRC/benchmark/theory/$f" "$DST/theory/$f"
done
if [ -d "$SRC/frhm_LEAN/HeliosLean" ]; then
  rsync -a --delete "${EXCL[@]}" "$SRC/frhm_LEAN/HeliosLean/" "$DST/theory/HeliosLean/"
  cp "$SRC/frhm_LEAN/HeliosLean.lean" "$DST/theory/HeliosLean.lean"
fi
python3 "$DST/tools/theory_scoreboard.py"
echo "synced from $SRC  ($(cd "$SRC" && git rev-parse --short HEAD 2>/dev/null || echo 'no git'))"
echo "NOTE: theory/STATUS.md is hand-written: update it if SCOREBOARD.md changed."
