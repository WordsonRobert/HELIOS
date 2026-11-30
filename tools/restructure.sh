#!/usr/bin/env bash
# One-off (2026-11-29): make main benchmark-centred and merge the two Lean projects.
#  * saves the current committed state (incl. Phase 2-4 scaffolding) on branch scaffold-phase2-4
#  * removes helios/ experiments/ tests/ pyproject.toml requirements-jax.txt from main
#  * removes frhm_LEAN/ (its sources now live in theory/HeliosLean, built by theory/lakefile.lean)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f theory/HeliosLean/FisherNullGeneralN.lean ] || { echo "theory/HeliosLean missing - abort"; exit 1; }
git branch -f scaffold-phase2-4 HEAD
echo "saved HEAD $(git rev-parse --short HEAD) as branch scaffold-phase2-4"
for p in helios experiments tests pyproject.toml requirements-jax.txt frhm_LEAN; do
  git rm -r -q --cached --ignore-unmatch "$p"; rm -rf "$p"
done
git rm -q --cached --ignore-unmatch "h -u origin main"; rm -f "h -u origin main"
rm -f theory/Scratch.lean
echo "done. now run: bash tools/sync_gate.sh && git add -A && git status --short"
