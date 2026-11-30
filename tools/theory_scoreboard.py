#!/usr/bin/env python3
"""Regenerate theory/SCOREBOARD.md from the Lean sources (counts only; no build).

A declaration counts as 'complete' if its body contains no `sorry`. This is a source scan, NOT a
build certificate: `lake build` + `#print axioms` is what turns 'complete' into label (a).
"""
import pathlib, re, datetime, sys
root = pathlib.Path(__file__).resolve().parent.parent / "theory"
decl = re.compile(r'^(?:private\s+|protected\s+)?(?:noncomputable\s+)?(theorem|lemma|def)\s+(\S+)', re.M)
rows, tot_ok, tot_open = [], 0, []
for lib in ("HeliosTheory", "HeliosLean"):
    for f in sorted((root / lib).glob("*.lean")):
        s = f.read_text()
        ds = [(m.start(), m.group(1), m.group(2)) for m in decl.finditer(s)]
        open_ = set()
        for m in re.finditer(r'\bsorry\b', s):
            prev = [d for d in ds if d[0] < m.start()]
            if prev: open_.add(prev[-1][2])
        thms = [d for d in ds if d[1] in ("theorem", "lemma")]
        ok = [d[2] for d in thms if d[2] not in open_]
        tot_ok += len(ok); tot_open += [f"{lib}/{f.name}: {n}" for n in sorted(open_)]
        rows.append(f"| `{lib}/{f.name}` | {len(ok)} | {len(open_)} | {', '.join(f'`{n}`' for n in sorted(open_)) or '—'} |")
out = [f"# Lean scoreboard (auto-generated {datetime.date.today()} by tools/theory_scoreboard.py)", "",
       "Source scan only. **Not a build certificate.** Before citing anything as label (a), run:",
       "`cd theory && lake exe cache get && lake build` and `#print axioms <name>` (no `sorryAx`).", "",
       f"**Complete theorems/lemmas: {tot_ok}. Open `sorry`: {len(tot_open)}.**", "",
       "| file | complete | open | open declarations |", "|---|---|---|---|", *rows, ""]
(root / "SCOREBOARD.md").write_text("\n".join(out))
print(f"SCOREBOARD.md: {tot_ok} complete, {len(tot_open)} open")
