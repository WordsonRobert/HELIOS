"""Phase 4: Fisher-driven experiment design, then empirical confirmation.  [STUB]

  PREDICT    from the atlas: which parameter block is unidentifiable for the base design
             (single initial state + populations), e.g. "gamma at gamma*=0" or "S3 block".
  PRESCRIBE  rank candidate additions d by the Ds gain on that block:
               gain(d) = CRB_sd(base) / CRB_sd(base + d)          (local; pseudo-Bayesian
             averaging over the prior is required where I is singular at theta*, because a
             local criterion is blind exactly at a null point).
  CONFIRM    run the Phase-3 inversion with and without d (and with a RANDOM candidate as
             control); realised gain = error(base) / error(base + d).

Headline figure: predicted vs realised gain across all molecule x candidate pairs,
with its rank correlation and CI. Registered before any confirm run.

Candidate menu (each must be physically realisable and stated as such):
  second initial state, electronic superposition start, vibrationally excited start,
  longer window, adiabatic vs diabatic readout, TRPES-like channel, absorption spectrum.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    realisable_how: str       # one line: which experiment provides this


def rank_candidates(molecule: str, block: list[str], candidates: list[Candidate], **kw):
    raise NotImplementedError("Phase 4 not started")


def confirm(molecule: str, candidate: Candidate, method: str, n_seeds: int, **kw):
    raise NotImplementedError("Phase 4 not started")
