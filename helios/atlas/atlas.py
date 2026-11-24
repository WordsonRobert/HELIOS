"""Phase 2: Fisher identifiability atlas.  [STUB — design, not results]

One *cell* = (molecule, observable, initial state, time window, noise model).
For each cell we compute:
  * the FIM spectrum at the literature theta*,
  * identifiability rank under a REGISTERED noise-scaled threshold,
  * null / sloppy eigen-directions named in chemical terms
    (e.g. "only kappa2 - kappa1 on nu6a is constrained"),
  * Cramér-Rao SDs per parameter and the Ds information on named blocks.

Planned pipeline (see experiments/phase2_atlas/):
  1. helios.models.load(key)                      -> VibronicModel        [VALIDATED for 3 keys]
  2. helios.linear_param.LinearModel              -> H(theta) = H0 + sum theta_i G_i
  3. helios.jaxprop.JaxPropagator.jacobian        -> dObs/dtheta          [PROTOTYPE]
  4. helios.fisher.fim_from_jacobian / spectrum   -> I, eigvals, eigvecs  [PROTOTYPE]
  5. write results/<cell>.json with full provenance (env, commit, basis, dt, tolerances)

Prerequisites (must be PASS before any atlas cell is scored):
  G4 (FIM validated by FD), G5 (local metric rho -> 1), G6 (gamma question settled),
  and a registered gate showing JaxPropagator Jacobian == G4's FD Jacobian.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AtlasCell:
    molecule: str             # key in helios.models.REGISTRY
    observable: str           # "diabatic_pops" | "adiabatic_pops" | "absorption" | "trpes_like"
    initial_state: str        # e.g. "S2x0", "S1x0", "(S1+S2)/sqrt2", "S2x1(nu10a)"
    t_window_fs: tuple        # (0, 50) | (0, 200) | (0, 1000)
    noise: str                # "white:0.01" | "white:0.05" | "measured:<file>"

    def key(self) -> str:
        return f"{self.molecule}|{self.observable}|{self.initial_state}|{self.t_window_fs}|{self.noise}"


def run_cell(cell: AtlasCell, *, basis: dict, dt_fs: float):
    """Compute one atlas cell. Returns a dict to be written as results/<cell>.json."""
    raise NotImplementedError("Phase 2 not started: needs G4-G6 PASS + JAX-vs-FD gate.")
