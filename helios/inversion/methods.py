"""Phase 3: recover theta from simulated observables, several ways.  [STUB]

Every method gets the same task: data y = Obs(theta*) + noise, prior box on theta,
fixed simulation/gradient budget. Every method is scored on the same metrics:
parameter error per block (E, kappa, lambda, gamma), FRHM and its baselines,
held-out dynamics error (different initial state/observable), posterior coverage
(SBC / TARP) where a posterior exists, and compute (simulations + training + inference).

Methods (all [STUB]):
  adam              plain Adam on the observable loss                        (Stage-4 baseline of the old plan)
  adam_fisher       Adam on L_obs + alpha * L_FRHM  (old "Fisher-guided training")
  natural_gradient  FIM-preconditioned gradient descent
  gauss_newton_lm   Levenberg-Marquardt on whitened residuals
  npe               neural posterior estimation (sbi package), amortised
  mcmc              NUTS/SMC on the explicit Gaussian likelihood (small models only; reference posterior)

Ablation axes (registered before running, experiments/phase3_inversion/config.yaml):
  noise {0, 1%, 5%, measured-covariance}, window {0-50, 0-200, 0-1000 fs},
  initial states {single, multi}, model mismatch {fit LVC to QVC-generated data}.
"""
from __future__ import annotations

METHODS = ("adam", "adam_fisher", "natural_gradient", "gauss_newton_lm", "npe", "mcmc")


def invert(method: str, *, model_key: str, data, prior_box, budget: dict, seed: int):
    if method not in METHODS:
        raise KeyError(method)
    raise NotImplementedError(f"Phase 3 not started: {method}")
