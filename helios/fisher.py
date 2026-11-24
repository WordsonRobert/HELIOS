"""Fisher information, identifiability and Hamiltonian distances.  [PROTOTYPE math]

These are closed-form linear-algebra definitions. They are only as good as the
Jacobian fed in; the Jacobian is what G4 (FD) and the JAX propagator validate.

FRHM note (prior art, cite it): d_F = sqrt(dθᵀ I(θ*) dθ) is the local second-order
form of the Fisher-Rao distance / Mahalanobis distance in the Fisher metric used in
sloppy-model work (Transtrum et al.) and quantum estimation geometry. The paper must
present FRHM as that metric specialised to vibronic observables, not as a new formula.
"""
from __future__ import annotations

import numpy as np


def fim_from_jacobian(J: np.ndarray, sigma: float | np.ndarray = 1.0) -> np.ndarray:
    """Gaussian-noise FIM, I = Jᵀ Σ⁻¹ J.

    J: (n_obs, P) or (T, N, P) (flattened over leading axes).
    sigma: scalar noise SD, or per-observation SD array broadcastable to J[..., 0].
    """
    J = np.asarray(J, float)
    P = J.shape[-1]
    Jf = J.reshape(-1, P)
    s = np.broadcast_to(np.asarray(sigma, float), J.shape[:-1]).reshape(-1)
    Jw = Jf / s[:, None]
    I = Jw.T @ Jw
    return 0.5 * (I + I.T)


def spectrum(I: np.ndarray):
    """Eigenvalues (descending) and eigenvectors of a symmetric FIM."""
    w, V = np.linalg.eigh(I)
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]


def identifiability_rank(I: np.ndarray, rel_tol: float = 1e-8) -> int:
    """Number of FIM eigenvalues above rel_tol * largest. The threshold is a choice;
    Phase 2 must register a noise-scaled threshold before use."""
    w, _ = spectrum(I)
    if w[0] <= 0:
        return 0
    return int(np.sum(w > rel_tol * w[0]))


def ds_information(I: np.ndarray, block: list[int]) -> np.ndarray:
    """Ds-optimality block: information on `block` after profiling out the rest,
    I_bb - I_br I_rr^+ I_rb (Schur complement, pseudo-inverse for singular nuisance)."""
    P = I.shape[0]
    rest = [i for i in range(P) if i not in block]
    Ibb = I[np.ix_(block, block)]
    if not rest:
        return Ibb
    Ibr = I[np.ix_(block, rest)]
    Irr = I[np.ix_(rest, rest)]
    return Ibb - Ibr @ np.linalg.pinv(Irr) @ Ibr.T


def crb_sd(I: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    """Cramér-Rao standard deviations sqrt(diag(I^+)). Infinite for null directions
    is the honest answer; pinv instead reports the min-norm value, so check rank first."""
    return np.sqrt(np.clip(np.diag(np.linalg.pinv(I, rcond=rcond)), 0, None))


# ---- Hamiltonian distances (FRHM and the baselines Phase 2/3 must report) ----

def frhm(dtheta: np.ndarray, I: np.ndarray) -> float:
    d = np.asarray(dtheta, float)
    return float(np.sqrt(max(d @ I @ d, 0.0)))


def frhm_symmetric(dtheta: np.ndarray, I_a: np.ndarray, I_b: np.ndarray) -> float:
    return frhm(dtheta, 0.5 * (I_a + I_b))


def euclidean(dtheta: np.ndarray, scale: np.ndarray | None = None) -> float:
    d = np.asarray(dtheta, float)
    if scale is not None:
        d = d / np.asarray(scale, float)
    return float(np.linalg.norm(d))


def frobenius_dH(H_a, H_b) -> float:
    D = H_a - H_b
    D = D.toarray() if hasattr(D, "toarray") else np.asarray(D)
    return float(np.linalg.norm(D))


def fisher_rao_geodesic(*args, **kwargs):  # [STUB]
    """Geodesic Fisher-Rao distance on the model manifold (MBAM-style path integral).
    Needed as the non-local baseline in the FRHM validation. Not implemented."""
    raise NotImplementedError("Phase 2/3: geodesic baseline not implemented yet")
