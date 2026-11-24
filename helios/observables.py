"""Observable maps: wavefunction trajectory -> what an experiment would record.

The atlas compares identifiability across these. Each one must be differentiable in
JAX for Phase 2, and each must be computed on the SAME observable the experiment
measures before any comparison with real data (CECAM roadmap caution).
"""
from __future__ import annotations

import numpy as np


def diabatic_populations(psi_t: np.ndarray, n_states: int) -> np.ndarray:  # [PROTOTYPE]
    """(T, dim) -> (T, N). Same definition as helios_ref FockBasis.populations."""
    p = np.abs(psi_t.reshape(psi_t.shape[0], n_states, -1)) ** 2
    return p.sum(-1)


def adiabatic_populations(*args, **kwargs):  # [STUB]
    """Populations in the eigenbasis of W(Q) — needs a grid/DVR representation of Q
    (helios_ref/grid_so.py has one). Representation dependence must be reported."""
    raise NotImplementedError


def autocorrelation(psi_t: np.ndarray, psi0: np.ndarray) -> np.ndarray:  # [PROTOTYPE]
    """C(t) = <psi(0)|psi(t)>."""
    return psi_t @ np.conj(psi0)


def absorption_spectrum(C_t: np.ndarray, dt_fs: float, tau_fs: float | None = None,
                        n_pad: int = 4):  # [PROTOTYPE]
    """sigma(E) ∝ Re ∫ C(t) e^{iEt/ħ} g(t) dt with optional exp(-t/tau) damping.
    Returns (E_eV, sigma) up to normalisation. Damping time is a modelling choice and
    must be stated, never tuned to match a target."""
    from ._ref import helios_ref  # noqa: F401
    from helios_ref.units import HBAR_EV_FS

    C = np.asarray(C_t, complex)
    t = np.arange(C.size) * dt_fs
    if tau_fs is not None:
        C = C * np.exp(-t / tau_fs)
    n = C.size * n_pad
    spec = np.fft.fftshift(np.fft.ifft(C, n=n)) * n
    omega = np.fft.fftshift(np.fft.fftfreq(n, d=dt_fs)) * 2 * np.pi     # rad/fs
    return omega * HBAR_EV_FS, spec.real


def trpes_like(*args, **kwargs):  # [STUB]
    """State-resolved, Dyson-weighted energy-gap histogram (TRPES proxy). Needs
    ionisation energies / Dyson norms per state from a cited source per molecule."""
    raise NotImplementedError


def coherence(psi_t: np.ndarray, n_states: int, a: int = 0, b: int = 1) -> np.ndarray:
    c = psi_t.reshape(psi_t.shape[0], n_states, -1)
    return np.einsum("tv,tv->t", c[:, a], np.conj(c[:, b]))
