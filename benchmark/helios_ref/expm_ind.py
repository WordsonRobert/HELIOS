"""Independent integrator for G4P (REGISTRATION.md R4): fock.py's sparse, Kronecker-assembled H with
scipy's expm_multiply (Al-Mohy & Higham), applied through a LinearOperator so the real CSR matrix is
never converted to complex. Shares no Hamiltonian-assembly or propagation code with cheb.py.

The state is advanced one output interval at a time, psi_k = expm_multiply(A dt_out, psi_{k-1}), so a
run can checkpoint after any output step and resume with identical arithmetic.

Determinism: for a LinearOperator, expm_multiply picks its Taylor degree m* and step count s from
scipy's onenormest, which draws random probe vectors from numpy's global legacy RNG. Unseeded, the
choice (hence the last bits) varies from call to call. The legacy RNG is therefore reseeded with the
fixed ONENORMEST_SEED before every call, so every call on the same operator makes the same choice, in
any process and after any resume."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .fock import FockBasis
from .units import HBAR_EV_FS

ONENORMEST_SEED = 20261124


def populations_expm(model, nbasis, el_index, dt_out, K, ckpt=None, monitor=None):
    """Populations (K+1, N) at t = 0, dt_out, ..., K dt_out from |el_index>|0...0>."""
    fb = FockBasis(model, nbasis)
    H = fb.hamiltonian()
    if np.iscomplexobj(H.data):
        raise ValueError("expected a real model")
    n = H.shape[0]
    s = -dt_out / HBAR_EV_FS                                   # A = -i H dt_out / hbar
    A = LinearOperator((n, n), dtype=complex,
                       matvec=lambda v: 1j * s * (H @ v), rmatvec=lambda v: -1j * s * (H.T @ v),
                       matmat=lambda V: 1j * s * (H @ V))
    traceA = 1j * s * float(H.diagonal().sum())
    st = ckpt.load() if ckpt is not None else None
    if st is None:
        psi = fb.initial_state(np.eye(model.n_states)[el_index])
        pops, k0 = [fb.populations(psi[None])[0]], 0
    else:
        psi, k0, pops = st["psi"], st["step"], list(st["pops"])
    for k in range(k0, K):
        np.random.seed(ONENORMEST_SEED)
        psi = expm_multiply(A, psi, traceA=traceA)
        pops.append(fb.populations(psi[None])[0])
        if monitor is not None:
            monitor((k + 1) * dt_out, pops[-1])
        if ckpt is not None and k + 1 < K:
            ckpt.maybe_save(k + 1, {"psi": psi, "pops": np.array(pops)})
    return np.array(pops), {"dim": n, "nnz": int(H.nnz)}
