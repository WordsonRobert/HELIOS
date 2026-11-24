"""Method 3 of G4 (REGISTRATION.md R4): reverse-mode torch autograd through a dense matrix
exponential. H(theta) = H(theta*) + sum_i (theta_i - theta*_i) V_i, with H(theta*) and V_i the dense
forms of fock.py's sparse H and dH. U = matrix_exp(-i H dt / hbar), psi_k = U^k psi0, populations
P_n(t_k), J by one reverse pass per output entry. complex128 throughout."""
from __future__ import annotations

import numpy as np
import torch

from .units import HBAR_EV_FS


def jacobian_dense(H0, Vs, theta_star, psi0, n_states, dt, K):
    """Returns y (K, N) at t_k = k dt, k = 1..K, and J (K, N, P)."""
    torch.set_default_dtype(torch.float64)
    H0t = torch.tensor(np.asarray(H0), dtype=torch.complex128)
    Vt = torch.stack([torch.tensor(np.asarray(V), dtype=torch.complex128) for V in Vs])
    ths = torch.tensor(np.asarray(theta_star, float))
    th = ths.clone().requires_grad_(True)
    H = H0t + torch.einsum("i,iab->ab", (th - ths).to(torch.complex128), Vt)
    U = torch.linalg.matrix_exp((-1j * dt / HBAR_EV_FS) * H)
    psi = torch.tensor(np.asarray(psi0), dtype=torch.complex128)
    D = psi.shape[0] // n_states
    ys = []
    for _ in range(K):
        psi = U @ psi
        ys.append((psi.abs() ** 2).reshape(n_states, D).sum(1))
    y = torch.stack(ys)                                    # (K, N)
    flat = y.reshape(-1)
    J = np.empty((flat.numel(), th.numel()))
    for m in range(flat.numel()):
        g, = torch.autograd.grad(flat[m], th, retain_graph=True)
        J[m] = g.numpy()
    return y.detach().numpy(), J.reshape(K, n_states, -1)
