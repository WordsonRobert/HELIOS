"""Read a SHARC LVC model (LVC.template + V0.txt) into the reference convention.

The format is read exactly as SHARC's own parser reads it
(sharc/bin/SHARC_LVC.py: read_V0, read_SH2LVC, read_LVC_mat, itnmstates):

* V0.txt: 'Frequencies' line = omega_i in Hartree for all 3N Cartesian normal
  modes (translations/rotations have 0); V0 = sum_i 0.5 omega_i Q_i^2 with Q
  dimensionless mass-frequency-scaled (paper eqn (6), (7)).
* LVC.template line 1 = V0 file name, line 2 = states per multiplicity
  ("4 0 3" = 4 singlets, 0 doublets, 3 triplets).
* 'epsilon' block: <mult> <state> <eps>       -> W_nn += eps         (eqn (8))
* 'kappa'   block: <mult> <state> <mode> <k>  -> W_nn += k Q_mode   (eqn (8))
* 'lambda'  block: <mult> <s1> <s2> <mode> <l>-> W_mn = W_nm += l Q  (eqn (9))
  (all within one multiplicity, applied to every M_s component of it)
* 'SOC R' / 'SOC I': full nmstates x nmstates matrix, constant (diabatic SOC).
* State order is SHARC's itnmstates order: singlets 1..n1, then for triplets
  all states with M_s = -1, then M_s = 0, then M_s = +1.

Everything stays in Hartree here; `to_model` converts to eV with an explicit
factor so the caller states which Hartree-to-eV value is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import VibronicModel


@dataclass
class SharcLVC:
    states: list[int]              # per multiplicity
    omega_all: np.ndarray          # (3N,) Hartree
    eps: list[tuple]               # (mult, state, val) 1-based
    kappa: list[tuple]             # (mult, state, mode, val) 1-based
    lam: list[tuple]               # (mult, s1, s2, mode, val) 1-based
    soc: np.ndarray                # (nm, nm) complex Hartree
    state_list: list[tuple]        # (mult, state, ms) in SHARC order

    @property
    def nmstates(self):
        return len(self.state_list)

    def vib_modes(self, thresh=1e-8):
        """1-based indices of modes with nonzero frequency."""
        return [i + 1 for i, w in enumerate(self.omega_all) if abs(w) > thresh]

    def W_hartree(self):
        """Return (omega (M,), W0 (nm,nm), W1 (M,nm,nm)) in Hartree, modes = vib_modes()."""
        modes = self.vib_modes()
        mpos = {m: k for k, m in enumerate(modes)}
        nm = self.nmstates
        W0 = np.zeros((nm, nm), complex)
        W1 = np.zeros((len(modes), nm, nm), complex)
        idx = {}
        for g, (mult, st, ms) in enumerate(self.state_list):
            idx.setdefault((mult, st), []).append(g)
        for mult, st, val in self.eps:
            for g in idx[(mult, st)]:
                W0[g, g] += val
        for mult, st, mode, val in self.kappa:
            if mode not in mpos:
                raise ValueError(f"kappa on zero-frequency mode {mode}")
            for g in idx[(mult, st)]:
                W1[mpos[mode], g, g] += val
        for mult, s1, s2, mode, val in self.lam:
            if mode not in mpos:
                raise ValueError(f"lambda on zero-frequency mode {mode}")
            for g1, g2 in zip(idx[(mult, s1)], idx[(mult, s2)]):
                W1[mpos[mode], g1, g2] += val
                W1[mpos[mode], g2, g1] += val
        W0 = W0 + self.soc
        return np.array([self.omega_all[m - 1] for m in modes]), W0, W1

    def to_model(self, hartree_to_ev: float, note="") -> VibronicModel:
        om, W0, W1 = self.W_hartree()
        labels = [f"{'S' if m == 1 else 'T'}{s}" + ("" if m == 1 else f"(ms={ms:+.0f})")
                  for m, s, ms in self.state_list]
        if np.max(np.abs(W0.imag)) == 0 and np.max(np.abs(W1.imag)) == 0:
            W0, W1 = W0.real, W1.real
        return VibronicModel(omega=om * hartree_to_ev, W0=W0 * hartree_to_ev,
                             W1=W1 * hartree_to_ev, state_labels=labels,
                             mode_labels=[f"mode{m}" for m in self.vib_modes()], note=note)


def itnmstates(states):
    """Same order as SHARC's itnmstates: for each multiplicity, for each M_s, for each state."""
    out = []
    for i, n in enumerate(states):
        if n < 1:
            continue
        for k in range(i + 1):
            for j in range(n):
                out.append((i + 1, j + 1, k - i / 2.0))
    return out


def read(template_path) -> SharcLVC:
    template_path = Path(template_path)
    lines = [ln.rstrip("\n") for ln in template_path.read_text().splitlines()]
    lines = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    v0_path = template_path.parent / lines[0].strip()
    v0 = [ln for ln in v0_path.read_text().splitlines() if ln.strip()]
    i = [k for k, ln in enumerate(v0) if ln.strip() == "Frequencies"][0]
    omega_all = np.array([float(x) for x in v0[i + 1].split()])
    states = [int(s) for s in lines[1].split()]
    slist = itnmstates(states)
    nm = len(slist)

    def block(key, ncols_int):
        hdr = [k for k, ln in enumerate(lines) if ln.strip() == key]
        if not hdr:
            return []
        k = hdr[0]
        n = int(lines[k + 1].split()[0])
        rows = []
        for ln in lines[k + 2:k + 2 + n]:
            w = ln.split()
            rows.append(tuple(int(x) for x in w[:ncols_int]) + (float(w[-1]),))
        return rows

    def mat(key):
        hdr = [k for k, ln in enumerate(lines) if ln.strip() == key]
        if not hdr:
            return np.zeros((nm, nm))
        k = hdr[0]
        M = np.array([[float(x) for x in ln.split()] for ln in lines[k + 1:k + 1 + nm]])
        if M.shape != (nm, nm):
            raise ValueError(f"{key}: shape {M.shape}")
        return M

    soc = mat("SOC R") + 1j * mat("SOC I")
    return SharcLVC(states=states, omega_all=omega_all, eps=block("epsilon", 2),
                    kappa=block("kappa", 3), lam=block("lambda", 4), soc=soc, state_list=slist)
