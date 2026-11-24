"""Physical constants, derived from the exact 2019-SI definitions.

hbar = h / (2 pi) in J s; dividing by e (J per eV) gives eV s; times 1e15 gives eV fs.
"""
from math import pi

H_PLANCK_J_S = 6.62607015e-34      # exact (SI 2019)
E_CHARGE_C = 1.602176634e-19       # exact (SI 2019): 1 eV = e J

HBAR_EV_S = H_PLANCK_J_S / (2.0 * pi) / E_CHARGE_C
HBAR_EV_FS = HBAR_EV_S * 1e15      # = 0.6582119569... eV fs

# 1 eV of energy corresponds to an angular frequency of 1/HBAR_EV_FS rad/fs,
# i.e. a period 2*pi*HBAR_EV_FS = 4.1357 fs.
