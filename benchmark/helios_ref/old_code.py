"""Run the orphaned old HELIOS bytecode (benchmark/evidence/old_pyc) in an
isolated subprocess, for reproducing the historical behaviour only.

The old modules import `load_kdc_params` from core.hamiltonian, which the
30 May hamiltonian.py no longer defines. evidence/old_pyc/core/hamiltonian.py
is a 3-line shim that re-exports the 30 May bytecode (_ham30.pyc) and adds a
stub for that unused name. Nothing else is altered.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

OLD_PYC_DIR = Path(__file__).resolve().parent.parent / "evidence" / "old_pyc"

_SCRIPT = r"""
import sys, json
sys.path.insert(0, sys.argv[1])
import numpy as np
args = json.loads(sys.argv[2])
th = np.array(args['theta'], float)
if args['which'] == 'propagator':
    import core.propagator as P
    psi0 = np.array(args['psi0_re'], float) + 0j
    kw = args.get('Q', None)
    if kw is None:
        t, p, _ = P.propagate_kdc(th, psi0, args['t_end'], args['dt'])
    else:
        t, p, _ = P.propagate_kdc(th, psi0, args['t_end'], args['dt'], *kw)
    defaults = list(P.propagate_kdc.__defaults__)
elif args['which'] == 'wavepacket3d':
    import io, contextlib
    from core.wavepacket3d import propagate_wavepacket_3D as W
    with contextlib.redirect_stdout(io.StringIO()):
        t, p = W(th, args['t_end'], args['dt'], args['N_grid'], args['Q_max'], args['elec'])
    defaults = list(W.__defaults__)
print(json.dumps({'t': np.asarray(t).tolist(), 'pops': np.real(np.asarray(p)).tolist(),
                  'defaults': [str(d) for d in defaults]}))
"""


def run_old(which: str, **kwargs) -> dict:
    args = dict(kwargs, which=which)
    out = subprocess.run([sys.executable, "-I", "-B", "-c", _SCRIPT, str(OLD_PYC_DIR), json.dumps(args)],
                         capture_output=True, text=True, check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    res["t"] = np.array(res["t"]); res["pops"] = np.array(res["pops"])
    return res
