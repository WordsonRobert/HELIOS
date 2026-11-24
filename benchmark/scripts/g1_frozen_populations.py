"""G1 — frozen populations: reproduce the freeze, validate the reference propagator.

Scores every criterion of REGISTRATION.md §G1 (R1) and writes manifest/g1.json.
Run:  PYTHONDONTWRITEBYTECODE=1 python -u benchmark/scripts/g1_frozen_populations.py 2>&1 | tee benchmark/logs/g1.log
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_hermite

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))
from helios_ref.checks import max_population_change  # noqa: E402
from helios_ref.provenance import record, require_helios  # noqa: E402
require_helios()
from helios_ref.fock import FockBasis, propagate, propagate_eig, propagate_expm  # noqa: E402
from helios_ref.grid_so import GridSO  # noqa: E402
from helios_ref.model import lvc_two_state  # noqa: E402
from helios_ref.old_code import run_old  # noqa: E402
from helios_ref.plotstyle import setup  # noqa: E402
from helios_ref.units import HBAR_EV_FS  # noqa: E402

HELIOS = BENCH.parent
plt = setup()

# ---- registered bars (REGISTRATION.md, R1, §G1) -- do not edit ----
BAR = dict(
    freeze_old_max=1e-12, ref_min_transfer=0.01,                 # G1.1
    eig_vs_expm=1e-10, conv_M2=1e-8, conv_M3=1e-6,               # G1.2
    so_M2=1e-5, so_M3=1e-4,                                      # G1.3 (error bars <= bar/3, §0.3)
    lambda0=1e-12, rabi_const=1e-10, rabi_w0=1e-6,               # G1.4, G1.5
    herm=1e-14, norm=1e-10, trev=1e-10, trev_P=1e-12,            # G1.6
)

# ---- synthetic models (REGISTRATION.md, "Synthetic test models") ----
W10A_OLD = 0.116370886464
M1 = lvc_two_state(W10A_OLD, (0.0, 0.2), 0.0, 0.0, 0.1, note="SYNTHETIC M1")
M2 = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.1, note="SYNTHETIC M2")
M3 = lvc_two_state([0.08, 0.13, 0.11], (0.0, 0.4), [-0.05, 0.05, 0.0], [0.10, -0.10, 0.0],
                   [0.0, 0.0, 0.15], note="SYNTHETIC M3")
M0 = lvc_two_state(0.1, (0.0, 0.2), -0.1, 0.1, 0.0, note="SYNTHETIC M0")
DELTA = 0.05
MR = lvc_two_state(0.1, (0.0, 0.2), 0.0, 0.0, 0.0, W0_offdiag=DELTA, note="SYNTHETIC MR")
MW = lvc_two_state(0.0, (0.0, 0.2), 0.0, 0.0, 0.1, note="SYNTHETIC MW (omega=0)")
T200 = np.round(np.arange(0, 400 + 1) * 0.5, 10)
T100 = np.round(np.arange(0, 200 + 1) * 0.5, 10)
S2 = [0, 1]

man: dict = {"registration": "R1", "hbar_eV_fs": HBAR_EV_FS, "bars": BAR, "criteria": {}}


def crit(name, value, bar, passed, blocked=False, **extra):
    status = "BLOCKED" if blocked else ("PASS" if passed else "FAIL")
    man["criteria"][name] = dict(value=float(value), bar=bar, passed=bool(passed) and not blocked,
                                 status=status, **extra)
    print(f"  [{status}] {name}: {value:.3e}  (bar {bar})", flush=True)


def ref_pops(model, n, times, psi_el=S2, vib=None, method="auto"):
    fb = FockBasis(model, n)
    H = fb.hamiltonian()
    psi = propagate(H, fb.initial_state(psi_el, vib), times, method=method)
    return fb.populations(psi), fb, H, psi


t0 = time.time()
print(f"hbar = {HBAR_EV_FS!r} eV fs (from exact SI h and e)")

# =========================== G1.1 freeze reproduction =====================
print("\n== G1.1 root cause: old electronic-only path vs reference, model M1")
theta_M1 = [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0]   # old 8-parameter pyrazine theta
old = run_old("propagator", theta=theta_M1, psi0_re=[0.0, 1.0], t_end=200.0, dt=0.5)
old_dev = max_population_change(old["pops"])
print(f"  old core/propagator.propagate_kdc defaults (t_end, dt, Q_nu6a, Q_nu1, Q_nu10a) = {old['defaults']}")
old_q1 = run_old("propagator", theta=theta_M1, psi0_re=[0.0, 1.0], t_end=200.0, dt=0.5, Q=[0.0, 0.0, 1.0])
old3d = run_old("wavepacket3d", theta=theta_M1, t_end=200.0, dt=0.5, N_grid=32, Q_max=5.0, elec=1)
pM1, *_ = ref_pops(M1, 64, T200)
ref_transfer = float(pM1[:, 0].max())
crit("G1.1a_old_path_frozen_maxdev", old_dev, BAR["freeze_old_max"], old_dev <= BAR["freeze_old_max"])
crit("G1.1b_reference_M1_max_PS1", ref_transfer, BAR["ref_min_transfer"], ref_transfer >= BAR["ref_min_transfer"])
o3 = np.interp(T200, old3d["t"], old3d["pops"][:, 0])
man["G1.1_info"] = dict(
    old_defaults=old["defaults"],
    old_fixedQ10a_1_min_PS2=float(old_q1["pops"][:, 1].min()),
    old_wavepacket3d_M1_max_PS1=float(old3d["pops"][:, 0].max()),
    old_wavepacket3d_vs_ref_maxdiff_PS1=float(np.max(np.abs(o3 - pM1[:, 0]))),
)
# stored historical data
stored = {}
for rel in ["data_gen/pyrazine/training_data.h5", "data_gen/butatriene_cation/training_data.h5",
            "data_gen/so2/training_data.h5"]:
    with h5py.File(HELIOS / rel) as f:
        stored[rel] = dict(provenance=str(f.attrs.get("provenance", "")),
                           maxdev={k: max_population_change(f[k][()]) for k in f if k.startswith("pops")})
with h5py.File(HELIOS / "data_gen/pyrazine/pyrazine_training_data.h5") as f:
    stored["data_gen/pyrazine/pyrazine_training_data.h5"] = dict(
        provenance=str(f.attrs.get("provenance", "")),
        maxdev={k: max_population_change(f[k + "/pops"][()]) for k in ("S1", "S2", "sup")})
man["G1.1_stored_data"] = stored
for k, v in stored.items():
    print(f"  stored {k}: provenance='{v['provenance']}' maxdev={v['maxdev']}")
print(f"  info: {man['G1.1_info']}")

# =========================== G1.2 convergence ==============================
print("\n== G1.2 reference convergence")
fbs = FockBasis(M3, 10); Hs = fbs.hamiltonian(); ps0 = fbs.initial_state(S2)
d_eig_expm_M3 = float(np.max(np.abs(propagate_eig(Hs, ps0, T100) - propagate_expm(Hs, ps0, T100))))
fbs2 = FockBasis(M2, 48); Hs2 = fbs2.hamiltonian(); ps02 = fbs2.initial_state(S2)
d_eig_expm_M2 = float(np.max(np.abs(propagate_eig(Hs2, ps02, T200) - propagate_expm(Hs2, ps02, T200))))
d_ee = max(d_eig_expm_M3, d_eig_expm_M2)
crit("G1.2a_eig_vs_expm_max_amplitude_diff", d_ee, BAR["eig_vs_expm"], d_ee <= BAR["eig_vs_expm"],
     M2_n48=d_eig_expm_M2, M3_n10=d_eig_expm_M3)

def conv_table(model, ns, times, method="auto"):
    rows, P = [], {}
    for n in ns:
        ts = time.time()
        P[n], fb, *_ = ref_pops(model, n, times, method=method)
        rows.append(dict(n=n, dim=fb.dim, seconds=round(time.time() - ts, 2)))
    for r in rows:
        r["maxdiff_vs_largest"] = float(np.max(np.abs(P[r["n"]] - P[ns[-1]])))
    for a, b in zip(rows[:-1], rows[1:]):
        b["maxdiff_vs_previous"] = float(np.max(np.abs(P[b["n"]] - P[a["n"]])))
    return rows, P

rows2, P2 = conv_table(M2, [8, 16, 24, 32, 48, 64], T200)
rows3, P3 = conv_table(M3, [6, 10, 14, 18, 22, 26], T100)
for nm, rows in (("M2", rows2), ("M3", rows3)):
    print(f"  {nm}:  n   dim   max|P_n - P_prev|   max|P_n - P_largest|   s")
    for r in rows:
        print(f"      {r['n']:3d} {r['dim']:6d}  {r.get('maxdiff_vs_previous', float('nan')):12.3e}"
              f"  {r['maxdiff_vs_largest']:12.3e}  {r['seconds']}")
# NOT scored (beyond the registered n set): one larger M3 basis, as a finding about the bar itself
P3_30, fb30, *_ = ref_pops(M3, 30, T100)
m3_beyond = dict(n=30, dim=fb30.dim, maxdiff_vs_n26=float(np.max(np.abs(P3_30 - P3[26]))))
print(f"  M3 beyond registration (not scored): n=30 vs n=26 max|dP| = {m3_beyond['maxdiff_vs_n26']:.3e}")
man["G1.2_convergence"] = dict(M2=rows2, M3=rows3, M3_beyond_registration_not_scored=m3_beyond)
crit("G1.2b_M2_two_largest", rows2[-1]["maxdiff_vs_previous"], BAR["conv_M2"],
     rows2[-1]["maxdiff_vs_previous"] <= BAR["conv_M2"])
crit("G1.2c_M3_two_largest", rows3[-1]["maxdiff_vs_previous"], BAR["conv_M3"],
     rows3[-1]["maxdiff_vs_previous"] <= BAR["conv_M3"])
Pref2, Pref3 = P2[64], P3[26]

# =========================== G1.3 split operator ===========================
print("\n== G1.3 independent split-operator")

def so_run(model, npts, qmax, dt, times):
    g = GridSO(model, npts, qmax)
    step_out = int(round((times[1] - times[0]) / dt))
    t, p = g.propagate(g.gaussian_state(S2), times[-1], dt, step_out)
    assert np.allclose(t, times)
    return p

def so_study(name, model, grids, dts, qmax, times, Pref, bar):
    ts = time.time()
    res = dict(qmax=qmax, grid_study={}, dt_study={})
    fine_dt = dts[-1]
    pg = {n: so_run(model, n, qmax, fine_dt, times) for n in grids}
    for n in grids:
        res["grid_study"][str(n)] = float(np.max(np.abs(pg[n] - Pref)))
    err_grid = float(np.max(np.abs(pg[grids[-1]] - pg[grids[-2]])))
    pd = {dt: (pg[grids[-1]] if dt == fine_dt else so_run(model, grids[-1], qmax, dt, times)) for dt in dts}
    for dt in dts:
        res["dt_study"][str(dt)] = float(np.max(np.abs(pd[dt] - Pref)))
    err_dt = float(np.max(np.abs(pd[dts[-1]] - pd[dts[-2]])))
    diff = float(np.max(np.abs(pd[dts[-1]] - Pref)))
    res.update(err_bar_grid=err_grid, err_bar_dt=err_dt, maxdiff_vs_ref=diff, seconds=round(time.time() - ts, 1),
               convergence_demonstrated=bool(max(err_grid, err_dt) <= bar / 3))
    print(f"  {name}: grid study (dt={fine_dt}) {res['grid_study']}")
    print(f"  {name}: dt study (N={grids[-1]}) {res['dt_study']}")
    print(f"  {name}: error bars grid={err_grid:.2e} dt={err_dt:.2e} (need <= {bar/3:.2e}); {res['seconds']} s")
    man[f"G1.3_{name}"] = res
    ok = res["convergence_demonstrated"] and diff <= bar
    crit(f"G1.3_{name}_SO_vs_reference", diff, bar, ok, convergence_demonstrated=res["convergence_demonstrated"])
    return pd[dts[-1]]

pso2 = so_study("M2", M2, [64, 128, 256], [0.02, 0.01, 0.005], 10.0, T200, Pref2, BAR["so_M2"])
pso3 = so_study("M3", M3, [32, 48, 64], [0.02, 0.01, 0.005], 8.0, T100, Pref3, BAR["so_M3"])

# =========================== G1.4 lambda = 0 ===============================
print("\n== G1.4 lambda = 0")
pM0, *_ = ref_pops(M0, 32, T200)
d0 = max_population_change(pM0)
crit("G1.4_lambda0_maxdev", d0, BAR["lambda0"], d0 <= BAR["lambda0"])

# =========================== G1.5 Rabi limits ==============================
print("\n== G1.5 Rabi limits")
eps = 0.2
pMR, *_ = ref_pops(MR, 16, T200)
Om = np.sqrt(eps ** 2 + 4 * DELTA ** 2)
P_cf = 4 * DELTA ** 2 / Om ** 2 * np.sin(Om * T200 / (2 * HBAR_EV_FS)) ** 2
dr = float(np.max(np.abs(pMR[:, 0] - P_cf)))
crit("G1.5i_constant_coupling_closed_form", dr, BAR["rabi_const"], dr <= BAR["rabi_const"])

lam = 0.1
def p_avg(t):
    f = lambda q: (np.exp(-q * q) / np.sqrt(np.pi) * 4 * lam ** 2 * q * q / (eps ** 2 + 4 * lam ** 2 * q * q)
                   * np.sin(np.sqrt(eps ** 2 + 4 * lam ** 2 * q * q) * t / (2 * HBAR_EV_FS)) ** 2)
    return quad(f, -12, 12, epsabs=1e-13, epsrel=1e-13, limit=2000)[0]
P_quad = np.array([p_avg(t) for t in T200])
# At omega = 0 the n-state Fock result is exactly an n-point Gauss-Hermite quadrature of
# the fixed-Q Rabi formula (the eigenvalues of truncated Q are the GH nodes, |<q_k|0>|^2 the
# weights). Diagnostic: check that identity at each n, independently of quadrature convergence.
def p_gh(n):
    x, w = roots_hermite(n)   # Golub-Welsch; numpy's hermgauss overflows above ~350 nodes
    Om_q = np.sqrt(eps ** 2 + 4 * lam ** 2 * x ** 2)
    f = 4 * lam ** 2 * x ** 2 / Om_q ** 2 * np.sin(np.outer(T200, Om_q) / (2 * HBAR_EV_FS)) ** 2
    return f @ w / np.sqrt(np.pi)
w0_rows, PW = [], {}
for n in [64, 128, 256, 384, 512, 768, 1024]:
    PW[n], *_ = ref_pops(MW, n, T200, method="eig")
    w0_rows.append(dict(n=n, maxdiff_vs_quadrature=float(np.max(np.abs(PW[n][:, 0] - P_quad))),
                        maxdiff_vs_GH_same_n=float(np.max(np.abs(PW[n][:, 0] - p_gh(n))))))
    print(f"  omega=0, n={n}: max|P - quad| = {w0_rows[-1]['maxdiff_vs_quadrature']:.3e}"
          f"   max|P - GH_n| = {w0_rows[-1]['maxdiff_vs_GH_same_n']:.3e}")
ns_w = sorted(PW)
err_bar_w = float(np.max(np.abs(PW[ns_w[-1]] - PW[ns_w[-2]])))
man["G1.5ii_table"] = dict(rows=w0_rows, err_bar_two_largest=err_bar_w)
dw = w0_rows[-1]["maxdiff_vs_quadrature"]
crit("G1.5ii_omega0_vs_quadrature", dw, BAR["rabi_w0"], dw <= BAR["rabi_w0"],
     blocked=err_bar_w > BAR["rabi_w0"] / 3, convergence_err_bar=err_bar_w)

# =========================== G1.6 structural ===============================
print("\n== G1.6 structural checks (M2 n=64, M3 n=18)")
struct = {}
for nm, model, n, times in (("M2", M2, 64, T200), ("M3", M3, 18, T100)):
    fb = FockBasis(model, n); H = fb.hamiltonian(); p0 = fb.initial_state(S2)
    herm = float(abs(H - H.conj().T).max())
    psi = propagate(H, p0, times)
    norm = float(np.max(np.abs(np.sum(np.abs(psi) ** 2, axis=1) - 1)))
    psiT = psi[-1]
    # U(-t) = exp(+iHt/hbar) is evolution under -H for +t
    back = propagate(-H, psiT, times)[-1]
    trev = float(np.linalg.norm(back - p0))
    Pm = fb.populations(propagate(-H, p0, times))
    trevP = float(np.max(np.abs(Pm - fb.populations(psi))))
    struct[nm] = dict(hermiticity=herm, norm=norm, time_reversal=trev, P_t_vs_P_minus_t=trevP)
    print(f"  {nm}: {struct[nm]}")
man["G1.6"] = struct
for key, bar in (("hermiticity", "herm"), ("norm", "norm"), ("time_reversal", "trev"), ("P_t_vs_P_minus_t", "trev_P")):
    v = max(struct["M2"][key], struct["M3"][key])
    crit(f"G1.6_{key}", v, BAR[bar], v <= BAR[bar])

# =========================== G1.7 regression suite =========================
print("\n== G1.7 regression tests")
r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", str(BENCH / "tests")],
                   capture_output=True, text=True, cwd=str(BENCH))
tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
print("  pytest:", tail)
man["G1.7_pytest"] = dict(returncode=r.returncode, summary=tail)
crit("G1.7_pytest_returncode", r.returncode, 0, r.returncode == 0)

# =========================== figures ======================================
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].plot(T200, pM1[:, 0], label="reference (Fock, n=64)")
ax[0].plot(old3d["t"], old3d["pops"][:, 0], "--", label="old wavepacket3d.pyc (32³ grid)")
ax[0].plot(old["t"], old["pops"][:, 0], label="old propagator.pyc, default Q=0")
ax[0].set(title="M1: P_S1(t) from |S2,0⟩", xlabel="t / fs", ylabel="P_S1")
ax[0].legend(fontsize=7)
for n in [8, 16, 24]:
    ax[1].semilogy(T200, np.abs(P2[n][:, 0] - Pref2[:, 0]) + 1e-17, label=f"n={n}")
ax[1].semilogy(T200, np.abs(pso2[:, 0] - Pref2[:, 0]) + 1e-17, label="split-operator")
ax[1].set(title="M2: |P_S1 − P_S1(n=64)|", xlabel="t / fs"); ax[1].legend(fontsize=7)
ax[2].plot(T100, Pref3[:, 1], label="reference n=26")
ax[2].plot(T100, pso3[:, 1], "--", label="split-operator 64³")
ax[2].set(title="M3: P_S2(t)", xlabel="t / fs"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(BENCH / "figures/g1_freeze_and_convergence.png", dpi=150)

st = [c["status"] for c in man["criteria"].values()]
man["verdict"] = "FAIL" if "FAIL" in st else ("BLOCKED" if "BLOCKED" in st else "PASS")
man["previous_run"] = "manifest/g1_run1.json (scored G1.5ii FAIL without the rule-0.3 convergence check; " \
    "the unit-test failure was a test with too-small M3 basis)"
man["runtime_s"] = round(time.time() - t0, 1)
man["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                   cwd=str(HELIOS)).stdout.strip()
man["git_worktree_changes"] = subprocess.run(["git", "status", "--porcelain", "benchmark"], capture_output=True,
                                             text=True, cwd=str(HELIOS)).stdout.splitlines()
man.update(record())
(BENCH / "manifest/g1.json").write_text(json.dumps(man, indent=2))
print(f"\nG1 verdict: {man['verdict']}   ({man['runtime_s']} s)")
