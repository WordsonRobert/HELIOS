"""G4 driver: applies the registered order and decision rules (REGISTRATION.md R4) and keeps a
memory-gated pool of runs.py jobs busy until G4 can be scored. Changes only how many jobs run at once,
never what a job computes.

Plan (re-derived from the manifests after every finished job, via g4_score's own functions):
  * ladder, per family: the lowest pair (k at 1 fs, k+1 at 0.5 fs) not yet evaluated; the first passing
    pair fixes s_ref; a failed pair moves to the next; all failed -> that family is BLOCKED (no more jobs);
  * G4S split-operator X_ind and check (independent of s_ref, start at once);
  * at s_ref: every FD propagation (11 steps x P params x +-) and, for G4P, expm at s_ref and s_ref+1;
  * once a family's FD sweep is complete: r* -> the independent FD at h* (G4S split-operator, G4P expm).
Launch rule: MemAvailable - (memory still to be claimed by running jobs) - estimate >= 1.5 GB; no core
cap. The longest job that fits is launched first (a big job that does not fit yet never blocks a
smaller one). A job killed by a signal is relaunched and resumes from its checkpoint (up to 5
times); a job that exits with an error is not retried and is reported. Jobs already running outside the
driver are left alone. Writes logs/g4_driver.log and logs/g4_driver_status.json; at the end runs
g4_score.py and render_report.py.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import g4_score as gs  # noqa: E402

from helios_ref.provenance import require_helios  # noqa: E402

BENCH, MAN = c.BENCH, c.BENCH / "manifest"
PY = "/home/wordson22/miniconda3/envs/helios/bin/python"
HEADROOM_MB = 1536
THREADS = "2"
LOG = BENCH / "logs" / "g4_driver.log"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return 0.0


def rss_mb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


# ---------------------------------------------------------------- jobs
def sg(s):
    return "p" if s > 0 else "m"


def dim_of(fam, rung):
    f = c.FAMILIES[fam]()
    return f.base.n_states * int(np.prod(f.ladder[rung])), f


# cost = rough hours under the 2026-11-24 load, only for ordering (longest first); calibrated on
# G4P TL L2 (2.3 h), G4P TL L3 at 0.5 fs (~11 h) and the G4S split-operator (1 fs per ~140 s)
K_TL, K_SO, K_EXPM = 2.6e-7, 6.6e-11, 3e-7


def job(tag, args, est_mb, cost):
    return {"tag": tag, "args": args, "est": est_mb, "cost": cost}


def tl_job(fam, k, big):
    dim, f = dim_of(fam, k)
    P, M = len(f.params), f.base.n_modes
    est = dim * 16 * ((P + 1) * 7 + (M + 1)) / 2**20 + 400
    return job(f"{fam}_tl_L{k}_dt{0.5 if big else 1.0}", ["tl", "--family", fam, "--rung", str(k)] + (["--big"] if big else []),
               est, K_TL * dim * (P + 1) * (2 if big else 1))


def fd_job(fam, k, ri, i, s):
    dim, f = dim_of(fam, k)
    return job(f"{fam}_fd_L{k}_r{ri}_p{i}_{sg(s)}",
               ["fd", "--family", fam, "--rung", str(k), "--ri", str(ri), "--param", str(i), "--sign", str(s)],
               dim * 16 * (10 + f.base.n_modes + 1) / 2**20 + 400, K_TL * dim)


def so_grid(role):
    b = json.loads((MAN / "g4_box_G4S.json").read_text())
    return int(np.prod(b["npts_big"] if role == "check" else b["npts"]))


def so_est(points, N=4):
    return points * (N * N * 8 * 2 + N * 8 + N * 16 * 6 + 8) / 2**20 + 600


def so_job(role):
    pts = so_grid(role)
    return job(f"G4S_so_{role}", ["so", "--role", role], so_est(pts), K_SO * pts * (40000 if role == "check" else 20000))


def sofd_job(ri, i, s):
    pts = so_grid("ind")
    return job(f"G4S_sofd_r{ri}_p{i}_{sg(s)}", ["sofd", "--ri", str(ri), "--param", str(i), "--sign", str(s)],
               so_est(pts), K_SO * pts * 20000)


def expm_est(fam, k):
    dim, f = dim_of(fam, k)
    nnz = dim * (1 + 2 * f.base.n_modes + 2)
    return dim, nnz * 12 * 3 / 2**20 + dim * 16 * 14 / 2**20 + 600


def expm_job(k):
    dim, est = expm_est("G4P", k)
    return job(f"G4P_expm_L{k}", ["expm", "--rung", str(k)], est, K_EXPM * dim)


def expmfd_job(k, ri, i, s):
    dim, est = expm_est("G4P", k)
    return job(f"G4P_expmfd_L{k}_r{ri}_p{i}_{sg(s)}",
               ["expmfd", "--rung", str(k), "--ri", str(ri), "--param", str(i), "--sign", str(s)], est, K_EXPM * dim)


def done(tag):
    return (MAN / f"g4_{tag}.json").exists()


# ---------------------------------------------------------------- plan (registered rules)
def plan():
    """(list of jobs still needed, notes per family)."""
    gs.PROV.clear()
    need, notes = [], {}
    for fam in c.FAMILIES:
        f = c.FAMILIES[fam]()
        P, rungs = len(f.params), sorted(f.ladder)
        if fam == "G4S":
            need += [so_job("ind"), so_job("check")]
        res, _ = gs.score_family(fam)
        s_ref = res.get("s_ref_rung")
        if s_ref is None:
            for k in rungs[:-1]:
                pair = res["ladder_pairs"].get(f"L{k}_vs_L{k + 1}")
                if pair is not None and not pair["pass"]:
                    continue
                need += [tl_job(fam, k, False), tl_job(fam, k + 1, True)]
                break
            else:
                notes[fam] = "ladder exhausted: G4.0 BLOCKED, no further jobs"
            continue
        notes[fam] = f"s_ref = L{s_ref}"
        need += [fd_job(fam, s_ref, ri, i, s) for ri in range(len(c.FD_REL)) for i in range(P) for s in (1, -1)]
        if fam == "G4P":
            need += [expm_job(s_ref), expm_job(s_ref + 1)]
        g42 = res.get("G4.2", {})
        if "r_star_index" in g42:
            rs = g42["r_star_index"]
            notes[fam] += f", r* = {c.FD_REL[rs]}"
            if fam == "G4S":
                need += [sofd_job(rs, i, s) for i in range(P) for s in (1, -1)]
            else:
                need += [expmfd_job(s_ref, rs, i, s) for i in range(P) for s in (1, -1)]
    return [j for j in need if not done(j["tag"])], notes


def external_tags():
    """Tags of runs.py jobs running outside this driver."""
    out = set()
    r = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import runs
    for line in r:
        if "scripts/g4/runs.py" in line and "python" in line.split()[0]:
            argv = line.split("scripts/g4/runs.py", 1)[1].split()
            try:
                out.add(runs.tag_of(runs.parser().parse_args(argv)))
            except SystemExit:
                pass
    return out


# ---------------------------------------------------------------- main loop
def main():
    require_helios()
    log(f"driver start, pid {os.getpid()}, headroom {HEADROOM_MB} MB, threads per job {THREADS}")
    env = dict(os.environ, OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS)
    running, attempts, failed = {}, {}, {}
    need, notes = plan()
    log(f"plan: {len(need)} jobs needed; {notes}")
    replan, last_plan_error, prev_ext = False, 0.0, set()
    while True:
        # reap
        for tag, (p, j, fh, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[tag]
            if rc == 0:
                log(f"done {tag} ({(time.time() - t0) / 3600:.2f} h)")
                replan = True
            elif rc < 0 and attempts.get(tag, 0) < 5:
                log(f"KILLED {tag} by signal {-rc}; will resume from its checkpoint")
                need.insert(0, j)
            else:
                failed[tag] = rc
                log(f"FAILED {tag} exit {rc} (not retried; see logs/g4_{tag}.log)")
        if replan or (last_plan_error and time.time() - last_plan_error > 600):
            try:
                need, notes = plan()
                need = [j for j in need if j["tag"] not in running and j["tag"] not in failed]
                log(f"plan: {len(need)} jobs still needed; {notes}")
                last_plan_error = 0.0
            except Exception as e:                       # keep running jobs alive; retry every 10 min
                log(f"PLAN ERROR {type(e).__name__}: {e} (running jobs continue; no new launches; retry in 10 min)")
                need, last_plan_error = [], time.time()
            replan = False
        ext = external_tags() - set(running)
        if prev_ext - ext:                                    # an adopted external job ended: re-plan
            replan = True
        prev_ext = ext
        queue = sorted((j for j in need if j["tag"] not in running and j["tag"] not in ext and j["tag"] not in failed),
                       key=lambda j: -j["cost"])
        # launch (one per pass, so the new job's memory shows up before the next decision)
        if queue:
            reserved = sum(max(0.0, jj["est"] - rss_mb(pp.pid)) for pp, jj, _, _ in running.values())
            avail = mem_available_mb()
            # longest job that fits (no head-of-line blocking: a big job that does not fit yet must not
            # keep smaller ones waiting)
            fits = [x for x in queue if avail - reserved - x["est"] >= HEADROOM_MB and not done(x["tag"])]
            j = fits[0] if fits else None
            if j is not None:
                fh = open(BENCH / "logs" / f"g4_{j['tag']}.log", "a")
                p = subprocess.Popen([PY, "-B", "scripts/g4/runs.py", *j["args"]], cwd=BENCH, stdout=fh,
                                     stderr=subprocess.STDOUT, env=env)
                attempts[j["tag"]] = attempts.get(j["tag"], 0) + 1
                running[j["tag"]] = (p, j, fh, time.time())
                need = [x for x in need if x["tag"] != j["tag"]]
                log(f"start {j['tag']} (attempt {attempts[j['tag']]}, est {j['est']:.0f} MB, avail {avail:.0f} MB, "
                    f"reserved {reserved:.0f} MB, running {len(running)})")
        status = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "notes": notes,
                  "running": {t: round((time.time() - v[3]) / 3600, 2) for t, v in running.items()},
                  "external_running": sorted(ext), "pending": len(queue), "failed": failed,
                  "done_g4_manifests": len(list(MAN.glob("g4_*.json"))), "mem_available_MB": round(mem_available_mb())}
        (BENCH / "logs" / "g4_driver_status.json").write_text(json.dumps(status, indent=1))
        if not running and not queue and not ext and not last_plan_error:
            break
        time.sleep(20)
    log(f"no jobs left (failed: {failed or 'none'}); scoring")
    for script in ("scripts/g4/g4_score.py", "scripts/render_report.py"):
        r = subprocess.run([PY, "-B", script], cwd=BENCH, capture_output=True, text=True)
        log(f"{script} exit {r.returncode}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}")


if __name__ == "__main__":
    main()
