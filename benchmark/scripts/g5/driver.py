"""G5 Stage A driver (REGISTRATION.md R5): the G4 driver pattern on a fixed job list. Changes only how many
jobs run at once, never what a job computes.

Jobs (412): cheb0, the 10 Chebyshev spot-checks, the expm repeat at theta*, and the 400 Stage A expm
directions. Order (priority only): cheb0; the 5 GPU-validation expm directions; the expm repeat; the 10
Chebyshev spot-checks; then the remaining expm directions, scale 0 before scale 1, direction order.
Launch rule (as G4): MemAvailable - (memory still to be claimed by running jobs) - estimate >= 1536 MB,
plus the R5 concurrency cap MAX_JOBS (8 physical cores, 7 jobs x 2 BLAS threads + 1 core for the
desktop and the 1-thread GPU-path test). One launch per pass. A job killed by a signal is relaunched
and resumes from its checkpoint (up to 5 times); a job that exits with an error is not retried.
Writes logs/g5_driver.log and logs/g5_driver_status.json; at the end runs g5_score.py stageA and
render_report.py.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5common as g  # noqa: E402

from helios_ref.provenance import require_helios  # noqa: E402

BENCH, MAN = g.BENCH, g.MAN
PY = "/home/wordson22/miniconda3/envs/helios/bin/python"
HEADROOM_MB = 1536
THREADS = "2"                      # as G4 (also makes the expm repeat identical in settings to G4's run)
MAX_JOBS = 7
# per-job memory estimates: 1.15 x the largest measured maxrss of the same G4 job type at L3
# (G4P_expm(fd)_L3: 925.5 MB; G4P_fd_L3: 496.4 MB)
EST_EXPM, EST_CHEB = 1065.0, 571.0
LOG = BENCH / "logs" / "g5_driver.log"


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


def jobs():
    J = [{"tag": g.TAG_CHEB0, "args": ["cheb0"], "est": EST_CHEB}]
    J += [{"tag": g.tag_expm(0, d), "args": ["expm", "--scale", "0", "--dir", str(d)], "est": EST_EXPM}
          for d in g.JAX_VAL_DIRS]
    J += [{"tag": g.TAG_EXPM0_REP, "args": ["expm0"], "est": EST_EXPM}]
    J += [{"tag": g.tag_cheb(0, d), "args": ["cheb", "--scale", "0", "--dir", str(d)], "est": EST_CHEB}
          for d in g.CHEB_SPOT]
    seen = {j["tag"] for j in J}
    for k in g.STAGE_A:
        for d in range(g.N_DIR):
            t = g.tag_expm(k, d)
            if t not in seen:
                J.append({"tag": t, "args": ["expm", "--scale", str(k), "--dir", str(d)], "est": EST_EXPM})
    return J


def done(tag):
    return (MAN / f"g5_{tag}.json").exists()


def main():
    require_helios()
    g.load_directions()                                     # sha check before anything starts
    log(f"driver start, pid {os.getpid()}, headroom {HEADROOM_MB} MB, threads per job {THREADS}, max jobs {MAX_JOBS}")
    env = dict(os.environ, OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS)
    allj = jobs()
    need = [j for j in allj if not done(j["tag"])]
    log(f"plan: {len(allj)} jobs, {len(need)} still needed")
    running, attempts, failed = {}, {}, {}
    while True:
        for tag, (p, j, fh, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[tag]
            if rc == 0:
                log(f"done {tag} ({(time.time() - t0) / 3600:.2f} h)")
            elif rc < 0 and attempts.get(tag, 0) < 5:
                log(f"KILLED {tag} by signal {-rc}; will resume from its checkpoint")
                need.insert(0, j)
            else:
                failed[tag] = rc
                log(f"FAILED {tag} exit {rc} (not retried; see logs/g5_{tag}.log)")
        queue = [j for j in need if j["tag"] not in running and j["tag"] not in failed and not done(j["tag"])]
        if queue and len(running) < MAX_JOBS:
            reserved = sum(max(0.0, jj["est"] - rss_mb(pp.pid)) for pp, jj, _, _ in running.values())
            avail = mem_available_mb()
            j = queue[0]
            if avail - reserved - j["est"] >= HEADROOM_MB:
                fh = open(BENCH / "logs" / f"g5_{j['tag']}.log", "a")
                p = subprocess.Popen([PY, "-B", "scripts/g5/runs.py", *j["args"]], cwd=BENCH, stdout=fh,
                                     stderr=subprocess.STDOUT, env=env)
                attempts[j["tag"]] = attempts.get(j["tag"], 0) + 1
                running[j["tag"]] = (p, j, fh, time.time())
                need = [x for x in need if x["tag"] != j["tag"]]
                log(f"start {j['tag']} (attempt {attempts[j['tag']]}, est {j['est']:.0f} MB, avail {avail:.0f} MB, "
                    f"reserved {reserved:.0f} MB, running {len(running)})")
        ndone = sum(done(j["tag"]) for j in allj)
        status = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "total": len(allj), "done": ndone,
                  "running": {t: round((time.time() - v[3]) / 3600, 2) for t, v in running.items()},
                  "pending": len(queue), "failed": failed, "mem_available_MB": round(mem_available_mb())}
        (BENCH / "logs" / "g5_driver_status.json").write_text(json.dumps(status, indent=1))
        if not running and not queue:
            break
        time.sleep(20)
    log(f"no jobs left (failed: {failed or 'none'}); scoring")
    for script in (["scripts/g5/g5_score.py", "stageA"], ["scripts/render_report.py"]):
        r = subprocess.run([PY, "-B", *script], cwd=BENCH, capture_output=True, text=True)
        log(f"{' '.join(script)} exit {r.returncode}: "
            f"{r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}")


if __name__ == "__main__":
    main()
