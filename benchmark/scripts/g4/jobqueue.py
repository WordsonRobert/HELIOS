"""Run a list of G4 jobs concurrently, respecting memory (REGISTRATION.md R4 execution rule):
a job starts only if MemAvailable >= its estimate + 1 GB margin (and each estimate <= 8 GB);
at most --max jobs at once; each job's arithmetic is the same as when run alone.

Job file: one job per line, "<est_MB> <tag> <runs.py arguments...>". Logs: logs/g4_<tag>.log.
Usage: python scripts/g4/jobqueue.py jobs.txt --max 4 --threads 2
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2]
PY = "/home/wordson22/miniconda3/envs/helios/bin/python"


def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobfile")
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    jobs = []
    for line in Path(a.jobfile).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            est, tag, *args = line.split()
            if float(est) > 8192:
                sys.exit(f"{tag}: estimate {est} MB exceeds the 8 GB per-job budget")
            jobs.append((float(est), tag, args))
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
               MKL_NUM_THREADS=str(a.threads))
    running, failed = [], []
    while jobs or running:
        for p, tag, fh in list(running):
            if p.poll() is not None:
                fh.close()
                running.remove((p, tag, fh))
                print(f"{time.strftime('%H:%M:%S')} done {tag} exit {p.returncode}", flush=True)
                if p.returncode:
                    failed.append(tag)
        while jobs and len(running) < a.max and mem_available_mb() >= jobs[0][0] + 1024:
            est, tag, args = jobs.pop(0)
            fh = open(BENCH / "logs" / f"g4_{tag}.log", "w")
            p = subprocess.Popen([PY, "-B", "scripts/g4/runs.py", *args], cwd=BENCH, stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
            running.append((p, tag, fh))
            print(f"{time.strftime('%H:%M:%S')} start {tag} (est {est:.0f} MB, avail {mem_available_mb():.0f} MB)",
                  flush=True)
            time.sleep(5)
        time.sleep(10)
    print("failed:", failed or "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
