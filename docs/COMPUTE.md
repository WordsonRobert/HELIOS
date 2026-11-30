# Compute notes

* Gate (Phase 1) runs CPU-only NumPy/SciPy on a 16-core laptop; G4 alone is ~3–4 days wall-clock.
* GPU work, G5 Stage B first, needs a **matrix-free** FP64 propagator: a JAX port of
  `benchmark/helios_ref/cheb.py`, validated against the G4 manifests before use. The dense
  `helios/jaxprop.py` on the `scaffold-phase2-4` branch cannot scale (see ROADMAP).
* FP64 matters: consumer GPUs (RTX 4050, T4, L4) run double precision at a small fraction of FP32;
  data-centre cards (A100/H100) do not. Benchmark one Fisher matrix before buying time.
* Order of preference: IISER cluster GPU (no session limit) → rented A100 by the hour → Colab
  (sessions capped; use checkpoints, `benchmark/helios_ref/checkpoint.py`).
* The exact Fock basis scales as n^M: small/reduced models (≤ ~6 modes) only. 24-mode pyrazine or
  39-mode thymine need ML-MCTDH/tensor networks — out of scope; say so in the paper.

## Measured costs from G4 (per job, `wall_s_this_process` in the manifests)
* Pyrazine G3a, L3 basis (33,45,33,23), Chebyshev forward propagation, 2 threads: 5,304 s and 6,040 s
  (`g4_G4P_fd_L3_r0_p0_m.json`, `g4_G4P_fd_L3_r1_p0_p.json`); max RSS ≈ 0.5 GB.
* The same model with sparse `expm_multiply` (dim 2,254,230), 2 threads: 1,885 s
  (`g4_G4P_expmfd_L3_r8_p0_m.json`); max RSS ≈ 0.9 GB.
* The whole G4 run: 574 jobs, Nov 24–29, resumed from checkpoints after each laptop crash (`benchmark/logs/RESTARTS.md`).
  The crash cause was an AMD display-firmware hang (amdgpu), not heat, power or OOM.
* G5 as registered is 1,600 forward runs: about 4 weeks with Chebyshev at ~4 concurrent jobs. Plan: the scored scales
  locally with expm, and the rest on an A100 after a pre-registered GPU-vs-reference check.
