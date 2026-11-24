# Compute notes

* Gate (Phase 1) runs CPU-only NumPy/SciPy on a 16-core laptop; G4 alone is ~3–4 days wall-clock.
* Phases 2–4 need hundreds of Fisher matrices and thousands of inversions. Plan: validate
  `helios/jaxprop.py` against G4's FD Jacobians (gate "J-JAX"), then run in **FP64** on GPU.
* FP64 matters: consumer GPUs (RTX 4050, T4, L4) run double precision at a small fraction of FP32;
  data-centre cards (A100/H100) do not. Benchmark one Fisher matrix before buying time.
* Order of preference: IISER cluster GPU (no session limit) → rented A100 by the hour → Colab
  (sessions capped; use checkpoints, `benchmark/helios_ref/checkpoint.py`).
* The exact Fock basis scales as n^M: small/reduced models (≤ ~6 modes) only. 24-mode pyrazine or
  39-mode thymine need ML-MCTDH/tensor networks — out of scope; say so in the paper.
