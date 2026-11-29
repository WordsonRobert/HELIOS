# G4 driver restarts (append-only)

Each entry: when the run stopped, why (with evidence), the last status before the stop, and the relaunch.

## 2026-11-25 04:59:30 IST — Claude Code memory reap (not a shutdown)

* **Stop.** At 04:59:30 Claude Code stopped its background task "Restart the G4 driver" because the
  system was critically low on memory; the G4 jobs went with it. Source: task notification in the
  launching Claude session's transcript. The journal has no shutdown, OOM-kill or oomd entry at that time.
* **Cause of the memory shortage.** Non-G4 jobs started around 04:54: `train_gaussian_rungs.py --model M4i`
  (1.09 GB RSS) and `gaussian_rungs_e1_fixed.py --models M2,M3,M3p,M4` with worker processes. At 04:59:37:
  2695 MB available, swap 4051 of 4095 MB used.
* **Last status** (`logs/g4_driver_status.json`, 04:59:11): 145 g4 manifests done, 181 pending, 0 failed,
  G4S s_ref = L4. Running: G4P_tl_L3_dt1.0 (4.34 h; checkpoint at step 91 of 120, saved 04:51:36) and
  G4S_fd_L4_r4_p7_m (0.03 h, no checkpoint needed; reruns from the start).
* **Later boot end.** Boot −1 ended at 06:34:16 IST, cause unknown: no shutdown sequence and no thermal,
  MCE, panic or watchdog line was logged. AC online, battery full. The previous boot (ended 2026-11-24
  01:04:14) shows the same pattern, cause also unknown.
* **Relaunch.** 2026-11-25 07:14:26, driver pid 19020, under
  `nohup systemd-inhibit --what=sleep:idle:handle-lid-switch` (not a Claude Code background task).
  Arithmetic-source sha256 unchanged (3f60224a…bd4807); G4P_tl_L3_dt1.0 logged "RESUME from checkpoint".
  Plan after relaunch: 183 jobs needed (181 pending + the 2 interrupted jobs).

## 2026-11-25 21:34:26 IST — system freeze: amdgpu display firmware (DMCUB) hang

* **Stop.** Boot −1 ends 21:34:26 with no shutdown sequence (hard power-off after a freeze). From 19:36:54
  the kernel logged 1702 `amdgpu 0000:05:00.0 (Radeon 680M, DCN 3.1.2) DMCUB error / Error queueing DMUB
  command`; at 21:33:35 `WARNING amdgpu_dm.c:10075 dm_arm_vblank_event` (Xorg), then `flip_done timed out`
  / `commit wait timed out` on eDP-1 until the log stops. No thermal, battery/AC, suspend or new OOM entry
  (the 20:58:39 "killed by the OOM killer" lines follow a systemd reload and re-report the 16:43 kill of a
  non-G4 python3). The same DMCUB storm precedes the ends of boots −3 (2026-11-24 01:04, previously
  "cause unknown") and −4 (2026-11-18 18:50). Boot −2 (ended 2026-11-25 06:34) has none.
* **Last status** (21:34:33): 330 g4 manifests done, 23 pending, 0 failed. Running: G4S_sofd_r8_p1_m
  (ckpt step 70/100, 21:08:42), G4S_sofd_r8_p2_m (step 30, 21:26:13), G4S_sofd_r8_p2_p (step 40, 21:31:52).
  All three checkpoints pass zip CRC, all arrays finite, fingerprints equal to the current ones
  (source sha256 3f60224a…, unchanged).
* **Relaunch.** 2026-11-26 03:19:06, driver pid 10883, under `setsid nohup systemd-inhibit
  --what=sleep:shutdown:idle --mode=block` with CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1; stdout in
  logs/g4_driver_stdout_20261126_031906.log. Gates and headroom unchanged (1536 MB, 2 threads/job).
  Plan: 26 jobs needed (of 356). By the registered longest-first rule the driver started
  G4P_tl_L4_dt0.5 (est 7074 MB, never started before: fresh run); the three sofd checkpoints are kept and
  resume when memory allows.
