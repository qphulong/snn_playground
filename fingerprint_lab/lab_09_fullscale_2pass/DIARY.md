# lab_09_fullscale_2pass diary

## 2026-11-23 — lab opened; step 1 (local): 2-pass versions, smoke, timing

User ("ok open lab 9", after my answers): full scale with 2 passes, all the data; augmentation = today's (noise /
babble / reverb / reverb+noise, generated in code), 1 or 2 copies decided by a `--no-aug` control; imbalance = my call,
reported first (PLAN.md); F_sparse24x3 agreed; fingerprint = mean of the weight snapshots during pass 2 (not the weights
at the end of pass 2), i.e. `n_epochs=2, snap_from=1`, as lab_08_pass_protocol's P2 runs.

**Versions** `P2_s0/1/2` differ from F_sparse24 / _s1 / _s2 only in n_epochs (16 -> 2) and snap_from (8 -> 1) (checked
in code). exc_scale = lab_08's exc_w6 values (23.238 / 22.915 / 23.238), not recalibrated: passes 1-2 are the same
passes lab_08 ran first.

**Local smoke** (vox1 dev_07, 240 windows, w6 k2, 3 networks together, 4 workers; P2 vs lab_08's 16-pass versions on the
same windows; outputs_smoke_*/, gitignored): 0 failed; input spike counts identical; hidden rate equal (about 20.6 Hz
both); the 2-pass fingerprint lies 0.10 of a stranger distance from the 16-pass one (screen: pass-to-pass jitter 0.07),
all three seeds.

**Timing (correction to my earlier "8x cheaper"):** wall time for the 3 networks together, 60 / 240 windows: 2 passes
42 / 158 s, 16 passes 82 / 353 s. Per extra window: 0.64 s vs 1.50 s -> **2 passes are about 2.3x faster end to end,
not 8x.** About 0.52 s of the 0.64 s per window is decoding + the cochlea / encoder, which the pass count does not touch;
the simulation itself is 8x cheaper (0.06 s per pass per window). The 8x figure from the screen was simulation only.

**Consequence for the wave** (largest lab_08 vox2 session 8.9 h; time ~ audio x per-window cost x (1 + copies)):
all windows (1.72x the audio of k <= 2) x 0.43 x (1 + c) / 2 -> c = 1: about 0.74x lab_08 (largest session about
6.6 h); c = 2: about 1.1x (about 9.9 h; tight against the 11.3 h stop; a shard with more long sessions than average
could pass it; chunks are resumable and `--split` exists).
