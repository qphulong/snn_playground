# ECAPA on spike encodings — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract input-layer spike counts for 6 spike encodings (+ log-mel) on vox2 s01-05 and vox1, then train the lab_02_ceiling ECAPA on each and rank them.

**Architecture:** The lab copies lab_02_ceiling's tooling (Kaggle CPU extraction notebook, launcher, fetcher, verifier, ECAPA reader, GPU notebook builder) and adds `spike_encodings.py` (drives + adaptive-LIF / delta spike generators, bit-exact to lab_02's network for candidate 1) and `calibrate.py` (per-encoding gains for a 20 Hz mean). One CPU session per shard writes all encodings; the reader gains a `spikes` input kind.

**Tech Stack:** Python 3, numpy, numba (local bit-exact test only), torch/torchaudio, gammatone, Kaggle API; venv at `/home/qphulong/workspace/snn_playground/venv`.

**Spec:** `fingerprint_lab/lab_02_ecapa_on_spike_encoding/DESIGN.md` (approved 2026-10-27).

## Global Constraints

- 80 input neurons per encoding; mean input rate 20 Hz on the calibration clips (vox2 shard01 training clips only, never vox1).
- Adaptive LIF = lab_02 `network.DEFAULTS` input layer: tau_m 40, tau_a 100, tau_current 1, beta 1, v_th_in 1, refrac 2 ms; input noise `encoders.NOISE_1MS` drawn in the current step (as `zca_current`). Candidate 5 (delta) has no LIF.
- Spike counts per 10 ms bin, stored 4-bit (clip 0-15), two per byte -> (F, 40) uint8 per row.
- Data: vox2 s01-05 train (k = 8 picks/session, clean + 1 augmented copy, lab_02 seeds), vox1 dev_01-07 eval (k = 8, clean). Clips up to 8 s.
- Reader: lab_02_ceiling `ceiling.py` recipe unchanged (C 512, AAM m 0.2 s 30, Adam 1e-3 x0.97, wd 2e-5, batch 256, 2 s crops, SpecAugment); 10 epochs for the screen.
- Lab rules (user): never push / launch without the user's "go"; no deletions or commits without OK; heartbeat in every notebook and check logs after every launch; the user uploads datasets; never print tokens.

## Review Focus

- A clip shorter than one 10 ms bin or shorter than 2 s (crop wrap) must still produce a valid row — test in Task 4 (`test_short_clip_row`).
- An encoding whose bins exceed 15 spikes must clip, not wrap around, in the 4-bit pack — test in Task 1 (`test_pack4_clips`).
- The candidate-1 spikes must equal the SNN's input spikes for the same current, or the "spiking loses identity" reading is about a different neuron — test in Task 1 (`test_lif_matches_network`).
- Calibration must never touch vox1 (speaker leak into the eval) — assert in Task 3 (`calibrate.py` refuses roots containing `vox1`).
- A Kaggle session that never logs, or a shard mount error, must be visible — heartbeat + `watch_sessions.py` after launch (Tasks 5, 8), as in the ceiling lab.

---

### Task 1: Lab scaffold, adaptive-LIF spike generator, 4-bit pack

**Files:**
- Create: `lab_02_ecapa_on_spike_encoding/{README.md,DIARY.md}`, `snnfp/` (copy `__init__.py`, `encoders.py`, `audio.py` from lab_02_ceiling; `network.py` from lab_02, used only by the test), `calibration/calibration_B_hz20_in20.json` (copy)
- Create: `spike_encodings.py`
- Test: `test_encodings.py`

**Interfaces:**
- Produces: `lif_counts(I: np.ndarray (N, T) float32, bin_ms: int = 10) -> np.ndarray (N, ceil(T/bin_ms)) uint16` — spike counts of the lab_02 input layer driven by current `I` (noise already in `I`).
- Produces: `pack4(c: (F, 80) int) -> (F, 40) uint8` (clip 0-15, neuron 2j low nibble, 2j+1 high), `unpack4(p: (F, 40) uint8) -> (F, 80) uint8`.

- [ ] **Step 1:** Copy the files listed above; README states the lab's question and links DESIGN.md; DIARY gets an "opened" entry (user opened it 2026-10-27).
- [ ] **Step 2: Write failing tests**

```python
def test_lif_matches_network():          # bit-exact vs lab_02 Network input layer
    rng = np.random.default_rng(0)
    I = (rng.random((80, 3000)) * 0.08).astype(np.float32)
    net = Network(make_params(n_bands=20, n_types=4, hpb=2, R=5, wrap=False, n_epochs=1))
    r = net.run(I, 0, frame_ms=10)
    c = lif_counts(I, 10)
    assert (c.sum(1) == r["in_counts"]).all() and (c == r["in_frames"]).all()

def test_pack4_roundtrip_and_clips():
    c = np.random.default_rng(1).integers(0, 20, (7, 80))
    assert (unpack4(pack4(c)) == np.minimum(c, 15)).all() and pack4(c).shape == (7, 40)
```

- [ ] **Step 3:** Run `venv/bin/python -m pytest fingerprint_lab/lab_02_ecapa_on_spike_encoding/test_encodings.py -v` → FAIL (no `encodings`).
- [ ] **Step 4:** Implement in `spike_encodings.py`; the LIF loop vectorised over neurons in numpy, same update order as the kernel: `v += (-v - a)/tau_m + I/tau_current; a -= a/tau_a; s = (v > 1) & (t - last >= 2); v[s] = 0; a[s] += 1; last[s] = t`.
- [ ] **Step 5:** Tests PASS.
- [ ] **Step 6:** Commit (with the user's OK): `lab_02_ecapa_on_spike_encoding: open lab, LIF spike counts bit-exact to lab_02`.

### Task 2: The six encodings and log-mel

**Files:**
- Modify: `spike_encodings.py`
- Test: `test_encodings.py`

**Interfaces:**
- Consumes: `lif_counts`, `snnfp.encoders` (`filterbank`, `zca_features`, `zca_current`, `gamma_features`, `NOISE_1MS`, `_frame_power`, `_upsample`, `_onoff`, `onset_of`), lab_02_ceiling `features.logmel`.
- Produces: `ENCODINGS = ("zca20_4t", "zca40_sust", "zca40_on", "gamma40", "mel80_rate", "delta40")`.
- Produces: `fit_zca40(sigs: list[np.ndarray]) -> dict(mu (40,), W (40, 40))` — `calibrate_zca`'s ZCA step with 40 pooled bands (`np.array_split(range(64), 40)`), no gains.
- Produces: `drives(sig, cal) -> dict[name, (80, T) float32]` — noiseless 1 ms drive per encoding, rows in neuron order; `delta40` returns the (40, T) 1 ms gammatone log-energy instead. `cal` = the calibration dict of Task 3 (`zca20`: the shipped json's `zca`; `zca40`: `fit_zca40` output; `gains[name]` per type).
- Produces: `spikes(sig, cal, seed) -> dict[name, (80, F10) uint16]` (counts per 10 ms) and `mel80(sig) -> (F10, 80) uint8` (the ceiling lab's quantised log-mel).

Neuron layouts (DESIGN): zca20_4t = `zca_current(zca_features(sig, cal_zca20), gains_from_json)` exactly as lab_02 `Extractor.current`; zca40_sust = 40 bands x (sust ON, sust OFF); zca40_on = 40 bands x (sust ON, onset ON); gamma40 = 40 ERB channels (`centre_freqs(SR, 40, 50)`) x (sust, onset) via `gamma_features` types ("sust", "onset"); mel80_rate = log-mel dB rel. clip 99th percentile, floored at -60 dB, mapped to 0..1, upsampled to 1 ms; delta40 = up/down neuron fires each time the 1 ms log-energy moves `cal["gains"]["delta40"]` (step) above / below its last reference (send-on-delta, reference moves by one step per spike). Every LIF encoding: current = gain_type x drive + `NOISE_1MS` N(0,1) (rng `default_rng(seed)`).

- [ ] **Step 1: Write failing tests**

```python
def test_zca20_4t_equals_lab02_extractor():     # candidate 1 = the SNN's input current
    sig = load_one_vox1_clip()                   # datasets/vox1/dev_01, first file
    ex = lab02_extractor("B_hz20_in20")          # lab_02 snnfp.extract.Extractor + shipped json
    I = ex.current(ex.features(sig), 5)
    assert np.array_equal(spikes(sig, CAL, 5)["zca20_4t"], lif_counts(I, 10))

def test_shapes_and_layout():
    out = spikes(sig, CAL, 0)
    F = -(-len(sig) // 160)                      # 10 ms bins at 16 kHz (1 ms T // 10, ceil)
    assert set(out) == set(ENCODINGS)
    assert all(v.shape == (80, out["zca20_4t"].shape[1]) for v in out.values())
    assert abs(out["zca20_4t"].shape[1] - F) <= 1

def test_drives_nonnegative_and_deterministic():
    d1, d2 = drives(sig, CAL), drives(sig, CAL)
    assert all((d1[k] >= 0).all() and np.array_equal(d1[k], d2[k]) for k in d1)
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `fit_zca40`, `drives`, `spikes`, `mel80`. Local `CAL` for the tests: shipped zca20 json + `fit_zca40` and unit gains fitted on 16 vox1 clips (test-only; the real calibration is Task 3).
- [ ] **Step 4:** Tests PASS; time `spikes()` on a 5 s clip (expect < 1 s; record in DIARY).
- [ ] **Step 5:** Commit (OK).

### Task 3: 20 Hz calibration (Kaggle CPU session)

**Files:**
- Create: `calibrate.py`, `build_kaggle_notebook.py` (copy of lab_02_ceiling's, with a `--job calibrate|features` switch), `push.py`, `launch.py`, `watch_sessions.py`, `fetch_outputs.py`, `make_schedule.py` (copies)
- Output: `calibration/calibration_spikes.json`

**Interfaces:**
- Produces: `calibrate(root: str, n_cal=64, n_rate=8, target_hz=20.0, seed=0) -> dict` with keys `zca20` (shipped json `zca`, unchanged), `zca40` (`fit_zca40` on the 64 picks), `gains: {name: {type: g}}`, `achieved_hz: {name: {type: hz}}`, `picks` (labels). Picks = `fullscale.calibration`'s (`default_rng(0).choice` over `enumerate_shard(root)`). Gains: per encoding and per neuron type, geometric bisection (as `extract.calibrate_in_gain`) on the first `n_rate` clips until that type's mean rate is 20 Hz; `zca20_4t` keeps the shipped gains (it is the SNN's input) and only reports its rate; `delta40` bisects the step size.
- `calibrate.py` raises if `"vox1"` in `root`.

- [ ] **Step 1:** Test `test_calibrate_refuses_vox1` and `test_calibrate_hits_target` (on 4 local vox1 clips via a private `_calibrate_clips(sigs)` helper: every type within 20 +- 1 Hz).
- [ ] **Step 2:** Run → FAIL; implement; PASS.
- [ ] **Step 3:** Build the calibration notebook (mounts `qphulong/vox2-voices-200person-shard01`, writes `calibration_spikes.json` to /kaggle/working); **propose the push to the user, push on "go"**, check the log after ~10 min, download the json into `calibration/`.
- [ ] **Step 4:** Commit (OK) with a DIARY entry: gains and achieved rates per encoding.

### Task 4: Per-shard extraction (`features.py`) and verifier

**Files:**
- Create: `features.py` (from lab_02_ceiling's), `verify_features.py` (from lab_02_ceiling's)
- Test: `test_features.py`

**Interfaces:**
- Consumes: `spikes`, `mel80`, `pack4`, `calibration/calibration_spikes.json`; lab_02_ceiling `features.enumerate_shard`, `label_seed`, babble pool and `audio.Augmenter` (same seeds).
- Produces (flat, in `--out`): per shard prefix `<corpus>_sNN__`: `<enc>.npy` (frames, 40) uint8 packed + `<enc>_off.npy` (N+1) int64 for each of the 6 encodings; `mel.npy` (frames, 80) uint8 + `mel_off.npy` (all 8 picks); `person/session/label/aug_kind/rank.npy`; `meta.json` (calibration file name, rates, jobs, rows). Same rows for every encoding (one decode per clip). Spike seed per row = `label_seed(label, 2000 + copy)`.

- [ ] **Step 1: Failing tests** — `test_rows_consistent` (run `features.py` on 6 local vox1 clips into a tmp dir: every `<enc>_off` equals `mel_off`, row counts match `meta["rows"]`), `test_short_clip_row` (a 0.3 s clip gives one row with >= 1 bin per encoding, no crash), `test_skip_finished` (second run with the same out is a no-op).
- [ ] **Step 2:** Run → FAIL; implement; PASS.
- [ ] **Step 3:** `verify_features.py <dir>`: per shard every job a row, offsets consistent across encodings, unpacked counts <= 15, mean rate per encoding on the clean rows within 15-25 Hz (printed), clean/aug pairs, no label in two shards; totals vs expected (vox2 s01-05 rows = 2 x the clean picks of those shards as in lab_02_ceiling summaries; vox1 116,855 rows, 1,251 speakers). Test on the tmp output.
- [ ] **Step 4:** Commit (OK).

### Task 5: Kaggle extraction smoke and launch (12 sessions)

**Files:**
- Modify: `build_kaggle_notebook.py` (`--job features`), `make_schedule.py` (s01-05 + dev_01-07 over the 8 accounts' existing `prepare-fingerprint-*` notebooks), `kernels/PUSH_LOG.md`

- [ ] **Step 1:** Build a smoke (vox2 s01, `--limit 300`); **propose, push on "go"**; check the log at ~3 and ~10 min; fetch; `verify_features.py` OK; record s/row and MB/row in DIARY; set `S_PER_ROW`.
- [ ] **Step 2:** Schedule the 12 sessions; **propose, launch on "go"**; check every session's log ~10 min after launch and report silent ones to the user (user stops / asks for re-pushes).
- [ ] **Step 3:** Fetch all 12, `verify_features.py` ALL OK, flatten is already done (flat output); the user uploads (one dataset per encoding or one for all — user's choice); check the uploaded file list and sizes against local.
- [ ] **Step 4:** Commit (OK): push log, schedules, DIARY.

### Task 6: Reader: `spikes` input kind

**Files:**
- Create: `ceiling.py` (copy of lab_02_ceiling's)
- Test: `test_reader.py`

**Interfaces:**
- Produces: `ceiling.py --input {zca80, mel80, spk:<enc>}`; `spk:<enc>` reads key `<enc>` from the shard prefixes, unpacks nibbles on the GPU (`Transform.raw`: `q & 15`, `q >> 4` interleaved -> (B, T, 80) float), standardised per channel with fixed statistics of 2000 training crops (as zca80). `mel80` reads key `mel` (now all 8 picks).
- `--train` / `--eval` stay globs of `meta.json`; the screen passes `vox2_s0[1-5]__meta.json`.

- [ ] **Step 1: Failing tests** — `test_unpack_on_gpu_matches_unpack4` (Transform.raw of packed crops == `unpack4` as float, CPU), `test_spikes_train_resume` (fake flat data with a packed key: 1 epoch, then resume to 2, as the ceiling lab's local test).
- [ ] **Step 2:** Run → FAIL; implement; PASS.
- [ ] **Step 3:** Commit (OK).

### Task 7: GPU notebook and smoke

**Files:**
- Create: `build_train_notebook.py` (copy of lab_02_ceiling's), mounting the uploaded spike dataset(s) + `qphulong/vox1and2-fingerprints-tripletstdp` (zca80 reference)
- Modify: `kernels/PUSH_LOG.md`

- [ ] **Step 1:** Builder takes `--inputs` from {`zca80`, `mel80`, `spk:<enc>`}, `--epochs 10`, asserts 5 train + 7 eval shards per input, `--frames local`.
- [ ] **Step 2:** Smoke: one session, `spk:zca20_4t` + `mel80`, `--smoke`; **propose, push on "go"**; check log at ~5 min (timing line, data wait, GPU memory) and at the end.
- [ ] **Step 3:** Commit (OK).

### Task 8: The screen (8 runs) and the reading

- [ ] **Step 1:** Propose the 8 runs (6 spike encodings + zca80 + mel80 references, 10 epochs, one per account); **launch on "go"**; check logs after start, after the first epoch, and periodically; save every log to `results/` before any stop.
- [ ] **Step 2:** `results/screen.json` (per run: best EER and epoch, last EER, Rank-1, history parsed from the logs); DIARY entry with the table and the reading against DESIGN.md's rule (fixed before the runs).
- [ ] **Step 3:** Commit (OK). The rate scan (DESIGN step 2) and the 1 ms check (step 3, only if the winner is gamma40 or delta40) get their own short plan once the winner is known: they reuse `calibrate.py` (`target_hz`), `features.py` (`--encodings <winner> --hz 5,10,50,100`) and the same reader.
