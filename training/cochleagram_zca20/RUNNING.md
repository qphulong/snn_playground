# Running the `cochleagram_zca20` SNN architecture sweep on Kaggle

There are two stages. Stage 1 (CPU) makes the fingerprints, and stage 2 (GPU) trains and scores
the backend on them.

| stage | notebook | accelerator | time |
|---|---|---|---|
| 1. fingerprints | `prepare_fingerprints.ipynb` | None (CPU) | ~3.5 h per variant on Kaggle (10 variants) |
| 2. backend | `ann_backend.ipynb` | GPU | ~15–25 min (reader mode) + ~30–45 min (snn mode) |

---

## Stage 1: `prepare_fingerprints.ipynb`

### Setup (once)

1. Upload `prepare_fingerprints.ipynb` to Kaggle as a new notebook.
2. **Add Input** → attach the `vox1-voices` dataset. The config expects
   `INPUT_ROOT = "/kaggle/input/datasets/qphulong/vox1-voices"`; change it if the sidebar shows a
   different path.
3. Settings: **Accelerator = None**, **Internet = On** (the first cell installs `gammatone` and
   `brian2`).

### A. Smoke check (~15–20 min, do this first)

1. In the config cell, set `SMOKE = True`. This runs all 10 variants on 40 clips each.
2. Run all.
3. Check the table printed by the last cell:

   | column | expected |
   |---|---|
   | `hid Hz` | ≈ 5 for every variant (the rate-matching target) |
   | `hid silent%` | near 0 |
   | `s/clip` | ≈ 5.4 on Kaggle (seconds per clip per worker) |

   If something looks wrong, stop and report the table before spending real sessions.
   Smoke files are saved as `*_smoke.npz`, and the backend ignores them.

### B. Real runs

1. Set `SMOKE = False`.
2. In the config cell, **uncomment exactly one** `VARIANTS_TO_RUN` line. Each line is one run of
   2 variants (~3.5 h each on Kaggle, measured 2026-10-04 → ~7 h per run, well under 12 h):

   ```python
   VARIANTS_TO_RUN = ["h40", "h160"]
   #VARIANTS_TO_RUN = ["base", "r1"]
   #VARIANTS_TO_RUN = ["r2", "r5"]
   #VARIANTS_TO_RUN = ["pair", "noinh"]
   #VARIANTS_TO_RUN = ["typesplit", "wrap"]
   ```

   Five runs cover all 10 variants. Skip a line if that variant's npz already came out of an
   earlier run.

3. Start each with **Save Version → Save & Run All (Commit)**. A commit keeps running after you
   close the browser, up to the 12 h limit. An interactive session can time out when idle.
4. If your account allows several sessions at once, make one copy of the notebook per session
   and run them in parallel.
5. Each variant is saved as soon as it finishes, as `fp_zca20_<variant>.npz` in the version's
   **Output** tab.
6. **Time budget.** A commit killed at Kaggle's 12 h limit probably loses its outputs, including
   the variants that had finished. To avoid that, the notebook checks before each variant whether
   it can still finish within `RUN_BUDGET_H` (11 h). If not, it stops cleanly and saves what's
   done. The estimate is the slowest variant so far × 1.1, scaled up for larger hidden layers
   (3.6 h before the first variant is measured). The last line lists any variant **not run**; put
   those in the next session's `VARIANTS_TO_RUN`.

### C. Collect the outputs

Create one Kaggle dataset (e.g. `vox1-fingerprints-zca20`) from the output npzs. You can add each
session's files as a new dataset version, or attach each notebook's output separately. The
backend searches all of `/kaggle/input` for `fp_zca20_*.npz`, so the folder layout doesn't matter.

---

## Stage 2: `ann_backend.ipynb`

Re-reads the same npzs; no new extraction. Two modes, run in this order. Uncomment one line in the
config cell:

```python
MODE = "reader"    # stage A: ANN sweep, choose the reader on dev EER
#MODE = "snn"      # stage B: all SNN variants with READER fixed
```

1. Upload `ann_backend.ipynb`, attach the fingerprint dataset, set **Accelerator = GPU**
   (use **T4** if a P100 fails with `no kernel image is available`).
2. **Stage A, `MODE = "reader"`** (~15–25 min): 4 readers (`mlp`, `mlp_small`, `cnn_small`,
   `cnn_old`) × `base`, `typesplit` × `full`, `ratesonly`, `inputonly` × 2 seeds = 48 runs.
   The last cell prints `-> recommended READER = "..."`, chosen on **dev** EER only.
3. **Stage B, `MODE = "snn"`** (~30–45 min): set `READER = "<recommended>"`, then run all 10
   variants × `full`, `ratesonly`, `wshuf`, `inputonly` × 3 seeds = 120 runs.
4. Paste back the summary table from each stage.

How a run works:
- 200 of the 1000 train speakers are held out as **dev** (same 200 for every variant).
- Up to 30 epochs, early stop after 6 without dev improvement. `*best` marks each epoch that
  improves dev EER. The reported number is **test EER at the best-dev epoch**, so the test set is
  never used for choosing anything.
- Each finished run is saved to `/kaggle/working/runs/<mode>/...json` and skipped on a re-run in
  the same session.

---

## Round 4: attribution control (`old`) + `weightsonly`

Two jobs: one CPU extraction, then two GPU backend runs.

### Step 1: extract `old` (CPU, `prepare_fingerprints.ipynb`)

`old` = Round 1's extractor exactly (gammatone 192 input, 192 hidden, R = 11, wrap, original
weight cap, **no rate matching**) on the same 2 s clips.

1. Open the prepare notebook (attached to `vox1-voices`, Accelerator = None, Internet = On).
2. Config cell: `SMOKE = False` and this line uncommented (it's the default now):
   ```python
   VARIANTS_TO_RUN = ["old"]
   ```
3. **Save Version → Save & Run All (Commit).** Expect ~2–5 h (no drive calibration for `old`).
4. When it finishes: the Output tab has `fp_zca20_old.npz` (~250–300 MB; the image is
   (3, 23, 192)). Add it to your fingerprint dataset as a **new version**, next to the 10 others.
   Check the last cell's table: `old` should show `exc_scale 1.000` and `hid Hz` around 1–2.

### Step 2: backend (GPU, `ann_backend.ipynb`)

Attach the updated dataset (11 npzs), Accelerator = GPU T4.

**2a. `attrib` mode** (~20–30 min): `base` vs `old`, readers `mlp` and `cnn_old`, all 5 controls,
3 seeds = 60 runs.
```python
#MODE = "reader"
#MODE = "snn"
MODE = "attrib"
```

**2b. `snn` mode again** (~30 min): same as Round 3 plus the new `weightsonly` column, for all 10
zca20 variants (`old` is excluded automatically).
```python
#MODE = "reader"
MODE = "snn"
#MODE = "attrib"

READER = "mlp"
```

Run 2a and 2b as two separate runs (or two commits) and paste back both summary tables.

**How to read `attrib`:**

| what you see for `old` | meaning |
|---|---|
| `r-f` > 0 (3/3 seeds) under both readers | Round 1's weight effect holds on 2 s / 6400-clip data → zca20 or rate matching broke it |
| `r-f` < 0 like `base` | the flip comes from data scale / clip length / reader, not from zca20 |
| mixed between readers | feature count matters (`old` has ~6× more weight cells than `base`); see `cnn_old` row |

`wonly` (weights alone) below 0.5 means the weights carry speaker identity by themselves; compare
it with `input` to see how much.

---

## Reading the summary tables

**Stage A (`reader`):** one row per reader × variant; each control shows `test mean±SD (dev mean)`.
The reader with the lowest mean dev EER over all rows is recommended.

**Stage B (`snn`):** one row per variant; each control shows test EER mean ± SD over 3 seeds.

| column | meaning |
|---|---|
| `r-f` | `ratesonly − full`: > 0 means the STDP weights add speaker identity beyond firing rates |
| `w-f` | `wshuf − full`: > 0 means the gain needs the clip's **own** weights |
| `i-f` | `inputonly − full`: > 0 means the SNN adds identity beyond its own input firing rates |
| `+` | how many of the 3 seeds have that gap > 0 (gaps are paired per seed) |

A gap is only convincing if it's positive in 3/3 seeds and larger than the seed SD.
Reference points: input rates read by LDA 0.326 / MLP 0.3335 (Phase 1, same clips, no dev split);
Round 1 of the old gammatone pipeline had `r-f` = +0.0212 at much larger data scale.

---

## Variants

Each changes one thing from `base`.

| variant | change |
|---|---|
| `base` | 80 hidden (4 per band), radius R = 3, no wrap-around, triplet STDP, lateral inhibition |
| `r1` / `r2` / `r5` | radius R = 1 / 2 / 5 (the kernel is 0 at d = R, so `r1` = own band only) |
| `h40` / `h160` | 2 / 8 hidden neurons per band |
| `pair` | pair STDP only (no triplet term) |
| `noinh` | no hidden→hidden inhibition |
| `typesplit` | each hidden neuron receives only one input type (sust ON / onset ON / sust OFF / onset OFF) |
| `wrap` | the old network's circular band distance (band 19 neighbours band 0) |
| `old` | reference: Round 1's extractor exactly (gammatone 192 in, 192 hidden, R = 11, wrap, no rate matching) |

Every variant's excitatory weight cap is calibrated so hidden neurons average 5 Hz (`exc_scale`,
saved in each npz). Without this, the decorrelated zca20 input leaves ~96% of hidden neurons
silent.
