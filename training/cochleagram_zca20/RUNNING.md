# Running the `cochleagram_zca20` SNN architecture sweep on Kaggle

There are two stages. Stage 1 (CPU) makes the fingerprints, and stage 2 (GPU) trains and scores
the backend on them.

| stage | notebook | accelerator | time |
|---|---|---|---|
| 1. fingerprints | `prepare_fingerprints.ipynb` | None (CPU) | ~3.5 h per variant on Kaggle (10 variants) |
| 2. backend | `ann_backend.ipynb` | GPU | ~1–2 h for all variants |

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

1. Upload `ann_backend.ipynb`.
2. Attach the fingerprint dataset (or datasets).
3. Set **Accelerator = GPU**.
4. Run all. For each variant it trains three controls, 40 epochs each:

   | control | weight planes |
   |---|---|
   | `full` | the clip's own STDP weights |
   | `ratesonly` | constant fill (rates only) |
   | `wshuf` | another speaker's weights |

5. To score only some variants (e.g. before all npzs exist), set `VARIANTS = ["base", "wrap"]`.
   The default `None` scores every variant found.
6. **Paste back the summary table printed by the last cell.**

**Resuming:** each finished run is written to `/kaggle/working/runs/<variant>__<control>.json`,
and a re-run in the **same session** skips those. A new Kaggle session starts with an empty
working folder, so the simplest approach is to run the backend once, after all fingerprints exist.

---

## Reading the summary table

| column | meaning |
|---|---|
| `full` / `rates` / `wshuf` | mean session-free EER over the plateau (epochs 15–39), lower is better |
| `gap r-f` | `ratesonly − full`: > 0 means the STDP weights add speaker identity beyond firing rates |
| `f<r` | epochs (out of 25) where `full` beats `ratesonly` |
| `w-f` | `wshuf − full`: > 0 means the gain needs the clip's **own** weights, not just any weights |
| `best full` | best single epoch (chosen on the test set, so rank on the plateau mean instead) |
| `hidHz` | calibrated hidden firing rate for that variant |

Reference (Round 1, old gammatone pipeline, full VoxCeleb2→1): gap +0.0212, full better at 65/65 epochs.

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

Every variant's excitatory weight cap is calibrated so hidden neurons average 5 Hz (`exc_scale`,
saved in each npz). Without this, the decorrelated zca20 input leaves ~96% of hidden neurons
silent.
