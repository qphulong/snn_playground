# Ceiling check — design (approved 2026-10-25)

## Question

How much speaker identity is in the input the SNN receives? Every lab_01/lab_02 network sees only
the zca20 encoding (20 bands x ON/OFF, 25 ms / 10 ms frames). No fingerprint computed from it can
carry more identity than the input itself. A strong standard speaker model trained directly on
that input, with no SNN, measures the best EER this input allows on our protocol.

Target context: the SNN fingerprint is at 0.163 (lab_01 v64). The user's goal is about 0.05, a few
times a properly trained ECAPA (about 1-2 %; the earlier 0.0624 ECAPA run was handicapped: 1 clip
per session, no augmentation, 2 s).

## Reading rule (fixed before any run)

- zca ceiling well above 0.05 (say >= 0.10): no network on this input can reach the target ->
  change the encoding first (more bands, finer timing, pitch).
- zca ceiling well below 0.05 (say <= 0.03): the information is in the input; the SNN / STDP step
  loses it -> work on the learning rule or the readout.
- In between: both matter; decide with the user.
- Valid only if the mel control trains properly (EER in the low single digits on our protocol);
  otherwise the recipe, not the input, is the limit and the zca number says nothing.

## Runs

| run | input (10 ms frames) | purpose |
|---|---|---|
| `zca80` | the SNN's drive: 40 ON/OFF channels + their 40 onset channels (exactly what the input layer integrates, before its LIF and 1 ms noise) | **the ceiling** |
| `mel80` | standard 80-band log-mel (25 ms / 10 ms) | control: the same recipe on a full input |
| ~~`zca20`~~ | the 20 whitened bands z before the ON/OFF clipping | skipped (user, 2026-10-25) |

The 1 ms drive the SNN sees is a linear interpolation of the 10 ms frames, so 10 ms frames lose
nothing. The ZCA matrix is the one in `calibration/calibration_B_hz20_in20.json` (the full-scale
SNN's), so zca80 is bit-for-bit the SNN's input before interpolation.

## Model and training (identical for every run; only the input differs)

- ECAPA-TDNN, C = 512 (about 7M parameters; the reference reports about 1 % on Vox1-O at C = 512),
  192-d embedding, input 80 channels (zca20: 20). Ported from `training/be_ann_w_fingerprints/
  ecapa_baseline.ipynb` (TaoRuijie recipe) with its fbank front-end replaced by precomputed frames.
- AAM-softmax m 0.2, s 30; Adam lr 1e-3, x 0.97 per epoch, wd 2e-5; batch 256 if it fits a 16 GB T4.
- 2 s random crops; SpecAugment-style time and frequency masks on the frames (both inputs).
- Audio augmentation baked in, the same as the SNN's: 1 corrupted copy per training clip
  (noise / babble / reverb / reverb+noise, `snnfp/audio.Augmenter`, same seeds).
- Checkpoint every epoch; resume across Kaggle sessions (12 h limit). Epochs: proposed 40.

## Data

- Train: vox2 dev (31 shards), the same clip picks as the SNN (`fullscale.enumerate_shard`), each
  clip up to 8 s, clean + 1 augmented copy.
- Eval: vox1 dev (7 shards), the same 116,855 clips as the SNN full scale, clean, up to 8 s.
  Embedding = one forward pass over the whole clip.
- Metric: ann_backend's protocol (session-free all-pairs cosine EER, Rank-1), so the number sits
  next to 0.163.
- Features precomputed on Kaggle CPU (gammatone is the cost, about 0.2 s per 5 s clip), uploaded by
  the user as datasets, then read by the GPU runs. Storage, int8-quantised (ON/OFF needs only
  |z| <= 3): zca about 10 KB per clip, mel about 40 KB per clip.

## Decisions (user, 2026-10-25)

**1a, C = 512, 40 epochs, no zca20 run.** zca80 uses the SNN's exact training data (up to 8 clips per
session + 1 augmented copy each, 1.56M rows); the mel80 control uses 2 of those 8 picks per session
(+ their augmented copies). The options as they were offered:

1. **Clips per session.** The SNN used up to 8 (781,009 clean + as many augmented = 1.56M rows).
   - (a) k = 8, zca only: 15.6 GB, same data as the SNN; mel control at k = 2 (23 GB).
   - (b) k = 2 for both (about 290k clean + 290k augmented): zca 5.8 GB, mel 23 GB; a matched pair,
     cheaper. A k = 2 ceiling is pessimistic (less data); if it lands above 0.05, rerun zca at k = 8
     before concluding.
2. **Model size** C = 512 (proposed) or the reference C = 1024 (slower, about 15M parameters).
3. **Epochs** 40 (proposed), about 1-2 Kaggle GPU sessions per run, to be measured by a smoke run.
4. **Run zca20** too, or only zca80 + mel80.

## Cost (to be confirmed by a smoke run)

- Feature extraction: about 38 CPU sessions at k = 8, or about 10 at k = 2 (several shards each).
- Training: per run 1-2 GPU sessions (2 or 3 runs), max 2 GPU sessions at a time per account.
