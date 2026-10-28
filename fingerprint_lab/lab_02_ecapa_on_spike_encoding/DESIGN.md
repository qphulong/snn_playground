# ECAPA on spike encodings — design (draft, for the user's review)

## Question

Which spike encoding keeps the most speaker identity in the spikes of the input layer alone?
No STDP, no hidden layer: audio -> encoder -> 80 input neurons -> their spike counts -> ECAPA-TDNN
learns speaker identity from the spikes.

Why: lab_02_ceiling showed the zca20 drive (before spiking) carries the identity (ECAPA vox1 EER
0.036, log-mel 0.029) while the SNN fingerprint reaches 0.163. The loss is somewhere between the
drive and the weights. This lab measures what spiking itself keeps, and which encoding spikes best.

## Fixed for every candidate (user)

- **80 input neurons.**
- **Mean input rate 20 Hz**, calibrated per encoding (as the SNN's `in_hz = 20`): same spike budget
  for all, and the winner plugs back into the SNN unchanged. Single neurons may fire faster at
  onsets, as now.
- **Spike generator: the SNN's adaptive LIF input neuron** (`network.DEFAULTS`: tau_m 40, tau_a 100,
  beta 1, threshold 1, refractory 2 ms, the same 1 ms input noise), except candidate 5.
- **Reader: ECAPA on spike counts per 10 ms** (80 channels), the lab_02_ceiling recipe unchanged
  (C 512, AAM m 0.2 s 30, Adam 1e-3 x 0.97/epoch, wd 2e-5, batch 256, 2 s crops, SpecAugment).

## Candidates (user: keep all 5; adaptive LIF for all but 5)

| # | encoding | 80 neurons = |
|---|---|---|
| 1 | zca20 as in the SNN (B_hz20_in20) | 20 bands x (sust ON, onset ON, sust OFF, onset OFF) |
| 2a | zca20, sustained only | 40 bands x (sust ON, sust OFF) *(my call)* |
| 2b | zca20, ON only | 40 bands x (sust ON, onset ON) *(my call)* |
| 3 | gammatone (family A encoder, scaled) | 40 ERB channels x (sustained log-energy, onset) *(my call)* |
| 4 | log-mel, rate-coded | 80 mel bands, 1 neuron each (sustained) |
| 5 | delta / threshold-crossing (no LIF) | 40 gammatone channels x (up, down) *(my call: on 1 ms log-energy)* |

*My calls, to check:* 2a and 2b use 40 zca bands where the mix needs 40 per type (2b: 40 bands x
(sust ON, onset ON) = 80). zca with 40 bands needs a new ZCA fit (40x40) on the same calibration
clips. Candidate 3 = `encoders.gamma_features` on a 40-channel ERB bank (the SNN's family A used 64
channels x 3 types). Candidate 4 drive = log-mel in dB relative to the clip's 99th percentile,
floored at -60 dB, mapped to 0..1 (the zca20 normalisation, applied to mel), interpolated to 1 ms.
Candidate 5 is reported separately ("a different spike generator at the same budget"); its step
size is calibrated to the 20 Hz mean.

## References (same 5 shards, same reader)

| run | input | source |
|---|---|---|
| `zca80` drive | the SNN's drive, no spikes | the uploaded ceiling features, shards 01-05 (all 8 clips) |
| `mel80` | 80-band log-mel, no spikes | the new extraction, all 8 clips (the uploaded mel covers only 2 of 8) |

## Data and protocol

- Train: vox2 shards **01-05** (about 1,000 speakers), the same clip picks as the SNN: up to 8 clips
  per session, each up to 8 s, clean + 1 augmented copy (same seeds), about 250k rows.
- Eval: all of vox1 dev (7 shards, 116,855 clips, 1,251 speakers), clean, whole clip, the lab_02
  `ann_backend.verify` protocol (same-session pairs excluded), as every earlier number.
- 20 Hz calibration on training clips of vox2 shard01, before any extraction (gain bisection as
  `extract.calibrate_in_gain`).

## Runs and order

1. **Screen:** 6 spike encodings (1, 2a, 2b, 3, 4, 5) + 2 references = 8 runs, 10 epochs each.
   Ranking by best EER over the 10 epochs; last-epoch EER reported next to it.
2. **Rate scan (winner only):** the winning encoding at mean rates 5, 10, 20, 50, 100 Hz (5 runs, one
   is the screen run). Shows what the 20 Hz budget costs; a faster optimum is a finding, not a switch.
3. **1 ms check (only if the winner is 3 or 5):** the winner with 1 ms spike trains instead of 10 ms
   counts. zca20 and log-mel hold nothing finer than their 10 ms frames, so for them it is skipped.

Scope: the 5-shard screen only. A full-scale run is a separate decision for later.

## Reading (proposed, fixed before any run)

- A spike encoding within about 20 % of the zca80 drive (EER <= ~1.2x the drive's on this subset):
  spiking at 20 Hz keeps the identity -> the SNN's loss is in the STDP / weight step.
- A spike encoding much worse than the drive (toward the SNN's level): 20 Hz spiking itself loses
  the identity; the rate scan then shows whether more spikes recover it.
- The best encoding is the one to carry back to the SNN (at 20 Hz), whatever the reading.

## Implementation (my calls)

- One Kaggle CPU session per shard computes all 7 outputs (6 spike encodings + log-mel) from one
  audio decode: 5 vox2 + 7 vox1 = **12 sessions**, about 3-4 h each (two gammatone banks, 64 and 40
  channels, plus 6 LIF / delta runs at 1 ms). Heartbeat and the lab_02_ceiling launcher / fetcher.
- Storage: spike counts per 10 ms, 4-bit (0-15, clipped; the 2 ms refractory caps a LIF neuron at 5
  per 10 ms bin, delta neurons are clipped at 15), two per byte: about 20 KB per row per encoding; log-mel uint8 as in the ceiling lab.
  About 7 GB per encoding, about 50 GB in total. Flat layout `<corpus>_sNN__<encoding>__<file>`,
  one Kaggle dataset per encoding (or one for all; the user's choice at upload).
- Reader: `ceiling.py` with a `spikes` input kind (unpack, counts as float, fixed per-channel
  standardisation from 2000 training crops, as zca80). Frames staged to local disk as now.
- Checks before the launch: the extracted zca20 LIF spikes match the SNN extractor's input spike
  counts (`in_frames`) on a few clips (same rate, same per-neuron counts up to noise); each
  encoding's measured mean rate on the calibration clips is 20 Hz; a 300-clip Kaggle smoke.

## Cost (to be confirmed by the smoke)

- Extraction: 12 CPU sessions in parallel across the accounts.
- Screen: about 1,000 steps per epoch, about 5 min + 2.5 min eval -> about 75 min per run; 8 runs
  about 10 GPU-hours, in parallel across accounts (about 1.5 h wall).
- Rate scan: 12 more CPU sessions (5 + 7 shards), each computing the winner's encoding at the 4 extra
  rates together, + 4 GPU runs (about 5 GPU-hours).
