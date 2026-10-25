# lab_02_ceiling diary

## 2026-10-25 — lab opened

Why: lab_02 found that neither a second STDP layer nor delay taps add identity on top of L1; that
per-clip STDP forgets its starting weights (the fingerprint is a fixed function of the clip); and
that a plain input statistic (rates + zero-lag co-activation) ties the STDP weights on the screen.
Everything the SNN learns comes from the zca20 input, so its information content is the hard limit.

The user's target is EER about 0.05 (a properly trained ECAPA is about 0.01-0.02; the earlier 0.0624
ECAPA was handicapped: 1 clip / session, no augmentation, 2 s). The SNN is at 0.163.

Plan: ECAPA-TDNN on (1) the SNN's own input frames (zca80) and (2) log-mel (control), same recipe,
same data and protocol as the SNN full scale. Reading rule fixed before any run (`DESIGN.md`):
zca ceiling >= ~0.10 -> change the encoding first; <= ~0.03 -> the STDP step loses information;
only valid if the mel control reaches the low single digits.

Status: `DESIGN.md` drafted, four decisions open for the user (clips per session, model size,
epochs, optional zca20 run). Nothing built or run yet.

## 2026-10-25 — design approved

User: 1a (zca80 on the SNN's exact data, k = 8 + 1 augmented copy; mel80 control at k = 2 of the
same picks), ECAPA C = 512, 40 epochs, no zca20 run. Next: feature extraction (Kaggle CPU), then the
training notebook; smoke runs before any full launch.
