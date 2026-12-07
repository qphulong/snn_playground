| arm | front end | trio mlp | trio lda | Δ mlp vs Zc | Δ lda vs Zc | verdict | per-seed weights mlp / lda | input reader mlp / lda (s0) | exc (s0) | hidden Hz (s0) | in_gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Z | cochlea, exc fixed (lab_08 P2 reproduction) | 0.1402 ± 0.0063 | 0.1363 | +0.0000 | +0.0000 | TIE | 0.1448 / 0.1529 ; 0.1501 / 0.1495 ; 0.1418 / 0.1562 | 0.1933 / 0.2258 | 23.896 | 20.12 | 3.1340 |
| Zc | cochlea, exc calibrated | 0.1402 ± 0.0063 | 0.1363 |  |  |  | 0.1448 / 0.1529 ; 0.1501 / 0.1495 ; 0.1418 / 0.1562 | 0.1933 / 0.2258 | 23.896 | 20.12 | 3.1340 |
| M20 | mel 20 bands | 0.1332 ± 0.0032 | 0.1304 | -0.0070 | -0.0059 | mixed | 0.1359 / 0.1448 ; 0.1384 / 0.1440 ; 0.1373 / 0.1444 | 0.1896 / 0.2202 | 23.896 | 20.07 | 3.0866 |
| M80p | mel 80 pooled to 20 | 0.1383 ± 0.0043 | 0.1269 | -0.0019 | -0.0094 | mixed | 0.1404 / 0.1415 ; 0.1436 / 0.1429 ; 0.1415 / 0.1407 | 0.1930 / 0.2306 | 23.896 | 20.10 | 3.0887 |
| G | FFT gammatone (option B) | 0.1394 ± 0.0038 | 0.1406 | -0.0008 | +0.0043 | TIE | 0.1444 / 0.1567 ; 0.1467 / 0.1506 ; 0.1453 / 0.1590 | 0.1951 / 0.2254 | 23.896 | 20.22 | 3.0803 |

Reproduction (Z vs lab_08_pass_protocol P2, weights): s0 mlp 0.1448 vs 0.1448, lda 0.1529 vs 0.1529, identical True; s1 mlp 0.1501 vs 0.1501, lda 0.1495 vs 0.1495, identical True; s2 mlp 0.1418 vs 0.1418, lda 0.1562 vs 0.1562, identical True; join 0.1402 / 0.1363 vs 0.1402 / 0.1363

C0 control per front end (input co-activation, no STDP; same readers): Zc: rates 0.1933/0.2258, c0all 0.1243/0.1252, trio 0.1402/0.1363; M20: rates 0.1896/0.2202, c0all 0.1223/0.1165, trio 0.1332/0.1304; M80p: rates 0.1930/0.2306, c0all 0.1293/0.1223, trio 0.1383/0.1269; G: rates 0.1951/0.2254, c0all 0.1234/0.1271, trio 0.1394/0.1406
