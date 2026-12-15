# 57F: W_E's key part zeroed at 0.25 of the grok and kept at 0 (DESCRIPTIVE; src/v57z_summary.py)

Cells: T / sustained T (steps from the start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).

| base | nothing changed (ct32 restart) | key part held | random part held | key part zeroed and kept at 0 | random part zeroed and kept at 0 |
|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 21150 / 21820 (final clean acc 1.000, 22490 steps run) | 31310 / 31440 (final clean acc 1.000, 32700 steps run) | 22290 / 22830 (final clean acc 1.000, 23620 steps run) | 16620 / 17200 (final clean acc 0.999, 18280 steps run) | 17400 / 18330 (final clean acc 0.987, 19420 steps run) |
| zp113_f03_tf_s4 | 8010 / 8010 (final clean acc 1.000, 9160 steps run) | 9290 / 9290 (final clean acc 1.000, 10450 steps run) | 8100 / 8100 (final clean acc 1.000, 9240 steps run) | 10790 / 10790 (final clean acc 0.999, 12180 steps run) | 7420 / 7420 (final clean acc 0.999, 8630 steps run) |
| zp113_f03_tf_s5 | 20970 / 21480 (final clean acc 1.000, 22540 steps run) | never / never (final clean acc 0.073, 32700 steps run) | 21470 / 21860 (final clean acc 0.997, 23180 steps run) | 24880 / 24880 (final clean acc 1.000, 26010 steps run) | 16950 / 17760 (final clean acc 0.992, 18850 steps run) |
| zp113_f03_wd3_s3 | 6270 / 6270 (final clean acc 1.000, 7340 steps run) | 8320 / 8320 (final clean acc 1.000, 9380 steps run) | 6600 / 6600 (final clean acc 1.000, 7670 steps run) | 5550 / 5550 (final clean acc 1.000, 6600 steps run) | 3990 / 3990 (final clean acc 1.000, 5070 steps run) |
| zp113_f03_wd3_s4 | 2740 / 2740 (final clean acc 1.000, 3810 steps run) | 2770 / 2770 (final clean acc 1.000, 3830 steps run) | 2850 / 2850 (final clean acc 1.000, 3930 steps run) | 3490 / 3490 (final clean acc 1.000, 4540 steps run) | 1630 / 1630 (final clean acc 0.999, 2740 steps run) |
| zp113_f03_wd3_s5 | 11900 / 11900 (final clean acc 1.000, 12950 steps run) | 17580 / 17580 (final clean acc 1.000, 18690 steps run) | 12170 / 12170 (final clean acc 1.000, 13210 steps run) | 10210 / 10210 (final clean acc 1.000, 11300 steps run) | 7040 / 7040 (final clean acc 1.000, 8130 steps run) |

Never reached clean accuracy 0.95 within the budget: nothing changed (ct32 restart): 0; key part held: 1; random part held: 0; key part zeroed and kept at 0: 0; random part zeroed and kept at 0: 0

## Keys each run ends with (definition B at its last checkpoint) and how many are among the zeroed keys

Normal-range K: largest K among bases, restart and hold runs = 5. Zeroed runs with K <= 5 are labelled 'Fourier circuit' (line fixed before any result).

| base | zeroed keys (base's last checkpoint) | nothing changed (ct32 restart) | key part held | random part held | key part zeroed and kept at 0 | random part zeroed and kept at 0 |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | [11, 29, 41] (K = 3; 3 of 3 in zeroed) | [11, 23, 42] (K = 3; 1 of 3 in zeroed) | [11, 29, 41] (K = 3; 3 of 3 in zeroed) | [14, 23, 30, 42] (K = 4; 0 of 4 in zeroed, Fourier circuit) | [11, 29, 41] (K = 3; 3 of 3 in zeroed, Fourier circuit) |
| zp113_f03_tf_s4 | [8, 26, 54] | [4, 8, 26, 35, 54] (K = 5; 3 of 5 in zeroed) | [4, 8, 26, 54] (K = 4; 3 of 4 in zeroed) | [4, 8, 26, 54] (K = 4; 3 of 4 in zeroed) | [4, 14, 32, 35, 41] (K = 5; 0 of 5 in zeroed, Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in zeroed, Fourier circuit) |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | [28, 41, 46, 47] (K = 4; 4 of 4 in zeroed) | [28, 46] (K = 2; 2 of 2 in zeroed) | [28, 41, 46, 47] (K = 4; 4 of 4 in zeroed) | [10, 12, 23, 29] (K = 4; 0 of 4 in zeroed, Fourier circuit) | [41, 46, 55] (K = 3; 2 of 3 in zeroed, Fourier circuit) |
| zp113_f03_wd3_s3 | [23, 29] | [23, 29] (K = 2; 2 of 2 in zeroed) | [11, 29, 30] (K = 3; 1 of 3 in zeroed) | [23, 29] (K = 2; 2 of 2 in zeroed) | [30, 38, 41] (K = 3; 0 of 3 in zeroed, Fourier circuit) | [23, 29, 30] (K = 3; 2 of 3 in zeroed, Fourier circuit) |
| zp113_f03_wd3_s4 | [8, 26, 54] | [8, 26, 54] (K = 3; 3 of 3 in zeroed) | [8, 26, 54] (K = 3; 3 of 3 in zeroed) | [26, 54] (K = 2; 2 of 2 in zeroed) | [14, 35, 41] (K = 3; 0 of 3 in zeroed, Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in zeroed, Fourier circuit) |
| zp113_f03_wd3_s5 | [41, 47] | [41, 47] (K = 2; 2 of 2 in zeroed) | [34, 41, 46] (K = 3; 1 of 3 in zeroed) | [41, 47] (K = 2; 2 of 2 in zeroed) | [28, 31, 46] (K = 3; 0 of 3 in zeroed, Fourier circuit) | [34, 41, 46] (K = 3; 1 of 3 in zeroed, Fourier circuit) |
