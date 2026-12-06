# Random-control draws for the hold and zeroing tests (POST HOC, Dec 5; src/v57r_summary.py)

Cells: T / sustained T (steps from the 0.25 start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).
Seed 0 = original draw, shared across bases with the same K; r1, r2 = one draw per base (rule 47a seeds).

| base | restart | held, seed 0 (shared) | held, draw r1 | held, draw r2 | zeroed, seed 0 (shared) | zeroed, draw r1 | zeroed, draw r2 |
|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 21150 / 21820 (final clean acc 1.000) | 22290 / 22830 (final clean acc 1.000) | 22670 / 23060 (final clean acc 1.000) | 22380 / 23050 (final clean acc 1.000) | 17400 / 18330 (final clean acc 0.987) | 20540 / 21710 (final clean acc 0.991) | 19260 / 20710 (final clean acc 0.991) |
| zp113_f03_tf_s4 | 8010 / 8010 (final clean acc 1.000) | 8100 / 8100 (final clean acc 1.000) | 8250 / 8250 (final clean acc 0.990) | 8060 / 8060 (final clean acc 1.000) | 7420 / 7420 (final clean acc 0.999) | 8030 / 8030 (final clean acc 0.994) | 7360 / 8560 (final clean acc 0.996) |
| zp113_f03_tf_s5 | 20970 / 21480 (final clean acc 1.000) | 21470 / 21860 (final clean acc 0.997) | 22380 / 22990 (final clean acc 1.000) | 22870 / 23150 (final clean acc 1.000) | 16950 / 17760 (final clean acc 0.992) | 16900 / 16900 (final clean acc 0.993) | 22950 / 24950 (final clean acc 0.985) |
| zp113_f03_wd3_s3 | 6270 / 6270 (final clean acc 1.000) | 6600 / 6600 (final clean acc 1.000) | 6530 / 6530 (final clean acc 1.000) | 6490 / 6490 (final clean acc 1.000) | 3990 / 3990 (final clean acc 1.000) | 4720 / 4720 (final clean acc 1.000) | 5310 / 5310 (final clean acc 1.000) |
| zp113_f03_wd3_s4 | 2740 / 2740 (final clean acc 1.000) | 2850 / 2850 (final clean acc 1.000) | 2830 / 2830 (final clean acc 1.000) | 2820 / 2820 (final clean acc 1.000) | 1630 / 1630 (final clean acc 0.999) | 1640 / 1640 (final clean acc 0.997) | 1410 / 1410 (final clean acc 0.998) |
| zp113_f03_wd3_s5 | 11900 / 11900 (final clean acc 1.000) | 12170 / 12170 (final clean acc 1.000) | 11810 / 11810 (final clean acc 1.000) | 11990 / 11990 (final clean acc 1.000) | 7040 / 7040 (final clean acc 1.000) | 8320 / 8320 (final clean acc 1.000) | 9070 / 9070 (final clean acc 0.998) |

Never reached clean accuracy 0.95 within the budget: held, seed 0 (shared): 0; held, draw r1: 0; held, draw r2: 0; zeroed, seed 0 (shared): 0; zeroed, draw r1: 0; zeroed, draw r2: 0

## Keys the random-zeroed runs end with (definition B, last checkpoint)

Kmax (as fixed Dec 4: bases, restart and original hold runs) = 5.

| base | base's keys | zeroed, seed 0 (shared) | zeroed, draw r1 | zeroed, draw r2 |
|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | [11, 29, 41] (K = 3; 3 of 3 in the base's keys; Fourier circuit) | [11, 23, 29] (K = 3; 2 of 3 in the base's keys; Fourier circuit) | [11, 23, 29] (K = 3; 2 of 3 in the base's keys; Fourier circuit) |
| zp113_f03_tf_s4 | [8, 26, 54] | [8, 26, 54] (K = 3; 3 of 3 in the base's keys; Fourier circuit) | [8, 26, 35, 54] (K = 4; 3 of 4 in the base's keys; Fourier circuit) | [4, 8, 26, 54] (K = 4; 3 of 4 in the base's keys; Fourier circuit) |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | [41, 46, 55] (K = 3; 2 of 3 in the base's keys; Fourier circuit) | [28, 41, 46, 47] (K = 4; 4 of 4 in the base's keys; Fourier circuit) | [28, 41, 45] (K = 3; 2 of 3 in the base's keys; Fourier circuit) |
| zp113_f03_wd3_s3 | [23, 29] | [23, 29, 30] (K = 3; 2 of 3 in the base's keys; Fourier circuit) | [29, 30, 41] (K = 3; 1 of 3 in the base's keys; Fourier circuit) | [23, 29, 30] (K = 3; 2 of 3 in the base's keys; Fourier circuit) |
| zp113_f03_wd3_s4 | [8, 26, 54] | [8, 26, 54] (K = 3; 3 of 3 in the base's keys; Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in the base's keys; Fourier circuit) | [26, 35, 54] (K = 3; 2 of 3 in the base's keys; Fourier circuit) |
| zp113_f03_wd3_s5 | [41, 47] | [34, 41, 46] (K = 3; 1 of 3 in the base's keys; Fourier circuit) | [41, 46, 47] (K = 3; 2 of 3 in the base's keys; Fourier circuit) | [41, 46, 47] (K = 3; 2 of 3 in the base's keys; Fourier circuit) |
