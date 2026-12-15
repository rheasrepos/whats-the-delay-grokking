# Per-base random draws for the transfer settings (POST HOC, Dec 5; src/v_prand_summary.py)

T = steps from the edit to clean accuracy >= 0.95 (first crossing). Random (per base) = mean of 3 draws, a different
subspace per base (seed 1000 j + 100 i + 10 s + r); a draw that never groks makes the mean 'never'. Seed-0 random = the
original control, one draw shared by every base (shown for reference).

| setting | run | T recipe | T no edit | T random, seed 0 (shared) | T random draws | T random, per base (mean of 3) |
|---|---|---|---|---|---|---|
| p = 97 | tf_s0_four | 370 | 10860 | 7820 | missing, missing, missing | missing |
| p = 97 | tf_s0_tmem | 370 | 10510 | 7640 | missing, missing, missing | missing |
| p = 97 | tf_s1_four | 460 | 14950 | 9060 | missing, missing, missing | missing |
| p = 97 | tf_s1_tmem | 430 | 15170 | 9920 | missing, missing, missing | missing |
| p = 97 | tf_s2_four | 480 | 13690 | 8770 | missing, missing, missing | missing |
| p = 97 | tf_s2_tmem | 440 | 13900 | 9060 | missing, missing, missing | missing |
| 2 layers | tf_s0_four | 230 | 3620 | 480 | missing, missing, missing | missing |
| 2 layers | tf_s0_tmem | 440 | 6560 | 2410 | missing, missing, missing | missing |
| 2 layers | tf_s1_four | 340 | 6080 | 1420 | missing, missing, missing | missing |
| 2 layers | tf_s1_tmem | 380 | 9350 | 5680 | missing, missing, missing | missing |
| 2 layers | tf_s2_four | 200 | 5570 | 2230 | missing, missing, missing | missing |
| 2 layers | tf_s2_tmem | 320 | 8880 | 3290 | missing, missing, missing | missing |
| 2 layers | wd3_s0_four | 120 | 880 | 9650 | missing, missing, missing | missing |
| 2 layers | wd3_s0_tmem | 160 | 1280 | 400 | missing, missing, missing | missing |
| 2 layers | wd3_s1_four | 110 | 1210 | never | missing, missing, missing | missing |
| 2 layers | wd3_s1_tmem | 150 | 1640 | 5280 | missing, missing, missing | missing |
| 2 layers | wd3_s2_four | 130 | 1420 | 1210 | missing, missing, missing | missing |
| 2 layers | wd3_s2_tmem | 180 | 2340 | 740 | missing, missing, missing | missing |
| width 256 | s6_four | 270 | 3850 | 1070 | missing, missing, missing | missing |
| width 256 | s6_tmem | 280 | 4030 | 1190 | missing, missing, missing | missing |
| width 256 | s7_four | 240 | 3240 | 1010 | missing, missing, missing | missing |
| width 256 | s7_tmem | 240 | 2490 | 710 | missing, missing, missing | missing |
| width 256 | s8_four | 270 | 4130 | 1070 | missing, missing, missing | missing |
| width 256 | s8_tmem | 280 | 4380 | 1180 | missing, missing, missing | missing |
| width 512 | s6_four | 170 | 1810 | 420 | missing, missing, missing | missing |
| width 512 | s6_tmem | 170 | 2300 | 450 | missing, missing, missing | missing |
| width 512 | s7_four | 120 | 1160 | 270 | missing, missing, missing | missing |
| width 512 | s7_tmem | 40 | 0 | 50 | missing, missing, missing | missing |
| width 512 | s8_four | 170 | 1960 | 800 | missing, missing, missing | missing |
| width 512 | s8_tmem | 160 | 1740 | 620 | missing, missing, missing | missing |
| n = 111 | tf_s0_four | 480 | 9730 | 6360 | missing, missing, missing | missing |
| n = 111 | tf_s0_tmem | 690 | 11860 | 7010 | missing, missing, missing | missing |
| n = 111 | tf_s1_four | 280 | 7140 | 2490 | missing, missing, missing | missing |
| n = 111 | tf_s1_tmem | 330 | 6870 | 2610 | missing, missing, missing | missing |
| n = 111 | tf_s2_four | 340 | 8500 | 5270 | missing, missing, missing | missing |
| n = 111 | tf_s2_tmem | 490 | 8410 | 4370 | missing, missing, missing | missing |
| n = 115 | tf_s0_four | 250 | 5650 | 2080 | missing, missing, missing | missing |
| n = 115 | tf_s0_tmem | 110 | 4560 | 750 | missing, missing, missing | missing |
| n = 115 | tf_s1_four | 230 | 9160 | 2800 | missing, missing, missing | missing |
| n = 115 | tf_s1_tmem | 250 | 6920 | 1290 | missing, missing, missing | missing |
| n = 115 | tf_s2_four | 290 | 8080 | 4060 | missing, missing, missing | missing |
| n = 115 | tf_s2_tmem | 430 | 13760 | 5290 | missing, missing, missing | missing |

## Counts per setting (descriptive; out of the runs with every condition present)

| setting | runs complete | recipe sooner than random, per base (mean of 3) | random, per base, sooner than no edit | recipe sooner than random, seed 0 | random, seed 0, sooner than no edit |
|---|---|---|---|---|---|
| p = 97 | 0 of 6 | 0/0 | 0/0 | 0/0 | 0/0 |
| 2 layers | 0 of 12 | 0/0 | 0/0 | 0/0 | 0/0 |
| width 256 | 0 of 6 | 0/0 | 0/0 | 0/0 | 0/0 |
| width 512 | 0 of 6 | 0/0 | 0/0 | 0/0 | 0/0 |
| n = 111 | 0 of 6 | 0/0 | 0/0 | 0/0 | 0/0 |
| n = 115 | 0 of 6 | 0/0 | 0/0 | 0/0 | 0/0 |
