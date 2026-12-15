# Rule 19 (v15): what about low rank speeds training, and does Fourier-projecting W_E bring the grok forward?

Counts = base runs (of 6) where the first condition groks sooner. 'any' = any amount sooner (pass mark, Rhea);
'band' = sooner by more than the noise band of 5 restarts at that start (secondary). Ties are not sooner.

## PRIMARY: we_four sooner than we_four_rand0 at start 0.5

any 6/6, band 5/6, median steps saved 550. Pass mark: at least 4 of 6 (any). -> **PASS**

## Secondary (no claim alone)

| start | condition | vs | any | band | median steps saved |
|---|---|---|---|---|---|
| 0.5 | we_four | restart | 6/6 | 6/6 | 4800 |
| 0.25 | we_four | we_four_rand0 | 6/6 | 6/6 | 2850 |
| 0.25 | we_four | restart | 6/6 | 6/6 | 7350 |
| 0.8 | we_four | we_four_rand0 | 5/6 | 3/6 | 200 |
| 0.8 | we_four | restart | 6/6 | 6/6 | 1850 |
| 0.8 | wu_4K_rand0 | restart | 6/6 | 6/6 | 1100 |
| 0.8 | wu_r32_rand0 | restart | 6/6 | 5/6 | 950 |
| 0.8 | wu_r64_rand0 | restart | 6/6 | 5/6 | 450 |
| 0.8 | wout_2K_rand0 | restart | 6/6 | 6/6 | 1250 |
| 0.8 | win_2K_rand0 | restart | 6/6 | 6/6 | 1350 |
| 0.8 | we_2K_rand0 | restart | 6/6 | 6/6 | 1550 |
| 0.25 | wu_2K | restart | 5/6 | 4/6 | 650 |
| 0.25 | wu_2K_rand0 | restart | 4/6 | 4/6 | 600 |
| 0.1 | wu_2K | restart | 5/6 | 3/6 | 250 |
| 0.1 | wu_2K_rand0 | restart | 4/6 | 2/6 | 150 |

Check-in prediction (cuts before ~0.3 give little speedup): wu_2K sooner than restart 5/6 at 0.1, 5/6 at 0.25 -> **refuted** (holds: <= 2 of 6 at both; refuted: >= 4 of 6 at either).

## Grok steps per base run

| base | start | restart | restart_rep | restart_p1 | restart_p2 | restart_p3 | condition grok steps |
|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 0.1 | 17000 | 17100 | 17500 | 17700 | 17000 | wu_2K 16800, wu_2K_rand0 16900 |
| zp113_f03_tf_s1 | 0.1 | 14150 | 14150 | 13850 | 14650 | 14850 | wu_2K 12950, wu_2K_rand0 14250 |
| zp113_f03_tf_s2 | 0.1 | 18040 | 18440 | 20140 | 19140 | 19940 | wu_2K 17940, wu_2K_rand0 19840 |
| zp113_f03_wd3_s0 | 0.1 | 6500 | 6600 | 6800 | 6900 | 7000 | wu_2K 6900, wu_2K_rand0 6200 |
| zp113_f03_wd3_s1 | 0.1 | 3600 | 3600 | 3600 | 3600 | 3700 | wu_2K 3300, wu_2K_rand0 3400 |
| zp113_f03_wd3_s2 | 0.1 | 9050 | 8950 | 8950 | 9050 | 9150 | wu_2K 8250, wu_2K_rand0 7150 |
| zp113_f03_tf_s0 | 0.25 | 16669 | 16769 | 16769 | 16669 | 16769 | we_four 4869, we_four_rand0 12769, wu_2K 16169, wu_2K_rand0 15969 |
| zp113_f03_tf_s1 | 0.25 | 12855 | 12855 | 13555 | 14755 | 13655 | we_four 3955, we_four_rand0 8355, wu_2K 12855, wu_2K_rand0 13655 |
| zp113_f03_tf_s2 | 0.25 | 19045 | 19145 | 19245 | 19845 | 19445 | we_four 5545, we_four_rand0 14645, wu_2K 18945, wu_2K_rand0 19345 |
| zp113_f03_wd3_s0 | 0.25 | 6700 | 6700 | 6600 | 6600 | 6800 | we_four 2000, we_four_rand0 2600, wu_2K 5700, wu_2K_rand0 5600 |
| zp113_f03_wd3_s1 | 0.25 | 3450 | 3450 | 3450 | 3550 | 3450 | we_four 1150, we_four_rand0 1350, wu_2K 2650, wu_2K_rand0 2950 |
| zp113_f03_wd3_s2 | 0.25 | 8396 | 8296 | 8396 | 8696 | 8596 | we_four 2596, we_four_rand0 3896, wu_2K 7296, wu_2K_rand0 6996 |
| zp113_f03_tf_s0 | 0.5 | 16634 | 16634 | 16734 | 17634 | 17634 | we_four 9334, we_four_rand0 12834 |
| zp113_f03_tf_s1 | 0.5 | 13489 | 13489 | 13489 | 13589 | 13589 | we_four 7689, we_four_rand0 8389 |
| zp113_f03_tf_s2 | 0.5 | 19399 | 19499 | 19499 | 19399 | 19799 | we_four 10699, we_four_rand0 15699 |
| zp113_f03_wd3_s0 | 0.5 | 6755 | 6755 | 6655 | 6855 | 6655 | we_four 3855, we_four_rand0 4155 |
| zp113_f03_wd3_s1 | 0.5 | 3800 | 3800 | 3500 | 3600 | 3800 | we_four 2100, we_four_rand0 2200 |
| zp113_f03_wd3_s2 | 0.5 | 8844 | 8844 | 8744 | 8944 | 8844 | we_four 5044, we_four_rand0 5444 |
| zp113_f03_tf_s0 | 0.8 | 17346 | 17346 | 17446 | 17446 | 17346 | we_2K_rand0 15546, we_four 14646, we_four_rand0 15246, win_2K_rand0 15846, wout_2K_rand0 15946, wu_4K_rand0 15746, wu_r32_rand0 16246, wu_r64_rand0 16746 |
| zp113_f03_tf_s1 | 0.8 | 14133 | 14133 | 14333 | 14133 | 14133 | we_2K_rand0 12233, we_four 11933, we_four_rand0 12133, win_2K_rand0 12433, wout_2K_rand0 12733, wu_4K_rand0 12733, wu_r32_rand0 13033, wu_r64_rand0 13833 |
| zp113_f03_tf_s2 | 0.8 | 20614 | 20514 | 20514 | 20514 | 20514 | we_2K_rand0 18114, we_four 16914, we_four_rand0 17814, win_2K_rand0 18914, wout_2K_rand0 18614, wu_4K_rand0 18914, wu_r32_rand0 19214, wu_r64_rand0 19514 |
| zp113_f03_wd3_s0 | 0.8 | 6905 | 6905 | 7005 | 7005 | 6905 | we_2K_rand0 6105, we_four 6005, we_four_rand0 6205, win_2K_rand0 6205, wout_2K_rand0 6305, wu_4K_rand0 6405, wu_r32_rand0 6505, wu_r64_rand0 6705 |
| zp113_f03_wd3_s1 | 0.8 | 3750 | 3750 | 3750 | 3750 | 3850 | we_2K_rand0 3350, we_four 3250, we_four_rand0 3250, win_2K_rand0 3350, wout_2K_rand0 3450, wu_4K_rand0 3450, wu_r32_rand0 3650, wu_r64_rand0 3650 |
| zp113_f03_wd3_s2 | 0.8 | 9392 | 9392 | 9392 | 9192 | 9392 | we_2K_rand0 8092, we_four 7892, we_four_rand0 7992, win_2K_rand0 8192, wout_2K_rand0 8292, wu_4K_rand0 8592, wu_r32_rand0 8592, wu_r64_rand0 8792 |
