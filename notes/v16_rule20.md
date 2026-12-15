# Rule 20 (v16): LASER (SVD) cut of W_E's token rows vs the Fourier projection and the random projection

Counts = base runs (of 6). 'band' = sooner by more than the noise band of 5 restarts at that start (secondary; only
where all 5 restarts exist). Median = steps saved by the first condition (positive = sooner).

## PRIMARY A: we_svd sooner than we_four_rand0 at start 0.5 (either rank)

- we_svd: 0/6; band 0/6; median steps saved -1700
- we_svd4K: 0/6; band 0/6; median steps saved -1850

Pass mark: at least 4 of 6 with either rank (two tries). -> **FAIL**

## PRIMARY B: we_svd at or before we_four at start 0.5 (either rank)

- we_svd: 0/6; band 0/6; median steps saved -2650
- we_svd4K: 0/6; band 0/6; median steps saved -3100

Pass mark: at least 4 of 6 with either rank (two tries). -> **FAIL**

## All starts (secondary)

| start | condition | vs | sooner (B: or tied) | band | median saved |
|---|---|---|---|---|---|
| 0.25 | we_svd | we_four_rand0 | 0/6 | 0/6 | -2600 |
| 0.25 | we_svd | we_four | 0/6 | 0/6 | -5800 |
| 0.25 | we_svd | restart | 6/6 | 5/6 | 1650 |
| 0.25 | we_svd4K | we_four_rand0 | 0/6 | 0/6 | -2600 |
| 0.25 | we_svd4K | we_four | 0/6 | 0/6 | -6100 |
| 0.25 | we_svd4K | restart | 6/6 | 5/6 | 1350 |
| 0.5 | we_svd | we_four_rand0 | 0/6 | 0/6 | -1700 |
| 0.5 | we_svd | we_four | 0/6 | 0/6 | -2650 |
| 0.5 | we_svd | restart | 6/6 | 6/6 | 1800 |
| 0.5 | we_svd4K | we_four_rand0 | 0/6 | 0/6 | -1850 |
| 0.5 | we_svd4K | we_four | 0/6 | 0/6 | -3100 |
| 0.5 | we_svd4K | restart | 6/6 | 5/6 | 1300 |
| 0.8 | we_svd | we_four_rand0 | 0/6 | 0/6 | -250 |
| 0.8 | we_svd | we_four | 1/6 | 0/6 | -400 |
| 0.8 | we_svd | restart | 6/6 | 6/6 | 1000 |
| 0.8 | we_svd4K | we_four_rand0 | 0/6 | 0/6 | -500 |
| 0.8 | we_svd4K | we_four | 0/6 | 0/6 | -650 |
| 0.8 | we_svd4K | restart | 6/6 | 6/6 | 650 |

## Grok steps

| base | start | we_svd | we_svd4K | we_four | we_four_rand0 | restart | SVD-Fourier overlap (chance) |
|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 0.25 | 15469 | 15969 | 4869 | 12769 | 16669 | 0.18 (0.08) |
| zp113_f03_tf_s1 | 0.25 | 11755 | 12655 | 3955 | 8355 | 12855 | 0.19 (0.06) |
| zp113_f03_tf_s2 | 0.25 | 17445 | 17645 | 5545 | 14645 | 19045 | 0.13 (0.08) |
| zp113_f03_wd3_s0 | 0.25 | 4000 | 4600 | 2000 | 2600 | 6700 | 0.18 (0.06) |
| zp113_f03_wd3_s1 | 0.25 | 1750 | 2150 | 1150 | 1350 | 3450 | 0.21 (0.06) |
| zp113_f03_wd3_s2 | 0.25 | 6396 | 6096 | 2596 | 3896 | 8396 | 0.11 (0.06) |
| zp113_f03_tf_s0 | 0.5 | 15234 | 15834 | 9334 | 12834 | 16634 | 0.20 (0.08) |
| zp113_f03_tf_s1 | 0.5 | 11389 | 12189 | 7689 | 8389 | 13489 | 0.29 (0.06) |
| zp113_f03_tf_s2 | 0.5 | 17899 | 18099 | 10699 | 15699 | 19399 | 0.18 (0.08) |
| zp113_f03_wd3_s0 | 0.5 | 4655 | 5055 | 3855 | 4155 | 6755 | 0.23 (0.06) |
| zp113_f03_wd3_s1 | 0.5 | 2300 | 2600 | 2100 | 2200 | 3800 | 0.38 (0.06) |
| zp113_f03_wd3_s2 | 0.5 | 6644 | 6744 | 5044 | 5444 | 8844 | 0.14 (0.06) |
| zp113_f03_tf_s0 | 0.8 | 16446 | 16746 | 14646 | 15246 | 17346 | 0.36 (0.08) |
| zp113_f03_tf_s1 | 0.8 | 12333 | 12733 | 11933 | 12133 | 14133 | 0.53 (0.06) |
| zp113_f03_tf_s2 | 0.8 | 19514 | 19914 | 16914 | 17814 | 20614 | 0.30 (0.08) |
| zp113_f03_wd3_s0 | 0.8 | 6205 | 6305 | 6005 | 6205 | 6905 | 0.35 (0.06) |
| zp113_f03_wd3_s1 | 0.8 | 3250 | 3450 | 3250 | 3250 | 3750 | 0.58 (0.06) |
| zp113_f03_wd3_s2 | 0.8 | 8292 | 8392 | 7892 | 7992 | 9392 | 0.27 (0.06) |

Overlap is EXPLORATORY (printed at the cut by train.py): share of the top-(2K+1) SVD directions inside the
constant + top-K Fourier subspace of W_E at that checkpoint.
