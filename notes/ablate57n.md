# 57G norm-matched controls: trained model, no training (POST HOC, Dec 7; src/ablate57n.py)

Last checkpoint of each fresh base; W_E's token rows changed as named, nothing else. Intact accuracy and the original
random-zeroed rows are in notes/ablate57.md and notes/ablate57r.md.

| base | keys | change to W_E | clean accuracy | training loss | share of W_E's squared norm removed | note |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | key zeroed | 0.025 | 12.7789 | 0.756 |  |
| zp113_f03_tf_s3 | [11, 29, 41] | shrink to the same norm | 0.976 | 0.1211 | 0.756 |  |
| zp113_f03_tf_s3 | [11, 29, 41] | random, norm-matched (seed 30) | 0.023 | 14.1381 | 0.762 | m = 85 |
| zp113_f03_tf_s3 | [11, 29, 41] | random, norm-matched (seed 31) | 0.027 | 14.1676 | 0.760 | m = 88 |
| zp113_f03_tf_s3 | [11, 29, 41] | random, norm-matched (seed 32) | 0.023 | 14.7208 | 0.757 | m = 86 |
| zp113_f03_tf_s3 | [11, 29, 41] | top 6 SVD directions | 0.025 | 13.0290 | 0.762 |  |
| zp113_f03_tf_s4 | [8, 26, 54] | key zeroed | 0.083 | 7.1483 | 0.620 |  |
| zp113_f03_tf_s4 | [8, 26, 54] | shrink to the same norm | 1.000 | 0.0006 | 0.620 |  |
| zp113_f03_tf_s4 | [8, 26, 54] | random, norm-matched (seed 40) | 0.058 | 10.8328 | 0.624 | m = 70 |
| zp113_f03_tf_s4 | [8, 26, 54] | random, norm-matched (seed 41) | 0.061 | 10.7588 | 0.624 | m = 72 |
| zp113_f03_tf_s4 | [8, 26, 54] | random, norm-matched (seed 42) | 0.055 | 10.5315 | 0.628 | m = 72 |
| zp113_f03_tf_s4 | [8, 26, 54] | top 6 SVD directions | 0.079 | 6.8624 | 0.627 |  |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | key zeroed | 0.049 | 6.7452 | 0.708 |  |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | shrink to the same norm | 0.999 | 0.0146 | 0.708 |  |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | random, norm-matched (seed 50) | 0.031 | 10.4240 | 0.714 | m = 83 |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | random, norm-matched (seed 51) | 0.030 | 10.6395 | 0.714 | m = 80 |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | random, norm-matched (seed 52) | 0.035 | 10.3802 | 0.715 | m = 81 |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | top 8 SVD directions | 0.024 | 9.5429 | 0.727 |  |
| zp113_f03_wd3_s3 | [23, 29] | key zeroed | 0.032 | 29.1336 | 0.727 |  |
| zp113_f03_wd3_s3 | [23, 29] | shrink to the same norm | 0.512 | 1.9153 | 0.727 |  |
| zp113_f03_wd3_s3 | [23, 29] | random, norm-matched (seed 130) | 0.020 | 24.9381 | 0.731 | m = 87 |
| zp113_f03_wd3_s3 | [23, 29] | random, norm-matched (seed 131) | 0.018 | 24.1046 | 0.730 | m = 84 |
| zp113_f03_wd3_s3 | [23, 29] | random, norm-matched (seed 132) | 0.019 | 24.0754 | 0.742 | m = 85 |
| zp113_f03_wd3_s3 | [23, 29] | top 4 SVD directions | 0.032 | 29.2618 | 0.728 |  |
| zp113_f03_wd3_s4 | [8, 26, 54] | key zeroed | 0.059 | 15.5919 | 0.645 |  |
| zp113_f03_wd3_s4 | [8, 26, 54] | shrink to the same norm | 0.979 | 0.0841 | 0.645 |  |
| zp113_f03_wd3_s4 | [8, 26, 54] | random, norm-matched (seed 140) | 0.041 | 11.5004 | 0.653 | m = 75 |
| zp113_f03_wd3_s4 | [8, 26, 54] | random, norm-matched (seed 141) | 0.042 | 11.7101 | 0.652 | m = 77 |
| zp113_f03_wd3_s4 | [8, 26, 54] | random, norm-matched (seed 142) | 0.047 | 11.8746 | 0.659 | m = 72 |
| zp113_f03_wd3_s4 | [8, 26, 54] | top 6 SVD directions | 0.057 | 16.0781 | 0.648 |  |
| zp113_f03_wd3_s5 | [41, 47] | key zeroed | 0.028 | 51.3502 | 0.707 |  |
| zp113_f03_wd3_s5 | [41, 47] | shrink to the same norm | 0.193 | 5.0275 | 0.707 |  |
| zp113_f03_wd3_s5 | [41, 47] | random, norm-matched (seed 150) | 0.021 | 30.6000 | 0.709 | m = 78 |
| zp113_f03_wd3_s5 | [41, 47] | random, norm-matched (seed 151) | 0.018 | 32.4414 | 0.712 | m = 78 |
| zp113_f03_wd3_s5 | [41, 47] | random, norm-matched (seed 152) | 0.018 | 30.2593 | 0.708 | m = 81 |
| zp113_f03_wd3_s5 | [41, 47] | top 4 SVD directions | 0.028 | 51.6102 | 0.709 |  |
