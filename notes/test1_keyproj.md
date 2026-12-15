# Test 1 (EXPLORATORY): key-frequency projection vs top-2K SVD of W_U (src/test1_keyproj.py)

Clean test accuracy after replacing W_U. Definitions and reading in the script docstring.

| run | checkpoint | step | K | uncut | svd_2K | key_2K | rnd_2K |
|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 0.8 t_gen | 14346 | 4 | 0.016 | 0.015 | 0.071 | 0.006 |
| zp113_f03_tf_s0 | reference | 39203 | 4 | 1.000 | 0.567 | 0.993 | 0.002 |
| zp113_f03_tf_s1 | 0.8 t_gen | 11733 | 3 | 0.036 | 0.087 | 0.233 | 0.010 |
| zp113_f03_tf_s1 | reference | 38423 | 3 | 1.000 | 0.815 | 0.806 | 0.009 |
| zp113_f03_tf_s2 | 0.8 t_gen | 16514 | 4 | 0.008 | 0.018 | 0.069 | 0.006 |
| zp113_f03_tf_s2 | reference | 40000 | 4 | 1.000 | 0.484 | 0.974 | 0.000 |
| zp113_f03_wd0.3_s0 | 0.8 t_gen | 53834 | 4 | 0.010 | 0.019 | 0.055 | 0.004 |
| zp113_f03_wd0.3_s0 | reference | 68956 | 4 | 0.998 | 0.625 | 0.978 | 0.004 |
| zp113_f03_wd0.3_s1 | 0.8 t_gen | 49980 | 3 | 0.051 | 0.069 | 0.211 | 0.011 |
| zp113_f03_wd0.3_s1 | reference | 67270 | 3 | 1.000 | 0.521 | 0.994 | 0.008 |
| zp113_f03_wd0.3_s2 | 0.8 t_gen | 57143 | 4 | 0.025 | 0.058 | 0.179 | 0.005 |
| zp113_f03_wd0.3_s2 | reference | 101760 | 4 | 0.999 | 0.690 | 0.978 | 0.003 |
| zp113_f03_wd3_s0 | 0.8 t_gen | 5805 | 3 | 0.011 | 0.038 | 0.078 | 0.004 |
| zp113_f03_wd3_s0 | reference | 38423 | 3 | 1.000 | 0.764 | 1.000 | 0.017 |
| zp113_f03_wd3_s1 | 0.8 t_gen | 3050 | 3 | 0.073 | 0.175 | 0.329 | 0.005 |
| zp113_f03_wd3_s1 | reference | 30186 | 3 | 1.000 | 1.000 | 1.000 | 0.017 |
| zp113_f03_wd3_s2 | 0.8 t_gen | 7692 | 3 | 0.006 | 0.025 | 0.031 | 0.006 |
| zp113_f03_wd3_s2 | reference | 39203 | 3 | 1.000 | 0.723 | 1.000 | 0.001 |
| zp97_f03_tf_s0 | 0.8 t_gen | 12999 | 4 | 0.014 | 0.026 | 0.129 | 0.006 |
| zp97_f03_tf_s0 | reference | 49985 | 4 | 0.996 | 0.996 | 0.601 | 0.006 |
| zp97_f03_tf_s1 | 0.8 t_gen | 19163 | 3 | 0.018 | 0.042 | 0.127 | 0.009 |
| zp97_f03_tf_s1 | reference | 46676 | 3 | 1.000 | 0.392 | 0.677 | 0.004 |
| zp97_f03_tf_s2 | 0.8 t_gen | 16333 | 3 | 0.018 | 0.029 | 0.043 | 0.011 |
| zp97_f03_tf_s2 | reference | 48857 | 3 | 1.000 | 0.480 | 0.690 | 0.028 |

Median at reference: uncut 1.000, svd_2K 0.658, key_2K 0.978, rnd_2K 0.005

Median at 0.8 t_gen: uncut 0.017, svd_2K 0.034, key_2K 0.103, rnd_2K 0.006
