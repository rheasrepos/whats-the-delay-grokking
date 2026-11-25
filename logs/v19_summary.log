# Rule 23 (v19): basis-free W_E projections (training data only) vs the Fourier projection

Start 0.5, old 6 bases, evaluation every 100 steps. A: sooner than we_four_rand0 (any amount). B: within the
restart noise band of we_four. Pass mark: >= 4 of 6, per condition (4 tries per primary).

- we_learn: A (beats random) 3/6 -> **FAIL**; B (matches Fourier) 1/6 -> **FAIL**
- we_learn_auto: A (beats random) 3/6 -> **FAIL**; B (matches Fourier) 2/6 -> **FAIL**
- we_grad: A (beats random) 0/6 -> **FAIL**; B (matches Fourier) 1/6 -> **FAIL**
- we_grad_auto: A (beats random) 0/6 -> **FAIL**; B (matches Fourier) 1/6 -> **FAIL**

| base | we_learn | we_learn_auto | we_grad | we_grad_auto | we_four | we_four_rand0 | we_svd | restart | noise band |
|---|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 12834 | 13734 | 14734 | 14034 | 9334 | 12834 | 15234 | 16634 | 1000 |
| zp113_f03_tf_s1 | 7989 | 8189 | 10689 | 9789 | 7689 | 8389 | 11389 | 13489 | 100 |
| zp113_f03_tf_s2 | 15499 | 15999 | 16499 | 16699 | 10699 | 15699 | 17899 | 19399 | 400 |
| zp113_f03_wd3_s0 | 4155 | 4055 | 4655 | 4255 | 3855 | 4155 | 4655 | 6755 | 200 |
| zp113_f03_wd3_s1 | 2100 | 2100 | 2300 | 2200 | 2100 | 2200 | 2300 | 3800 | 300 |
| zp113_f03_wd3_s2 | 5644 | 6144 | 6444 | 6244 | 5044 | 5444 | 6644 | 8844 | 200 |

## Reported (not pass/fail)

| base | condition | rank | Fourier overlap (chance) | learned-projector training loss | train acc right after cut |
|---|---|---|---|---|---|
| zp113_f03_tf_s0 | we_learn | 9 | 0.32 (0.08) | 6.7074 | 0.11 |
| zp113_f03_tf_s0 | we_learn_auto | 4 | 0.16 (0.04) | 7.7661 | 0.017 |
| zp113_f03_tf_s0 | we_grad | 9 | 0.17 (0.08) | - | 0.058 |
| zp113_f03_tf_s0 | we_grad_auto | 2 | 0.00 (0.02) | - | 0.011 |
| zp113_f03_tf_s1 | we_learn | 7 | 0.53 (0.06) | 5.488 | 0.111 |
| zp113_f03_tf_s1 | we_learn_auto | 3 | 0.26 (0.03) | 6.5488 | 0.021 |
| zp113_f03_tf_s1 | we_grad | 7 | 0.23 (0.06) | - | 0.033 |
| zp113_f03_tf_s1 | we_grad_auto | 3 | 0.09 (0.03) | - | 0.016 |
| zp113_f03_tf_s2 | we_learn | 9 | 0.26 (0.08) | 6.4025 | 0.107 |
| zp113_f03_tf_s2 | we_learn_auto | 3 | 0.27 (0.03) | 7.3327 | 0.012 |
| zp113_f03_tf_s2 | we_grad | 9 | 0.18 (0.08) | - | 0.055 |
| zp113_f03_tf_s2 | we_grad_auto | 2 | 0.00 (0.02) | - | 0.014 |
| zp113_f03_wd3_s0 | we_learn | 7 | 0.30 (0.06) | 6.2467 | 0.051 |
| zp113_f03_wd3_s0 | we_learn_auto | 4 | 0.42 (0.04) | 6.6187 | 0.026 |
| zp113_f03_wd3_s0 | we_grad | 7 | 0.21 (0.06) | - | 0.053 |
| zp113_f03_wd3_s0 | we_grad_auto | 3 | 0.22 (0.03) | - | 0.021 |
| zp113_f03_wd3_s1 | we_learn | 7 | 0.54 (0.06) | 4.6203 | 0.18 |
| zp113_f03_wd3_s1 | we_learn_auto | 4 | 0.43 (0.04) | 5.6611 | 0.137 |
| zp113_f03_wd3_s1 | we_grad | 7 | 0.38 (0.06) | - | 0.079 |
| zp113_f03_wd3_s1 | we_grad_auto | 3 | 0.31 (0.03) | - | 0.026 |
| zp113_f03_wd3_s2 | we_learn | 7 | 0.28 (0.06) | 6.54 | 0.06 |
| zp113_f03_wd3_s2 | we_learn_auto | 3 | 0.25 (0.03) | 7.2356 | 0.017 |
| zp113_f03_wd3_s2 | we_grad | 7 | 0.14 (0.06) | - | 0.051 |
| zp113_f03_wd3_s2 | we_grad_auto | 3 | 0.05 (0.03) | - | 0.016 |
