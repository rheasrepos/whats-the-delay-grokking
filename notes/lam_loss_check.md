# lam_max vs training loss across checkpoints (POST HOC check; src/lam_loss_check.py)

Values cached by src/sharpness.py (rule 42) at each measured checkpoint; nothing recomputed. rho = Spearman rank
correlation between lam_max and training loss across a run's checkpoints (+1 = same order, 0 = unrelated). No bar.

| run | checkpoints | Spearman rho | lam_max range | training loss range |
|---|---|---|---|---|
| ct15b_zp113_f03_tf_s0_f0.5_restart | 7 | +0.964 | 0.000458 - 0.0371 | 3.30e-07 - 2.37e-05 |
| ct15b_zp113_f03_tf_s0_f0.5_we_four | 7 | +1.000 | 0.00167 - 196 | 2.43e-06 - 9.97e+00 |
| ct15b_zp113_f03_tf_s0_f0.5_we_four_rand0 | 7 | +1.000 | 0.00722 - 240 | 5.52e-06 - 1.41e+01 |
| ct15b_zp113_f03_tf_s1_f0.5_restart | 7 | +0.964 | 0.000461 - 0.091 | 3.31e-07 - 1.31e-04 |
| ct15b_zp113_f03_tf_s1_f0.5_we_four | 7 | +1.000 | 0.00154 - 182 | 1.71e-06 - 8.09e+00 |
| ct15b_zp113_f03_tf_s1_f0.5_we_four_rand0 | 6 | +1.000 | 0.009 - 204 | 4.50e-06 - 1.43e+01 |
| ct15b_zp113_f03_tf_s2_f0.5_restart | 7 | +1.000 | 0.000419 - 0.0147 | 3.17e-07 - 1.51e-05 |
| ct15b_zp113_f03_tf_s2_f0.5_we_four | 7 | +1.000 | 0.00134 - 184 | 2.27e-06 - 9.95e+00 |
| ct15b_zp113_f03_tf_s2_f0.5_we_four_rand0 | 7 | +1.000 | 0.0227 - 209 | 1.02e-05 - 1.40e+01 |
| ct15b_zp113_f03_wd3_s0_f0.5_restart | 7 | +1.000 | 0.000522 - 0.698 | 6.91e-07 - 1.35e-03 |
| ct15b_zp113_f03_wd3_s0_f0.5_we_four | 6 | +1.000 | 0.0116 - 219 | 1.43e-05 - 1.00e+01 |
| ct15b_zp113_f03_wd3_s0_f0.5_we_four_rand0 | 7 | +1.000 | 0.0157 - 229 | 1.82e-05 - 1.31e+01 |
| ct15b_zp113_f03_wd3_s1_f0.5_restart | 7 | +0.964 | 0.000683 - 0.152 | 6.44e-07 - 2.41e-04 |
| ct15b_zp113_f03_wd3_s1_f0.5_we_four | 6 | +1.000 | 0.0326 - 194 | 1.13e-05 - 6.98e+00 |
| ct15b_zp113_f03_wd3_s1_f0.5_we_four_rand0 | 7 | +1.000 | 0.0637 - 166 | 1.85e-05 - 1.56e+01 |
| ct15b_zp113_f03_wd3_s2_f0.5_restart | 7 | +1.000 | 0.000305 - 1.08 | 6.65e-07 - 1.77e-03 |
| ct15b_zp113_f03_wd3_s2_f0.5_we_four | 6 | +1.000 | 0.0324 - 173 | 1.33e-05 - 9.04e+00 |
| ct15b_zp113_f03_wd3_s2_f0.5_we_four_rand0 | 7 | +1.000 | 0.0136 - 254 | 2.52e-05 - 1.30e+01 |
| zp113_f03_tf_s0 | 25 | +0.925 | 0.000403 - 21.8 | 3.13e-07 - 4.91e+00 |
| zp113_f03_tf_s1 | 25 | +0.852 | 0.000464 - 50.5 | 2.82e-07 - 4.92e+00 |
| zp113_f03_tf_s2 | 25 | +0.910 | 0.000461 - 28.9 | 1.49e-07 - 4.97e+00 |
| zp113_f03_wd3_s0 | 25 | +0.949 | 0.000233 - 19.3 | 3.78e-07 - 4.91e+00 |
| zp113_f03_wd3_s1 | 25 | +0.935 | 0.000295 - 18.1 | 3.69e-07 - 4.92e+00 |
| zp113_f03_wd3_s2 | 25 | +0.960 | 0.000153 - 18.1 | 4.23e-07 - 4.97e+00 |
