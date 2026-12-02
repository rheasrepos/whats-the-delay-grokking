# Rule 55a/55b: post hoc robustness checks (src/robust55.py)

## 55a: share of the restart's time, T(x) / T(restart), seeds 3-5

| base | start | own Fourier | wrong Fourier (mean of 3) | random subspace (mean of 3) | T restart |
|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 0.25 | 0.020 | 0.030 | 0.615 | 21150 |
| zp113_f03_tf_s4 | 0.25 | 0.040 | 0.068 | 0.430 | 8010 |
| zp113_f03_tf_s5 | 0.25 | 0.022 | 0.035 | 0.660 | 20970 |
| zp113_f03_wd3_s3 | 0.25 | 0.030 | 0.050 | 0.238 | 6270 |
| zp113_f03_wd3_s4 | 0.25 | 0.058 | 0.077 | 0.150 | 2740 |
| zp113_f03_wd3_s5 | 0.25 | 0.018 | 0.022 | 0.409 | 11900 |
| zp113_f03_tf_s3 | 0.5 | 0.034 | 0.062 | 0.640 | 12750 |
| zp113_f03_tf_s4 | 0.5 | 0.050 | 0.091 | 0.283 | 4970 |
| zp113_f03_tf_s5 | 0.5 | 0.028 | 0.058 | 0.713 | 12750 |
| zp113_f03_wd3_s3 | 0.5 | 0.044 | 0.068 | 0.134 | 3860 |
| zp113_f03_wd3_s4 | 0.5 | 0.074 | 0.126 | 0.128 | 1880 |
| zp113_f03_wd3_s5 | 0.5 | 0.027 | 0.038 | 0.244 | 6780 |
| zp113_f03_tf_s3 | 0.8 | 0.059 | 0.109 | 0.218 | 4950 |
| zp113_f03_tf_s4 | 0.8 | 0.142 | 0.178 | 0.202 | 2190 |
| zp113_f03_tf_s5 | 0.8 | 0.114 | 0.100 | 0.258 | 5330 |
| zp113_f03_wd3_s3 | 0.8 | 0.081 | 0.156 | 0.131 | 1600 |
| zp113_f03_wd3_s4 | 0.8 | 0.246 | 0.303 | 0.246 | 650 |
| zp113_f03_wd3_s5 | 0.8 | 0.045 | 0.068 | 0.097 | 2880 |

- start 0.25 (n = 6): own Fourier 0.018-0.058 (median 0.026); wrong Fourier 0.022-0.077 (median 0.042); random 0.150-0.660 (median 0.420)
- start 0.5 (n = 6): own Fourier 0.027-0.074 (median 0.039); wrong Fourier 0.038-0.126 (median 0.065); random 0.128-0.713 (median 0.263)
- start 0.8 (n = 6): own Fourier 0.045-0.246 (median 0.098); wrong Fourier 0.068-0.303 (median 0.133); random 0.097-0.258 (median 0.210)

## 55b: first-crossing T vs sustained T (never below 0.95 again within the run)

| runs | n | grok (first crossing) | sustained differs from first | never sustained | largest delay (steps) | examples |
|---|---|---|---|---|---|---|
| rule 22 (ct18) | 36 | 36 | 7 | 0 | 730 | ct18_zp113_f03_tf_s3_four_restart, ct18_zp113_f03_tf_s3_tmem_rand0, ct18_zp113_f03_tf_s3_tmem_restart ... |
| p = 97 (ct22) | 18 | 18 | 6 | 0 | 590 | ct22_zp97_f03_tf_s0_tmem_restart, ct22_zp97_f03_tf_s1_four_restart, ct22_zp97_f03_tf_s1_tmem_rand0 ... |
| 2 layers (ct27) | 36 | 35 | 25 | 3 | 1030 | ct27_zp113_f03_L2_tf_s0_four_rand0, ct27_zp113_f03_L2_tf_s0_four_recipe, ct27_zp113_f03_L2_tf_s0_four_restart ... |
| rule 32 (ct32) | 36 | 36 | 6 | 0 | 1050 | ct32_zp113_f03_tf_s3_f0.25_restart, ct32_zp113_f03_tf_s3_f0.5_restart, ct32_zp113_f03_tf_s4_f0.8_restart ... |
| widths (ct44) | 36 | 36 | 11 | 0 | 1000 | ct44_zp113_f03_tf_d256_s6_four_rand0, ct44_zp113_f03_tf_d256_s7_four_restart, ct44_zp113_f03_tf_d256_s7_tmem_restart ... |
| wrong freq (ct46) | 54 | 54 | 4 | 0 | 1090 | ct46_zp113_f03_tf_s3_f0.5_we_fwrong1, ct46_zp113_f03_tf_s5_f0.25_we_fwrong1, ct46_zp113_f03_wd3_s3_f0.25_we_fwrong0 ... |
| random (ct47) | 54 | 54 | 13 | 0 | 830 | ct47_zp113_f03_tf_s3_f0.25_we_four_rand0, ct47_zp113_f03_tf_s3_f0.25_we_four_rand1, ct47_zp113_f03_tf_s3_f0.5_we_four_rand0 ... |
| composite (ct49) | 36 | 36 | 10 | 0 | 1170 | ct49_zp111_f03_tf_s0_four_rand0, ct49_zp111_f03_tf_s0_four_restart, ct49_zp111_f03_tf_s0_tmem_restart ... |
| rescaled (ct53) | 30 | 30 | 6 | 0 | 1140 | ct53_zp113_f03_tf_s0_f0.8_restart, ct53_zp113_f03_tf_s0_f0.8_wu_2K, ct53_zp113_f03_tf_s0_f0.8_wu_2K_onorm ... |

Runs that grok by first crossing but never stay >= 0.95 to the end of the run: ct27_zp113_f03_L2_wd3_s0_four_rand0, ct27_zp113_f03_L2_wd3_s1_tmem_rand0, ct27_zp113_f03_L2_wd3_s2_four_rand0

Sustained differs from first crossing (or never sustains), by condition (all groups above): 2K 2/6; four 0/18; fwrong 4/54; onorm 2/18; rand 34/107; recipe 11/54; restart 38/78

## 55b: recipe sooner than its controls, first-crossing vs sustained T (cells = base x trigger)

| setting | vs | first-crossing | sustained |
|---|---|---|---|
| rule 22, seeds 3-5 | rand0 | 12/12 | 12/12 |
| rule 22, seeds 3-5 | restart | 11/12 | 11/12 |
| p = 97 | rand0 | 6/6 | 6/6 |
| p = 97 | restart | 6/6 | 6/6 |
| 2 layers | rand0 | 12/12 | 12/12 |
| 2 layers | restart | 12/12 | 11/12 |
| width 256 | rand0 | 6/6 | 6/6 |
| width 256 | restart | 6/6 | 6/6 |
| width 512 | rand0 | 6/6 | 6/6 |
| width 512 | restart | 5/6 | 5/6 |
| n = 111 | rand0 | 6/6 | 6/6 |
| n = 111 | restart | 6/6 | 6/6 |
| n = 115 | rand0 | 6/6 | 6/6 |
| n = 115 | restart | 6/6 | 6/6 |
