# Post hoc checks, reproduced from saved files (src/posthoc_checks.py)

Every number below was first reported from a one-off command; this script regenerates it. Labels as in notes/pipeline.md.

## A. Rule 21, U/O/I pairwise interactions with E off (log scale; < 0 = synergy), start 0.5

ct17: negative (synergy) in 16/18

| base | UxO | UxI | OxI |
|---|---|---|---|
| zp113_f03_tf_s0 | -0.210 | -0.196 | -0.051 |
| zp113_f03_tf_s1 | -0.514 | -0.654 | -0.293 |
| zp113_f03_tf_s2 | -0.199 | -0.283 | -0.246 |
| zp113_f03_wd3_s0 | -0.121 | +0.022 | +0.271 |
| zp113_f03_wd3_s1 | -0.116 | -0.521 | -0.116 |
| zp113_f03_wd3_s2 | -0.467 | -0.405 | -0.167 |

ct23: negative (synergy) in 16/18

| base | UxO | UxI | OxI |
|---|---|---|---|
| zp113_f03_tf_s0 | -0.187 | -0.196 | -0.044 |
| zp113_f03_tf_s1 | -0.504 | -0.681 | -0.303 |
| zp113_f03_tf_s2 | -0.208 | -0.304 | -0.289 |
| zp113_f03_wd3_s0 | -0.115 | +0.045 | +0.217 |
| zp113_f03_wd3_s1 | -0.347 | -0.566 | -0.321 |
| zp113_f03_wd3_s2 | -0.435 | -0.439 | -0.162 |

## B. Frequencies kept by the W_E Fourier cut at 0.5 (from logs) vs the base run's final keys (notes/key_check.md)

- zp113_f03_tf_s2: kept [51, 40, 7, 41] (ct15b); final keys [40, 41, 51, 54]
- zp113_f03_wd3_s2: kept [51, 41, 7] (ct15b); final keys [7, 9, 41]

## C. wd3_s0 re-init plateau follow-up (ct20x)

| run | T | max clean acc |
|---|---|---|
| ct20x_zp113_f03_wd3_s0_f0.5_we_four4_reinit | 3240 | 0.998 |
| ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r2000 | never | 0.424 |
| ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r3000 | never | 0.788 |

## D. Rule 26, had the prediction been 'R rises' (held-out runs)

- direction up 6/6; largest spike within 2 checkpoints of the grok 3/6; both 3/6

## E. T after cut at starts 0.25 / 0.5 / 0.8, seeds 0-2 (we_four / we_four_rand0 / restart)

| base | 0.25 | 0.5 | 0.8 |
|---|---|---|---|
| zp113_f03_tf_s0 | 400/8300/12200 | 300/3800/7600 | 300/900/3000 |
| zp113_f03_tf_s1 | 300/4700/9200 | 300/1000/6100 | 200/400/2400 |
| zp113_f03_tf_s2 | 400/9500/13900 | 300/5300/9000 | 400/1300/4100 |
| zp113_f03_wd3_s0 | 200/800/4900 | 200/500/3100 | 200/400/1100 |
| zp113_f03_wd3_s1 | 200/400/2500 | 200/300/1900 | 200/200/700 |
| zp113_f03_wd3_s2 | 200/1500/6000 | 200/600/4000 | 200/300/1700 |

## F. Rule 31 medians over 6 bases at +0/100/200/300/600/1000 steps after the cut

- acc/clean:
  - we_four: 0.038 0.503 0.956 0.996 1.000 1.000
  - we_four_rand0: 0.007 0.004 0.024 0.055 0.628 0.986
  - restart: 0.002 0.002 0.001 0.002 0.002 0.004
- four/w_u:
  - we_four: 0.198 0.331 0.428 0.512 0.692 0.788
  - we_four_rand0: 0.198 0.231 0.315 0.351 0.537 0.707
  - restart: 0.198 0.199 0.199 0.199 0.202 0.214
- erank/w_l:
  - we_four: 49.228 46.312 40.791 34.016 21.532 14.319
  - we_four_rand0: 49.228 48.529 46.212 45.286 35.790 24.208
  - restart: 49.228 49.048 49.152 49.643 50.496 49.559
- attn_ab:
  - we_four: 1.000 1.000 0.999 0.999 0.998 0.998
  - we_four_rand0: 1.000 1.000 1.000 1.000 0.999 0.998
  - restart: 1.000 1.000 1.000 1.000 1.000 1.000
- neur/key:
  - we_four: 0.885 0.876 0.838 0.826 0.812 0.822
  - we_four_rand0: 0.093 0.755 0.712 0.703 0.770 0.830
  - restart: 0.440 0.448 0.462 0.462 0.479 0.492

## G. After each structure-guided cut: steps until train acc >= 0.95 and until clean test acc >= 0.95

| set | n | train acc at cut (median) | train >= 0.95 after: median (range) | clean >= 0.95 after: median (range) | train first |
|---|---|---|---|---|---|
| Fourier cut, seeds 3-5 (ct32) | 18 | 0.07 | 80 (50-130) | 230 (130-610) | 18/18 |
| 2-layer recipe (ct27) | 6 | 0.08 | 80 (50-90) | 165 (110-340) | 6/6 |
| p = 97 recipe (ct22) | 3 | 0.06 | 100 (80-100) | 460 (370-480) | 3/3 |
| multiplication, log-Fourier (ct35) | 6 | 0.07 | 100 (80-160) | 410 (160-8710) | 6/6 |

## H. K check (ct35 vs ct36)

| base | T rule 35 | forced K | T forced |
|---|---|---|---|
| zpmul113_f03_tf_s2 | 8710 | 4 | 380 |
| zpmul113_f03_wd3_s2 | 4450 | 4 | 3740 |
| zpmul113_f03_tf_s0 | 430 | 3 | 1160 |
| zpmul113_f03_tf_s1 | 390 | 3 | 550 |
| zpmul113_f03_wd3_s0 | 170 | 3 | 280 |
| zpmul113_f03_wd3_s1 | 160 | 3 | 170 |
