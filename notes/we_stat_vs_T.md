# Rule 33a (EXPLORATORY): one W_E statistic after the intervention vs time to grok (src/we_stat_vs_T.py)

Definitions and inclusion rule in the script docstring. No pass mark (Rhea: 'just see what happens').

## EXPLORE: 138 runs included; excluded by rule: duplicate of an earlier run 84, fx_0001 18, fx_0010 18, fx_0011 18, fx_0100 18, fx_0101 18, fx_0110 18, fx_0111 18, fx_1001 18, fx_1010 18, fx_1011 18, fx_1100 18, fx_1101 18, fx_1110 18, fx_1111 18, reinit_only 6, restart_p1 24, restart_p2 24, restart_p3 24, we_four_reinit 6, we_lr0 6, we_lr10 6, we_lr3 6, win_2K_rand0 6, wout_2K_rand0 6, wout_val 12, wu_2K 24, wu_2K_rand0 24, wu_2K_rand1 12, wu_2K_rand2 12, wu_2K_scale 12, wu_4K_rand0 6, wu_lr10 6, wu_r32_rand0 6, wu_r64_rand0 6, wu_val 12

- Spearman rho(four/w_e, T) = -0.64  (PRIMARY statistic)
- Spearman rho(key share, T) = -0.51  (hindsight statistic)
- Spearman rho(start fraction, T) = -0.40  (confound)
- PARTIAL Spearman rho(four/w_e, T | start fraction) = -0.57  (Nov 24 follow-up)
- within each start fraction: 0.1: rho -0.09 (n 6), 0.25: rho -0.60 (n 30), 0.5: rho -0.61 (n 66), 0.8: rho -0.32 (n 36)

| condition | n | rho(four/w_e, T) within condition | median four/w_e | median T |
|---|---|---|---|---|
| restart | 24 | -0.74 | 0.177 | 5350 |
| we_2K_rand0 | 6 | +0.37 | 0.299 | 450 |
| we_four | 18 | -0.16 | 1.000 | 200 |
| we_four_rand0 | 18 | -0.08 | 0.163 | 850 |
| we_grad | 6 | -0.83 | 0.274 | 2450 |
| we_grad_auto | 6 | -0.83 | 0.267 | 1900 |
| we_learn | 6 | -0.89 | 0.385 | 700 |
| we_learn_auto | 6 | -0.71 | 0.396 | 1050 |
| we_scale | 6 | -0.83 | 0.192 | 4300 |
| we_svd | 18 | -0.83 | 0.304 | 2150 |
| we_svd4K | 18 | -0.83 | 0.268 | 2600 |
| we_svd_nm | 6 | -0.71 | 0.288 | 3100 |

## HELD-OUT: 36 runs included; excluded by rule: none

- Spearman rho(four/w_e, T) = -0.87  (PRIMARY statistic)
- Spearman rho(key share, T) = -0.34  (hindsight statistic)
- Spearman rho(start fraction, T) = -0.33  (confound)
- PARTIAL Spearman rho(four/w_e, T | start fraction) = -0.86  (Nov 24 follow-up)
- within each start fraction: 0.25: rho -0.96 (n 12), 0.5: rho -0.84 (n 12), 0.8: rho -0.77 (n 12)

| condition | n | rho(four/w_e, T) within condition | median four/w_e | median T |
|---|---|---|---|---|
| restart | 18 | -0.74 | 0.179 | 5150 |
| we_four | 18 | -0.25 | 1.000 | 230 |

