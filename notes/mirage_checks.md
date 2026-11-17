# Mirage checks (src/mirage_checks.py) -- EXPLORATORY, outside rules 1-17

Definitions are in the script's docstring and were fixed before the loss curves were looked at.

## A. Rule 16 at other clean-accuracy thresholds (cut minus restart; negative = cut reaches it sooner)

| start | cut | T = 0.5 | T = 0.8 | T = 0.9 | T = 0.95 | T = 0.99 |
|---|---|---|---|---|---|---|
| 0.5 | wu_val | 6/6 (median -850) | 5/6 (median -900) | 5/6 (median -850) | 5/6 (median -850) | 5/6 (median -900) |
| 0.5 | wout_val | 5/6 (median -950) | 5/6 (median -1000) | 4/6 (median -950) | 4/6 (median -1000) | 4/6 (median -950) |
| 0.5 | wu_2K | 6/6 (median -950) | 6/6 (median -1000) | 6/6 (median -1000) | 6/6 (median -1000) | 6/6 (median -1050) |
| 0.8 | wu_val | 6/6 (median -600) | 6/6 (median -600) | 6/6 (median -600) | 6/6 (median -650) | 6/6 (median -750) |
| 0.8 | wout_val | 6/6 (median -500) | 6/6 (median -450) | 6/6 (median -550) | 6/6 (median -500) | 6/6 (median -550) |
| 0.8 | wu_2K | 6/6 (median -1200) | 6/6 (median -1150) | 6/6 (median -1200) | 6/6 (median -1250) | 6/6 (median -1300) |

Cell entry: base runs where the cut is sooner / base runs counted, and the median step difference. T = 0.95 is rule 16 itself.

## B. Rule 16 with the logged test loss (ALL test pairs; see the caveat in the docstring)

| start | cut | n | B1 right after the cut: lower in | B1 median (range) | B2 over the window: lower in | B2 median (range) |
|---|---|---|---|---|---|---|
| 0.5 | wout_val | 6 | 6/6 | -0.141 (-0.186 to -0.067) | 4/6 | -1.090 (-3.579 to +0.074) |
| 0.5 | wu_2K | 6 | 6/6 | -0.241 (-0.256 to -0.200) | 6/6 | -1.218 (-3.606 to -0.230) |
| 0.5 | wu_val | 6 | 6/6 | -0.316 (-0.518 to -0.099) | 6/6 | -0.926 (-3.550 to -0.015) |
| 0.8 | wout_val | 6 | 6/6 | -0.111 (-0.135 to -0.075) | 6/6 | -1.321 (-2.531 to -0.244) |
| 0.8 | wu_2K | 6 | 4/6 | -0.122 (-0.216 to +0.388) | 6/6 | -1.835 (-3.521 to -1.210) |
| 0.8 | wu_val | 6 | 5/6 | -0.123 (-0.208 to +0.038) | 6/6 | -1.832 (-2.362 to -0.479) |

Values are log10(loss_cut / loss_restart); negative = the cut run has the lower test loss.

## C. Does the cut's clean-pair loss fall before the uncut loss? (rank 2K, report half)

| run | 2K | uncut half-drop step | lead / t_gen: W_U | W_out | W_L | share of pre-grok checkpoints with cut loss below uncut: W_U | W_out | W_L |
|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 8 | 14934 | +0.804 | -0.017 | -0.052 | 0.89 | 0.96 | 0.97 |
| zp113_f03_tf_s1 | 6 | 11046 | +0.721 | -0.063 | -0.047 | 0.94 | 0.97 | 0.98 |
| zp113_f03_tf_s2 | 8 | 17897 | +0.847 | +0.000 | +0.000 | 0.88 | 0.98 | 0.99 |
| zp113_f03_wd0.3_s0 | 8 | 9282 | +0.125 | +0.054 | +0.000 | 0.46 | 0.99 | 0.99 |
| zp113_f03_wd0.3_s1 | 6 | 6563 | +0.094 | +0.094 | -0.040 | 0.47 | 0.98 | 0.98 |
| zp113_f03_wd0.3_s2 | 8 | 5232 | +0.066 | +0.066 | -0.037 | 0.57 | 0.97 | 0.99 |
| zp113_f03_wd3_s0 | 6 | 6549 | -0.037 | -0.037 | -0.037 | 0.99 | 0.98 | 0.98 |
| zp113_f03_wd3_s1 | 6 | 3175 | -0.034 | -0.070 | -0.070 | 0.98 | 0.97 | 0.97 |
| zp113_f03_wd3_s2 | 6 | 8678 | -0.037 | -0.037 | -0.037 | 0.99 | 0.98 | 0.98 |
| zp97_f03_tf_s0 | 8 | 9443 | +0.557 | +0.000 | +0.000 | 0.86 | 0.94 | 0.98 |
| zp97_f03_tf_s1 | 6 | 10113 | +0.399 | +0.399 | -0.120 | 0.88 | 0.96 | 0.99 |
| zp97_f03_tf_s2 | 6 | 7690 | +0.360 | +0.360 | -0.009 | 0.88 | 0.96 | 0.98 |

Positive lead = the cut's loss reaches half of its own peak before the uncut loss does.

## D. Unlock threshold for the validation-selected W_U cut (lead / t_gen; '-' = never before the grok)

| run | >= 3 points | >= 5 points (rule 2) | >= 10 points |
|---|---|---|---|
| zp113_f03_tf_s0 | 0.182 | 0.114 | - |
| zp113_f03_tf_s1 | 0.344 | 0.275 | - |
| zp113_f03_tf_s2 | 0.131 | 0.096 | 0.059 |
| zp113_f03_wd0.3_s0 | 0.116 | 0.094 | 0.048 |
| zp113_f03_wd0.3_s1 | 0.310 | 0.219 | 0.094 |
| zp113_f03_wd0.3_s2 | 0.240 | 0.152 | 0.104 |
| zp113_f03_wd3_s0 | 0.131 | 0.096 | 0.059 |
| zp113_f03_wd3_s1 | 0.527 | 0.407 | 0.214 |
| zp113_f03_wd3_s2 | 0.131 | 0.096 | 0.059 |
| zp97_f03_tf_s0 | 0.186 | 0.128 | 0.087 |
| zp97_f03_tf_s1 | 0.204 | 0.167 | 0.066 |
| zp97_f03_tf_s2 | 0.167 | 0.148 | 0.087 |
