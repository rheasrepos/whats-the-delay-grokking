# Cut-then-train (src/ct_summary.py, rule 16)

Clean-pair grok step (first eval with clean test acc >= 0.95).

| base run | start | original run | restart | wu_val | wout_val | wu_2K | clean acc right after the cut (restart / wu_val / wout_val / wu_2K) |
|---|---|---|---|---|---|---|---|
| nanda113_f03_s0 | 0.5 t_gen (step 3805) | 7539 | 7105 | 5805 | 5705 | 5905 | 0.021 / 0.089 / 0.054 / 0.087 |
| nanda113_f03_s0 | 0.8 t_gen (step 6043) | 7539 | 7743 | 6543 | 6743 | 6443 | 0.188 / 0.293 / 0.243 / 0.291 |
| nanda113_f03_s1 | 0.5 t_gen (step 4124) | 8170 | 7924 | 6224 | 6424 | 6424 | 0.013 / 0.082 / 0.041 / 0.076 |
| nanda113_f03_s1 | 0.8 t_gen (step 6549) | 8170 | 8149 | 7449 | 8149 | 7149 | 0.321 / 0.386 / 0.328 / 0.350 |
| nanda113_f03_s2 | 0.5 t_gen (step 9034) | 17897 | 16634 | 15334 | 14434 | 15534 | 0.002 / 0.015 / 0.006 / 0.017 |
| nanda113_f03_s2 | 0.8 t_gen (step 14346) | 17897 | 17246 | 16046 | 16546 | 16046 | 0.015 / 0.060 / 0.035 / 0.049 |

## Cut minus restart (steps; negative = cut groks sooner)

| start | cut | n | negative in | median | range |
|---|---|---|---|---|---|
| 0.5 | wout_val | 3 | 3/3 | -1500 | -2200 to -1400 |
| 0.5 | wu_2K | 3 | 3/3 | -1200 | -1500 to -1100 |
| 0.5 | wu_val | 3 | 3/3 | -1300 | -1700 to -1300 |
| 0.8 | wout_val | 3 | 2/3 | -700 | -1000 to 0 |
| 0.8 | wu_2K | 3 | 3/3 | -1200 | -1300 to -1000 |
| 0.8 | wu_val | 3 | 3/3 | -1200 | -1200 to -700 |
