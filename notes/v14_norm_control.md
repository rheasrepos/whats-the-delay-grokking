# Rule 18 (v14): norm-matched controls for the W_U rank-2K cut (src/v14_summary.py)

Clean-pair grok step = first evaluation (every 100 steps) with clean accuracy >= 0.95. 'never' = not within the budget.
Noise band = max minus min grok step over restart, restart_rep and restart_p1-3. 'A sooner than B' needs
grok(B) - grok(A) > noise band; anything else is a tie and counts as not sooner. Primary cell: start 0.8.

## Start 0.8 t_gen (PRIMARY)

| base run | restart | rep | p1 / p2 / p3 | noise band | wu_2K | scale | rand 0 / 1 / 2 (median) | P1 cut < scale | P2 cut < rand | N1 scale < restart | rule 16 recount cut < restart |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 17346 | 17346 | 17446 / 17446 / 17346 | 100 | 15746 | 17246 | 15546 / 15646 / 15646 (15646) | yes | no | no | yes |
| zp113_f03_tf_s1 | 14133 | 14133 | 14333 / 14133 / 14133 | 200 | 12333 | 14333 | 12433 / 12533 / 12433 (12433) | yes | no | no | yes |
| zp113_f03_tf_s2 | 20614 | 20514 | 20514 / 20514 / 20514 | 100 | 18914 | 20614 | 18414 / 19014 / 18814 (18814) | yes | no | no | yes |
| zp113_f03_wd3_s0 | 6905 | 6905 | 7005 / 7005 / 6905 | 100 | 6405 | 7005 | 6505 / 6405 / 6505 (6505) | yes | no | no | yes |
| zp113_f03_wd3_s1 | 3750 | 3750 | 3750 / 3750 / 3850 | 100 | 3350 | 3750 | 3450 / 3450 / 3450 (3450) | yes | no | no | yes |
| zp113_f03_wd3_s2 | 9392 | 9392 | 9392 / 9192 / 9392 | 200 | 8492 | 9392 | 8492 / 8492 / 8492 (8492) | yes | no | no | yes |

Counts over 6 complete base runs (pass mark: at least 5 of 6): P1 6/6, P2 0/6, N1 0/6; rule 16 recount with the noise band (description only) 6/6.
Reading fixed in rule 18: P1 passes, P2 fails: beyond norm, but a random subspace of the same rank does as well. Say exactly that.

Median clean accuracy at the first evaluation (right after the operation): restart 0.014, wu_2K 0.032, wu_2K_scale 0.014, wu_2K_rand0 0.011, restart_p1 0.014.

## Start 0.5 t_gen (secondary, no claim alone)

| base run | restart | rep | p1 / p2 / p3 | noise band | wu_2K | scale | rand 0 / 1 / 2 (median) | P1 cut < scale | P2 cut < rand | N1 scale < restart | rule 16 recount cut < restart |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 16634 | 16634 | 16734 / 17634 / 17634 | 1000 | 16134 | 17234 | 16034 / 16234 / 16134 (16134) | yes | no | no | no |
| zp113_f03_tf_s1 | 13489 | 13489 | 13489 / 13589 / 13589 | 100 | 12489 | 14089 | 13189 / 12989 / 13089 (13089) | yes | yes | no | yes |
| zp113_f03_tf_s2 | 19399 | 19499 | 19499 / 19399 / 19799 | 400 | 18599 | 20499 | 18699 / 18799 / 18899 (18799) | yes | no | no | yes |
| zp113_f03_wd3_s0 | 6755 | 6755 | 6655 / 6855 / 6655 | 200 | 5755 | 6855 | 5755 / 5655 / 5655 (5655) | yes | no | no | yes |
| zp113_f03_wd3_s1 | 3800 | 3800 | 3500 / 3600 / 3800 | 300 | 2700 | 3700 | 2900 / 2800 / 2800 (2800) | yes | no | no | yes |
| zp113_f03_wd3_s2 | 8844 | 8844 | 8744 / 8944 / 8844 | 200 | 7544 | 9144 | 7744 / 7844 / 7644 (7744) | yes | no | no | yes |

Counts over 6 complete base runs (pass mark: at least 5 of 6): P1 6/6, P2 1/6, N1 0/6; rule 16 recount with the noise band (description only) 5/6.
Reading fixed in rule 18: P1 passes, P2 fails: beyond norm, but a random subspace of the same rank does as well. Say exactly that. (Secondary start: description only.)

Median clean accuracy at the first evaluation (right after the operation): restart 0.002, wu_2K 0.011, wu_2K_scale 0.002, wu_2K_rand0 0.009, restart_p1 0.002.

Share of W_U squared norm the rank-2K truncation keeps (from the scale runs' logs): median 0.287, range 0.241 to 0.391.
