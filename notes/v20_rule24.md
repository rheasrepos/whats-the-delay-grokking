# Rule 24 (v20): re-initialise everything except the Fourier-projected W_E

T = steps from the cut to the clean grok (10-step evaluation). PRIMARY: T(we_four_reinit) > 2 x T(we_four).

Pass in 3/6 (mark >= 4 of 6) -> **FAIL**. PASS = the rest of the network held a circuit W_E was holding back;
FAIL = a clean embedding alone makes the task fast to learn.

| base | T we_four | T we_four_reinit | ratio | T reinit_only (W_E uncut) | from-scratch grok step | > 2x? |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 280 | 820 | 2.9 | 4150 | 17897 | yes |
| zp113_f03_tf_s1 | 220 | 140 | 0.6 | 420 | 14637 | no |
| zp113_f03_tf_s2 | 270 | 380 | 1.4 | 4560 | 20602 | no |
| zp113_f03_wd3_s0 | 170 | never | inf | 340 | 7242 | yes |
| zp113_f03_wd3_s1 | 170 | 880 | 5.2 | 290 | 3805 | yes |
| zp113_f03_wd3_s2 | 170 | 220 | 1.3 | 610 | 9596 | no |
