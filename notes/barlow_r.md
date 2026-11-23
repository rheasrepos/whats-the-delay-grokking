# Rule 26: Barlow-style neuron redundancy R across training (src/barlow_r.py)

R = mean squared Pearson correlation between alive MLP neurons over all (a, b). Prediction (Rhea): R FALLS at the grok.
Pass: direction down AND largest post-memorisation spike within 2 checkpoints of the grok, in >= 4 of 6 held-out runs.

Held-out: 0/6 -> **FAIL**

| set | run | R at t_mem | R at grok | R at reference | direction | largest spike (t / t_gen) | within 2 ckpts? | pass |
|---|---|---|---|---|---|---|---|---|
| EXPLORE | zp113_f03_tf_s0 | 0.0221 | 0.0438 | 0.0660 | UP | 1.13 | no | no |
| EXPLORE | zp113_f03_tf_s1 | 0.0223 | 0.0596 | 0.1112 | UP | 1.02 | yes | no |
| EXPLORE | zp113_f03_tf_s2 | 0.0211 | 0.0421 | 0.0829 | UP | 1.02 | yes | no |
| EXPLORE | zp97_f03_tf_s0 | 0.0217 | 0.0542 | 0.0963 | UP | 0.71 | no | no |
| EXPLORE | zp97_f03_tf_s1 | 0.0233 | 0.0527 | 0.0883 | UP | 0.63 | no | no |
| EXPLORE | zp97_f03_tf_s2 | 0.0224 | 0.0617 | 0.0947 | UP | 0.52 | no | no |
| HELD-OUT | zp113_f03_wd0.3_s0 | 0.0214 | 0.0369 | 0.0433 | UP | 0.04 | no | no |
| HELD-OUT | zp113_f03_wd0.3_s1 | 0.0208 | 0.0388 | 0.0556 | UP | 0.06 | no | no |
| HELD-OUT | zp113_f03_wd0.3_s2 | 0.0204 | 0.0432 | 0.0720 | UP | 0.03 | no | no |
| HELD-OUT | zp113_f03_wd3_s0 | 0.0238 | 0.0500 | 0.0710 | UP | 1.02 | yes | no |
| HELD-OUT | zp113_f03_wd3_s1 | 0.0239 | 0.0499 | 0.0879 | UP | 1.02 | yes | no |
| HELD-OUT | zp113_f03_wd3_s2 | 0.0235 | 0.0554 | 0.0684 | UP | 1.00 | yes | no |
