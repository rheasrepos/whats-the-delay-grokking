# v9: Nanda-match robustness check (src/v9_summary.py)

Exploratory robustness check, outside rules 1-16. nanda = train.py --nanda_init (weights N(0, 0.8/sqrt(128)),
biases zero and frozen, float64 loss). Rest share columns are at 0.8 t_gen, as in rule 15.

| run | grok step (all pairs) | clean grok step | rest share uncut | rest share cut 2K | rest share ref | b_out / neuron logit energy (ref) |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 17897 | 17897 | 0.713 | 0.616 | 0.209 | 0.0000 |
| nanda113_f03_s0 | 7389 | 7539 | 0.180 | 0.148 | 0.010 | 0 (frozen) |
| zp113_f03_tf_s1 | 14346 | 14637 | 0.482 | 0.337 | 0.009 | 0.0000 |
| nanda113_f03_s1 | 7848 | 8170 | 0.185 | 0.170 | 0.006 | 0 (frozen) |
| zp113_f03_tf_s2 | 20602 | 20602 | 0.769 | 0.717 | 0.087 | 0.0000 |
| nanda113_f03_s2 | 17541 | 17897 | 0.821 | 0.800 | 0.142 | 0 (frozen) |
