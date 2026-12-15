# Cut mechanism (src/cut_mechanism.py) -- EXPLORATORY, defined after seeing results; not a pre-registered test

Runs: 12 (neuron-level key set; runs excluded by rule 4 are left out).

## A. Gain vs log(||C||/||M||), controlling for time

(i) Across runs at matched fractions of t_gen (Spearman; nearest checkpoint per run):

| f | w_u | w_out | w_l |
|---|---|---|---|
| 0.5 | +0.50 | +0.02 | +0.15 |
| 0.6 | +0.51 | +0.46 | +0.33 |
| 0.7 | +0.73 | +0.55 | +0.59 |
| 0.8 | +0.88 | +0.83 | +0.66 |
| 0.9 | +0.41 | +0.80 | +0.64 |
| 0.95 | -0.55 | -0.18 | -0.63 |

(ii) Pooled partial correlation controlling for f (cubic), and (iii) median within-run correlation of first differences:

| cut | raw pooled r | partial r given f | within-run diff r (median, range) |
|---|---|---|---|
| w_u | +0.72 | +0.25 | -0.40 (-0.74 to -0.06) |
| w_out | +0.73 | +0.23 | -0.34 (-0.62 to +0.21) |
| w_l | +0.70 | +0.18 | -0.34 (-0.50 to -0.11) |

## B. Top-k subspace criterion (k = 2K, label-free)

| run | t_gen (clean) | k | first W_L gain >= 5 pts | first r_k > 1 | first ||C||_F > ||M||_F | max r_k pre-grok |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s0 | 17897 | 8 | None | 15238 | 16849 | 2.02 |
| zp113_f03_tf_s1 | 14637 | 6 | 11971 | 8007 | 12974 | 23.96 |
| zp113_f03_tf_s2 | 20602 | 8 | 19010 | 17541 | 19790 | 2.02 |
| zp113_f03_wd0.3_s0 | 67270 | 8 | 62455 | 59438 | 65625 | 1.90 |
| zp113_f03_wd0.3_s1 | 62455 | 6 | 52517 | 38065 | 59438 | 6.81 |
| zp113_f03_wd0.3_s2 | 71192 | 8 | 60371 | 48457 | 65559 | 10.89 |
| zp113_f03_wd3_s0 | 7242 | 6 | 6818 | 5805 | 6956 | 2.21 |
| zp113_f03_wd3_s1 | 3805 | 6 | 2650 | 1500 | 3112 | 17.37 |
| zp113_f03_wd3_s2 | 9596 | 6 | 8854 | 9034 | 9405 | 1.97 |
| zp97_f03_tf_s0 | 16333 | 8 | 14571 | 12706 | 14908 | 3.40 |
| zp97_f03_tf_s1 | 24077 | 6 | 22483 | 16333 | 23002 | 1.86 |
| zp97_f03_tf_s2 | 20521 | 6 | 17895 | 17895 | 19605 | 4.43 |
