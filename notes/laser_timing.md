# Rule 33c: when does LASER's premise hold? SVD top-(2K+1) subspace vs the circuit subspace (src/laser_timing.py)

Prediction (Rhea): overlap < 0.5 at every checkpoint from t_mem to 0.9 t_gen AND > 0.5 at every checkpoint from 1.1 t_gen on;
pass per matrix in >= 4 of 6 held-out runs.

- W_E: held-out 3/6 -> **FAIL**
- W_U: held-out 1/6 -> **FAIL**

| set | run | chance | W_E max before 0.9 t_gen | W_E min after 1.1 t_gen | W_E both? | W_U max before | W_U min after | W_U both? |
|---|---|---|---|---|---|---|---|---|
| explore | zp113_f03_tf_s0 | 0.080 | 0.46 | 0.74 | yes | 0.54 | 0.69 | no |
| explore | zp113_f03_tf_s1 | 0.062 | 0.62 | 0.85 | no | 0.88 | 0.86 | no |
| explore | zp113_f03_tf_s2 | 0.080 | 0.44 | 0.76 | yes | 0.53 | 0.79 | no |
| explore | zp97_f03_tf_s0 | 0.093 | 0.62 | 0.86 | no | 0.64 | 0.71 | no |
| explore | zp97_f03_tf_s1 | 0.072 | 0.56 | 0.84 | no | 0.68 | 0.64 | no |
| explore | zp97_f03_tf_s2 | 0.072 | 0.36 | 0.71 | yes | 0.56 | 0.68 | no |
| held-out | zp113_f03_wd0.3_s0 | 0.080 | 0.40 | 0.88 | yes | 0.58 | 0.87 | no |
| held-out | zp113_f03_wd0.3_s1 | 0.062 | 0.62 | 0.84 | no | 0.74 | 0.85 | no |
| held-out | zp113_f03_wd0.3_s2 | 0.080 | 0.63 | 0.78 | no | 0.78 | 0.77 | no |
| held-out | zp113_f03_wd3_s0 | 0.062 | 0.45 | 0.71 | yes | 0.50 | 0.77 | no |
| held-out | zp113_f03_wd3_s1 | 0.062 | 0.60 | 0.85 | no | 0.70 | 0.86 | no |
| held-out | zp113_f03_wd3_s2 | 0.062 | 0.23 | 0.71 | yes | 0.43 | 0.66 | yes |
