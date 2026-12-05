# 57G random control, more draws (POST HOC, Dec 5; src/ablate57r.py)

Last checkpoint of each fresh base; W_E's component in a random 2K-dim token-axis subspace set to 0, no training.
Cells: clean accuracy / training loss (seed; share of W_E's squared norm removed). Seed 0 = the draw in notes/ablate57.md,
shared across bases with the same K; r1, r2 = rule 47a seeds (100 i + 10 s + r), one per base.

| base | keys | seed 0 (shared) | draw r1 | draw r2 |
|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | 0.909 / 0.2421 (seed 0; removes 0.056) | 0.943 / 0.1678 (seed 31; removes 0.053) | 0.944 / 0.1531 (seed 32; removes 0.047) |
| zp113_f03_tf_s4 | [8, 26, 54] | 0.994 / 0.0159 (seed 0; removes 0.048) | 0.984 / 0.0427 (seed 41; removes 0.062) | 0.983 / 0.0328 (seed 42; removes 0.049) |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | 0.928 / 0.1720 (seed 0; removes 0.072) | 0.966 / 0.0495 (seed 51; removes 0.059) | 0.939 / 0.1159 (seed 52; removes 0.070) |
| zp113_f03_wd3_s3 | [23, 29] | 0.992 / 0.0300 (seed 0; removes 0.022) | 0.917 / 0.2740 (seed 131; removes 0.040) | 0.980 / 0.0476 (seed 132; removes 0.033) |
| zp113_f03_wd3_s4 | [8, 26, 54] | 0.996 / 0.0100 (seed 0; removes 0.049) | 0.989 / 0.0437 (seed 141; removes 0.054) | 0.995 / 0.0108 (seed 142; removes 0.054) |
| zp113_f03_wd3_s5 | [41, 47] | 0.868 / 0.6657 (seed 0; removes 0.046) | 0.991 / 0.0207 (seed 151; removes 0.021) | 0.934 / 0.2711 (seed 152; removes 0.037) |
