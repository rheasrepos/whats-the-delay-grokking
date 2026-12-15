# 57G: zero W_E's key-frequency part in the trained model, no training (DESCRIPTIVE; src/ablate57.py)

Last checkpoint of each fresh base. Key subspace = cos/sin of the definition-B keys at that checkpoint (2K directions,
no constant); random = a random 2K-dim token-axis subspace (seed 0). Cells: clean accuracy / training loss; 'removes' =
share of the squared norm of W_E's token rows set to 0.

| base | keys | intact | key part zeroed | random part zeroed |
|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | 1.000 / 0.0000 | 0.025 / 12.7789 (removes 0.756 of W_E) | 0.909 / 0.2421 (removes 0.056 of W_E) |
| zp113_f03_tf_s4 | [8, 26, 54] | 1.000 / 0.0000 | 0.083 / 7.1483 (removes 0.620 of W_E) | 0.994 / 0.0159 (removes 0.048 of W_E) |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | 0.999 / 0.0000 | 0.049 / 6.7452 (removes 0.708 of W_E) | 0.928 / 0.1720 (removes 0.072 of W_E) |
| zp113_f03_wd3_s3 | [23, 29] | 1.000 / 0.0000 | 0.032 / 29.1336 (removes 0.727 of W_E) | 0.992 / 0.0300 (removes 0.022 of W_E) |
| zp113_f03_wd3_s4 | [8, 26, 54] | 1.000 / 0.0000 | 0.059 / 15.5919 (removes 0.645 of W_E) | 0.996 / 0.0100 (removes 0.049 of W_E) |
| zp113_f03_wd3_s5 | [41, 47] | 1.000 / 0.0000 | 0.028 / 51.3502 (removes 0.707 of W_E) | 0.868 / 0.6657 (removes 0.046 of W_E) |
