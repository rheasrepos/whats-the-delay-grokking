# Rule 45: the W_E Fourier edit in Pythia-160m (DESCRIPTIVE first try; src/pythia_edit.py)

No prediction was made (Rhea's choice). Accuracy on 2,500 two-shot prompts a + b, a, b in 0..49. rand = mean of 3 draws.

| step | periodic share of number embeddings (random) | acc none | acc fourier | acc rand | acc svd | full-vocab none | full-vocab fourier |
|---|---|---|---|---|---|---|---|
| 1000 | 0.061 (0.051) | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| 4000 | 0.115 (0.051) | 0.010 | 0.015 | 0.005 | 0.008 | 0.001 | 0.000 |
| 8000 | 0.131 (0.051) | 0.021 | 0.010 | 0.005 | 0.010 | 0.021 | 0.001 |
| 16000 | 0.132 (0.051) | 0.031 | 0.012 | 0.006 | 0.014 | 0.018 | 0.000 |
| 33000 | 0.128 (0.051) | 0.030 | 0.018 | 0.006 | 0.011 | 0.018 | 0.018 |
| 66000 | 0.124 (0.051) | 0.026 | 0.012 | 0.005 | 0.013 | 0.022 | 0.012 |
| 100000 | 0.121 (0.051) | 0.027 | 0.013 | 0.005 | 0.015 | 0.011 | 0.013 |
| 143000 | 0.121 (0.051) | 0.028 | 0.011 | 0.008 | 0.012 | 0.015 | 0.011 |
