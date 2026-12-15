# Key-frequency detection check (src/key_check.py)

K = number of frequencies needed to stay within 0.01 of full clean-test accuracy.

| run | ckpt | (A) W_L output axis K | (B) neuron-level K | (B) keys | key-only acc at K=5 | (C) embedding top-5 | overlap B5/C5 |
|---|---|---|---|---|---|---|---|
| nanda113_f03_s0 | ref 31425 | 6 | 3 | [21, 26, 34] | 1.000 (full 1.000) | [21, 26, 34, 42, 52] | 4/5 |
| nanda113_f03_s0 | final 40000 | - | 3 | [21, 26, 34] | 1.000 (full 1.000) | [21, 26, 34, 42, 52] | 4/5 |
| nanda113_f03_s1 | ref 34056 | 3 | 3 | [14, 26, 27] | 1.000 (full 1.000) | [14, 26, 27, 52, 54] | 4/5 |
| nanda113_f03_s1 | final 40000 | - | 2 | [14, 26] | 1.000 (full 1.000) | [14, 26, 27, 28, 52] | 4/5 |
| nanda113_f03_s2 | ref 40000 | 3 | 3 | [22, 40, 49] | 1.000 (full 1.000) | [22, 28, 33, 40, 49] | 4/5 |
| nanda113_f03_s2 | final 40000 | - | 3 | [22, 40, 49] | 1.000 (full 1.000) | [22, 28, 33, 40, 49] | 4/5 |
