# Rule 55c: key frequencies at composite moduli (POST HOC; src/keys55.py)

| n | base | last ckpt | full clean acc | K | key frequencies (strongest first) | keys sharing a factor with n | share of all frequencies sharing a factor |
|---|---|---|---|---|---|---|---|
| 111 | zp111_f03_tf_s0 | 19900 | 0.999 | 3 | [24, 43, 27] | [24, 27] | 0.345 |
| 111 | zp111_f03_tf_s1 | 15000 | 1.000 | 4 | [8, 6, 33, 26] | [6, 33] | 0.345 |
| 111 | zp111_f03_tf_s2 | 18300 | 0.999 | 4 | [8, 17, 38, 28] | none | 0.345 |
| 115 | zp115_f03_tf_s0 | 13900 | 1.000 | 3 | [30, 52, 13] | [30] | 0.228 |
| 115 | zp115_f03_tf_s1 | 18600 | 1.000 | 3 | [8, 57, 39] | none | 0.228 |
| 115 | zp115_f03_tf_s2 | 21500 | 1.000 | 3 | [39, 18, 51] | none | 0.228 |

All six runs together: 5 of 20 key frequencies share a factor with n.
