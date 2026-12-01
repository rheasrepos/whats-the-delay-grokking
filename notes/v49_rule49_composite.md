# Rule 49: composite moduli n = 111 and 115 (DESCRIPTIVE; src/v49_summary.py)

| n | base | t_mem | clean grok | K | top-K frequencies of W_E (last ckpt) | sharing a factor with n |
|---|---|---|---|---|---|---|
| 111 | zp111_f03_tf_s0 | 300 | 17400 | 1 | [24] | [24] |
| 111 | zp111_f03_tf_s1 | 300 | 12400 | 1 | [8] | none |
| 111 | zp111_f03_tf_s2 | 400 | 16100 | 1 | [17] | none |
| 115 | zp115_f03_tf_s0 | 400 | 11800 | 1 | [30] | [30] |
| 115 | zp115_f03_tf_s1 | 500 | 16400 | 1 | [8] | none |
| 115 | zp115_f03_tf_s2 | 300 | 19300 | 1 | [39] | none |

## Rule 22 recipe, unchanged

| base | trigger | cut step | cut / base grok | T recipe | T rand0 | T restart |
|---|---|---|---|---|---|---|
| zp111_f03_tf_s0 | tmem | 5400 | 0.31 | 690 | 7010 | 11860 |
| zp111_f03_tf_s0 | four | 7400 | 0.43 | 480 | 6360 | 9730 |
| zp111_f03_tf_s1 | tmem | 5400 | 0.44 | 330 | 2610 | 6870 |
| zp111_f03_tf_s1 | four | 4500 | 0.36 | 280 | 2490 | 7140 |
| zp111_f03_tf_s2 | tmem | 7200 | 0.45 | 490 | 4370 | 8410 |
| zp111_f03_tf_s2 | four | 7800 | 0.48 | 340 | 5270 | 8500 |
| zp115_f03_tf_s0 | tmem | 7200 | 0.61 | 110 | 750 | 4560 |
| zp115_f03_tf_s0 | four | 6100 | 0.52 | 250 | 2080 | 5650 |
| zp115_f03_tf_s1 | tmem | 8900 | 0.54 | 250 | 1290 | 6920 |
| zp115_f03_tf_s1 | four | 7300 | 0.45 | 230 | 2800 | 9160 |
| zp115_f03_tf_s2 | tmem | 5400 | 0.28 | 430 | 5290 | 13760 |
| zp115_f03_tf_s2 | four | 10400 | 0.54 | 290 | 4060 | 8080 |
