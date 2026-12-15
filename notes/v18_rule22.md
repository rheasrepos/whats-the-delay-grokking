# Rule 22 (v18): no-hindsight recipe (W_E Fourier projection, K and timing read off during training), seeds 3-5

- PRIMARY trigger tmem, recipe sooner than restart: 5/6, median steps saved 9180 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger tmem, recipe sooner than rand0: 6/6, median steps saved 2750 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than restart: 6/6, median steps saved 5070 -> **PASS** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than rand0: 6/6, median steps saved 1010 -> **PASS** (pass: >= 4 of 6)

A base run with no 'four' trigger (tau never reached) has no row for that trigger and counts as not passing.

| base | trigger | cut step | cut as fraction of base grok (hindsight, report only) | T recipe | T rand0 | T restart |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | tmem | 5400 | 0.19 | 430 | 11290 | 22690 |
| zp113_f03_tf_s4 | tmem | 7200 | 0.64 | 220 | 960 | 3760 |
| zp113_f03_tf_s5 | tmem | 7200 | 0.25 | 470 | 14270 | 18750 |
| zp113_f03_wd3_s3 | tmem | 3100 | 0.33 | 190 | 610 | 5300 |
| zp113_f03_wd3_s4 | tmem | 4100 | 1.05 | 70 | 110 | 0 |
| zp113_f03_wd3_s5 | tmem | 3100 | 0.18 | 220 | 4980 | 13470 |
| zp113_f03_tf_s3 | four | 16400 | 0.59 | 360 | 5440 | 10360 |
| zp113_f03_tf_s4 | four | 4800 | 0.43 | 260 | 1880 | 5840 |
| zp113_f03_tf_s5 | four | 17300 | 0.59 | 310 | 6390 | 10300 |
| zp113_f03_wd3_s3 | four | 5500 | 0.59 | 160 | 320 | 2900 |
| zp113_f03_wd3_s4 | four | 1700 | 0.44 | 140 | 270 | 2040 |
| zp113_f03_wd3_s5 | four | 11100 | 0.64 | 160 | 560 | 4720 |
