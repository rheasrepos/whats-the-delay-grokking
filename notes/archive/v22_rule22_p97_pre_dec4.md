# Rule 22 (v18): no-hindsight recipe (W_E Fourier projection, K and timing read off during training), seeds 3-5

- PRIMARY trigger tmem, recipe sooner than restart: 3/3, median steps saved 13460 -> **incomplete (3/6)** (pass: >= 4 of 6)
- PRIMARY trigger tmem, recipe sooner than rand0: 3/3, median steps saved 8620 -> **incomplete (3/6)** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than restart: 3/3, median steps saved 13210 -> **incomplete (3/6)** (pass: >= 4 of 6)
- PRIMARY trigger four, recipe sooner than rand0: 3/3, median steps saved 8290 -> **incomplete (3/6)** (pass: >= 4 of 6)

A base run with no 'four' trigger (tau never reached) has no row for that trigger and counts as not passing.

| base | trigger | cut step | cut as fraction of base grok (hindsight, report only) | T recipe | T rand0 | T restart |
|---|---|---|---|---|---|---|
| zp97_f03_tf_s0 | tmem | 5337 | 0.33 | 370 | 7640 | 10510 |
| zp97_f03_tf_s1 | tmem | 8049 | 0.33 | 430 | 9920 | 15170 |
| zp97_f03_tf_s2 | tmem | 4446 | 0.22 | 440 | 9060 | 13900 |
| zp97_f03_tf_s0 | four | 5216 | 0.32 | 370 | 7820 | 10860 |
| zp97_f03_tf_s1 | four | 8619 | 0.36 | 460 | 9060 | 14950 |
| zp97_f03_tf_s2 | four | 6860 | 0.33 | 480 | 8770 | 13690 |
