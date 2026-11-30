# Rule 47a: random token subspace (a different one per base) at the rule-32/46 checkpoints (DESCRIPTIVE; src/v47_summary.py)

| base | start | T we_four | T wrong Fourier (mean of 3) | T random draws | T random (mean of 3) | random / wrong | T restart |
|---|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 0.25 | 420 | 633 | 12510, 13950, 12590 | 13017 | 20.55 | 21150 |
| zp113_f03_tf_s4 | 0.25 | 320 | 543 | 3120, 3200, 4020 | 3447 | 6.34 | 8010 |
| zp113_f03_tf_s5 | 0.25 | 470 | 730 | 13460, 13890, 14160 | 13837 | 18.95 | 20970 |
| zp113_f03_wd3_s3 | 0.25 | 190 | 313 | 1340, 1880, 1250 | 1490 | 4.76 | 6270 |
| zp113_f03_wd3_s4 | 0.25 | 160 | 210 | 450, 430, 350 | 410 | 1.95 | 2740 |
| zp113_f03_wd3_s5 | 0.25 | 210 | 260 | 4020, 6370, 4210 | 4867 | 18.72 | 11900 |
| zp113_f03_tf_s3 | 0.5 | 430 | 793 | 7820, 7670, 9000 | 8163 | 10.29 | 12750 |
| zp113_f03_tf_s4 | 0.5 | 250 | 450 | 1470, 1600, 1150 | 1407 | 3.13 | 4970 |
| zp113_f03_tf_s5 | 0.5 | 360 | 737 | 9510, 8610, 9160 | 9093 | 12.34 | 12750 |
| zp113_f03_wd3_s3 | 0.5 | 170 | 263 | 400, 510, 640 | 517 | 1.96 | 3860 |
| zp113_f03_wd3_s4 | 0.5 | 140 | 237 | 270, 220, 230 | 240 | 1.01 | 1880 |
| zp113_f03_wd3_s5 | 0.5 | 180 | 257 | 1330, 2610, 1020 | 1653 | 6.44 | 6780 |
| zp113_f03_tf_s3 | 0.8 | 290 | 540 | 920, 1370, 940 | 1077 | 1.99 | 4950 |
| zp113_f03_tf_s4 | 0.8 | 310 | 390 | 510, 410, 410 | 443 | 1.14 | 2190 |
| zp113_f03_tf_s5 | 0.8 | 610 | 533 | 1550, 1340, 1240 | 1377 | 2.58 | 5330 |
| zp113_f03_wd3_s3 | 0.8 | 130 | 250 | 210, 220, 200 | 210 | 0.84 | 1600 |
| zp113_f03_wd3_s4 | 0.8 | 160 | 197 | 170, 160, 150 | 160 | 0.81 | 650 |
| zp113_f03_wd3_s5 | 0.8 | 130 | 197 | 260, 280, 300 | 280 | 1.42 | 2880 |

## Counts (descriptive; means over draws)

- start 0.25: of 6 bases, random slower than wrong-frequency Fourier in 6; slower than the real Fourier cut in 6; sooner than the restart in 6
- start 0.5: of 6 bases, random slower than wrong-frequency Fourier in 6; slower than the real Fourier cut in 6; sooner than the restart in 6
- start 0.8: of 6 bases, random slower than wrong-frequency Fourier in 4; slower than the real Fourier cut in 5; sooner than the restart in 6
