# 57F at the 0.8 start: W_E's key part (or a random part) zeroed and kept at 0 (POST HOC, Dec 7; src/v57z8_summary.py)

Cells: T / sustained T (steps from the 0.8 start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).
Key share at start = share of W_E's squared norm in the key subspace at the 0.8 checkpoint, before zeroing.

| base | key share at start | nothing changed (ct32 restart) | key part zeroed | random part zeroed, r0 | random part zeroed, r1 | random part zeroed, r2 |
|---|---|---|---|---|---|---|
| zp113_f03_tf_s3 | 0.169 | 4950 / 4950 (final clean acc 0.999) | 9820 / 10230 (final clean acc 1.000) | 5550 / 5550 (final clean acc 0.993) | 6000 / 7300 (final clean acc 0.990) | 5500 / 5500 (final clean acc 0.986) |
| zp113_f03_tf_s4 | 0.223 | 2190 / 3240 (final clean acc 1.000) | 4560 / 4780 (final clean acc 0.998) | 1660 / 1950 (final clean acc 0.999) | 1780 / 2090 (final clean acc 0.995) | 1900 / 2020 (final clean acc 0.997) |
| zp113_f03_tf_s5 | 0.236 | 5330 / 5740 (final clean acc 0.999) | 11690 / 12070 (final clean acc 1.000) | 6810 / 9850 (final clean acc 0.988) | 5700 / 6300 (final clean acc 0.994) | 5990 / 7420 (final clean acc 0.989) |
| zp113_f03_wd3_s3 | 0.128 | 1600 / 1600 (final clean acc 1.000) | 2550 / 2550 (final clean acc 1.000) | 1190 / 1190 (final clean acc 0.996) | 1360 / 1360 (final clean acc 1.000) | 1220 / 1220 (final clean acc 1.000) |
| zp113_f03_wd3_s4 | 0.215 | 650 / 650 (final clean acc 1.000) | 1390 / 1390 (final clean acc 1.000) | 700 / 700 (final clean acc 0.998) | 630 / 630 (final clean acc 0.996) | 620 / 620 (final clean acc 0.997) |
| zp113_f03_wd3_s5 | 0.109 | 2880 / 2880 (final clean acc 1.000) | 9240 / 9240 (final clean acc 1.000) | 2090 / 2090 (final clean acc 0.998) | 2110 / 2110 (final clean acc 1.000) | 2370 / 2370 (final clean acc 0.999) |

Never reached clean accuracy 0.95 within the budget: nothing changed (ct32 restart): 0; key part zeroed: 0; random part zeroed, r0: 0; random part zeroed, r1: 0; random part zeroed, r2: 0

## Keys the zeroed runs end with (definition B, last checkpoint)

Kmax (as fixed Dec 4) = 5.

| base | zeroed keys | key part zeroed | random part zeroed, r0 | random part zeroed, r1 | random part zeroed, r2 |
|---|---|---|---|---|---|
| zp113_f03_tf_s3 | [11, 29, 41] | [23, 30, 38, 42] (K = 4; 0 of 4 in the zeroed keys; Fourier circuit) | [11, 23, 29] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) | [11, 29, 41] (K = 3; 3 of 3 in the zeroed keys; Fourier circuit) | [11, 29, 41] (K = 3; 3 of 3 in the zeroed keys; Fourier circuit) |
| zp113_f03_tf_s4 | [8, 26, 54] | [4, 14, 35, 41] (K = 4; 0 of 4 in the zeroed keys; Fourier circuit) | [4, 8, 26, 54] (K = 4; 3 of 4 in the zeroed keys; Fourier circuit) | [4, 26, 54] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in the zeroed keys; Fourier circuit) |
| zp113_f03_tf_s5 | [28, 41, 46, 47] | [12, 45, 48] (K = 3; 0 of 3 in the zeroed keys; Fourier circuit) | [28, 41, 45, 46] (K = 4; 3 of 4 in the zeroed keys; Fourier circuit) | [28, 41, 46, 47] (K = 4; 4 of 4 in the zeroed keys; Fourier circuit) | [28, 41, 45, 46] (K = 4; 3 of 4 in the zeroed keys; Fourier circuit) |
| zp113_f03_wd3_s3 | [23, 29] | [30, 38, 55] (K = 3; 0 of 3 in the zeroed keys; Fourier circuit) | [11, 29, 30] (K = 3; 1 of 3 in the zeroed keys; Fourier circuit) | [11, 29, 30] (K = 3; 1 of 3 in the zeroed keys; Fourier circuit) | [11, 29, 30] (K = 3; 1 of 3 in the zeroed keys; Fourier circuit) |
| zp113_f03_wd3_s4 | [8, 26, 54] | [14, 35, 41] (K = 3; 0 of 3 in the zeroed keys; Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in the zeroed keys; Fourier circuit) | [8, 26, 54] (K = 3; 3 of 3 in the zeroed keys; Fourier circuit) | [26, 35, 54] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) |
| zp113_f03_wd3_s5 | [41, 47] | [31, 46, 48] (K = 3; 0 of 3 in the zeroed keys; Fourier circuit) | [41, 46, 47] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) | [41, 46, 47] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) | [41, 46, 47] (K = 3; 2 of 3 in the zeroed keys; Fourier circuit) |
