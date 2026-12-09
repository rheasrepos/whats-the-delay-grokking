# Sign tests for the cited counts (src/signtests.py; list fixed in notes/cited_counts.md)

41 counts. p = P(X >= k), X ~ Binomial(n, 1/2), one-sided in the stated direction; Holm-adjusted across all 41.
Smallest possible p: 1/8 for n = 3, 1/64 for n = 6, 1/4096 for n = 12.

| id | claim | k/n | p | Holm-adjusted p | source |
|---|---|---|---|---|---|
| r16 | cut-then-train sooner than restart (cells) | 5/6 | 0.1094 | 1.0000 | cut_train.md |
| r19 | W_E Fourier sooner than norm-matched random at 0.5 (seed 0) | 6/6 | 0.0156 | 0.5781 | v15_rule19.md |
| r20a | SVD cut of W_E slower than random | 6/6 | 0.0156 | 0.5781 | v16_rule20.md |
| r20b | SVD cut of W_E slower than Fourier | 6/6 | 0.0156 | 0.5781 | v29_rule29_30.md |
| r22a | recipe sooner than restart, tmem trigger | 5/6 | 0.1094 | 1.0000 | v18_rule22.md |
| r22b | recipe sooner than random, tmem trigger (seed 0) | 6/6 | 0.0156 | 0.5781 | v18_rule22.md |
| r22c | recipe sooner than restart, four trigger | 6/6 | 0.0156 | 0.5781 | v18_rule22.md |
| r22d | recipe sooner than random, four trigger (seed 0) | 6/6 | 0.0156 | 0.5781 | v18_rule22.md |
| p97a | p = 97: recipe sooner than restart, tmem | 3/3 | 0.1250 | 1.0000 | v22_rule22_p97.md |
| p97b | p = 97: recipe sooner than random, tmem (seed 0) | 3/3 | 0.1250 | 1.0000 | v22_rule22_p97.md |
| p97c | p = 97: recipe sooner than restart, four | 3/3 | 0.1250 | 1.0000 | v22_rule22_p97.md |
| p97d | p = 97: recipe sooner than random, four (seed 0) | 3/3 | 0.1250 | 1.0000 | v22_rule22_p97.md |
| r25a | repeated W_U cut sooner than single cut | 6/6 | 0.0156 | 0.5781 | v21_rule25.md |
| r25b | repeated W_E edit sooner than single edit | 2/6 | 0.8906 | 1.0000 | v21_rule25.md |
| r26 | neuron redundancy rises (not falls) at the grok | 12/12 | 0.0002 | 0.0100 | barlow_r.md |
| r27a | 2 layers: recipe sooner than restart, tmem | 6/6 | 0.0156 | 0.5781 | v27_rule27_2layer.md |
| r27b | 2 layers: recipe sooner than random, tmem (seed 0) | 6/6 | 0.0156 | 0.5781 | v27_rule27_2layer.md |
| r27c | 2 layers: recipe sooner than restart, four | 6/6 | 0.0156 | 0.5781 | v27_rule27_2layer.md |
| r27d | 2 layers: recipe sooner than random, four (seed 0) | 6/6 | 0.0156 | 0.5781 | v27_rule27_2layer.md |
| r28a | multiplication, index basis: recipe sooner than restart | 6/6 | 0.0156 | 0.5781 | v28_rule28_mult.md |
| r28b | multiplication, index basis: recipe sooner than random (seed 0) | 2/6 | 0.8906 | 1.0000 | v28_rule28_mult.md |
| r35a | multiplication: log-Fourier sooner than its random control | 4/6 | 0.3438 | 1.0000 | v34_rule34_35.md |
| r35b | multiplication: log-Fourier sooner than index-Fourier | 4/6 | 0.3438 | 1.0000 | v34_rule34_35.md |
| r29a | W_E learning rate x10 sooner than restart | 4/6 | 0.3438 | 1.0000 | v29_rule29_30.md |
| r29b | W_E frozen later than restart | 6/6 | 0.0156 | 0.5781 | v29_rule29_30.md |
| r30 | Fourier sooner than full-rank shrink to the same norm | 6/6 | 0.0156 | 0.5781 | v29_rule29_30.md |
| r43 | straight-line barrier follows key overlap (edited lines) | 15/18 | 0.0038 | 0.1432 | mode_conn.md |
| r46a | wrong-frequency Fourier slower than own, start 0.25 | 6/6 | 0.0156 | 0.5781 | v46_rule46_wrongfreq.md |
| r46b | wrong-frequency Fourier slower than own, start 0.5 | 6/6 | 0.0156 | 0.5781 | v46_rule46_wrongfreq.md |
| r46c | wrong-frequency Fourier slower than own, start 0.8 | 5/6 | 0.1094 | 1.0000 | v46_rule46_wrongfreq.md |
| r46d | wrong-frequency Fourier sooner than restart, start 0.25 | 6/6 | 0.0156 | 0.5781 | v46_rule46_wrongfreq.md |
| r46e | wrong-frequency Fourier sooner than restart, start 0.5 | 6/6 | 0.0156 | 0.5781 | v46_rule46_wrongfreq.md |
| r46f | wrong-frequency Fourier sooner than restart, start 0.8 | 6/6 | 0.0156 | 0.5781 | v46_rule46_wrongfreq.md |
| r47a | per-base random slower than wrong-frequency Fourier, start 0.25 | 6/6 | 0.0156 | 0.5781 | v47_rule47a_rand.md |
| r47b | per-base random slower than wrong-frequency Fourier, start 0.5 | 6/6 | 0.0156 | 0.5781 | v47_rule47a_rand.md |
| r47c | per-base random slower than wrong-frequency Fourier, start 0.8 | 4/6 | 0.3438 | 1.0000 | v47_rule47a_rand.md |
| r47d | per-base random sooner than restart, start 0.25 | 6/6 | 0.0156 | 0.5781 | v47_rule47a_rand.md |
| r47e | per-base random sooner than restart, start 0.5 | 6/6 | 0.0156 | 0.5781 | v47_rule47a_rand.md |
| r47f | per-base random sooner than restart, start 0.8 | 6/6 | 0.0156 | 0.5781 | v47_rule47a_rand.md |
| r49a | composite moduli: recipe sooner than random (seed 0) | 12/12 | 0.0002 | 0.0100 | v49_rule49_composite.md |
| r49b | composite moduli: recipe sooner than restart | 12/12 | 0.0002 | 0.0100 | v49_rule49_composite.md |

Holm-adjusted p < 0.05: 3 of 41.
