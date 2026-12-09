# Counts to test with a sign test (fixed Dec 7, BEFORE any p-value was computed; Rhea: exact one-sided sign test, Holm)

Included: pairwise comparisons per base run ("A sooner than B in k of n"), where chance is 1/2 under a no-difference null.
k counts the runs in the direction the record states (e.g. "SVD cut sooner than random 0/6" is listed as "SVD cut slower
than random 6/6"). p = P(X >= k), X ~ Binomial(n, 1/2); Holm across every row. Counts summed over starts that reuse the same
bases (18/18, 54/54) are split per start, because the runs are not independent across starts.

Excluded, with reason: threshold counts with no 1/2 null (unlock +5 points, rest share halfway mark, best rank > 2K, T < 600,
re-init T > 2x, frozen W_U still groks, composite pass criteria of rules 21 and 42, width cells needing >= 2 of 3,
"restart T shrinks with start" (chance 1/6, not 1/2), "54/54 grok").
When notes/v_prand.md exists (per-base random draws), its rows replace the seed-0 random rows marked (seed 0) below.

| id | claim (direction stated) | k | n | source |
|---|---|---|---|---|
| r16 | cut-then-train sooner than restart (cells) | 5 | 6 | cut_train.md |
| r19 | W_E Fourier sooner than norm-matched random at 0.5 (seed 0) | 6 | 6 | v15_rule19.md |
| r20a | SVD cut of W_E slower than random | 6 | 6 | v16_rule20.md |
| r20b | SVD cut of W_E slower than Fourier | 6 | 6 | v29_rule29_30.md |
| r22a | recipe sooner than restart, tmem trigger | 5 | 6 | v18_rule22.md |
| r22b | recipe sooner than random, tmem trigger (seed 0) | 6 | 6 | v18_rule22.md |
| r22c | recipe sooner than restart, four trigger | 6 | 6 | v18_rule22.md |
| r22d | recipe sooner than random, four trigger (seed 0) | 6 | 6 | v18_rule22.md |
| p97a | p = 97: recipe sooner than restart, tmem | 3 | 3 | v22_rule22_p97.md |
| p97b | p = 97: recipe sooner than random, tmem (seed 0) | 3 | 3 | v22_rule22_p97.md |
| p97c | p = 97: recipe sooner than restart, four | 3 | 3 | v22_rule22_p97.md |
| p97d | p = 97: recipe sooner than random, four (seed 0) | 3 | 3 | v22_rule22_p97.md |
| r25a | repeated W_U cut sooner than single cut | 6 | 6 | v21_rule25.md |
| r25b | repeated W_E edit sooner than single edit | 2 | 6 | v21_rule25.md |
| r26 | neuron redundancy rises (not falls) at the grok | 12 | 12 | barlow_r.md |
| r27a | 2 layers: recipe sooner than restart, tmem | 6 | 6 | v27_rule27_2layer.md |
| r27b | 2 layers: recipe sooner than random, tmem (seed 0) | 6 | 6 | v27_rule27_2layer.md |
| r27c | 2 layers: recipe sooner than restart, four | 6 | 6 | v27_rule27_2layer.md |
| r27d | 2 layers: recipe sooner than random, four (seed 0) | 6 | 6 | v27_rule27_2layer.md |
| r28a | multiplication, index basis: recipe sooner than restart | 6 | 6 | v28_rule28_mult.md |
| r28b | multiplication, index basis: recipe sooner than random (seed 0) | 2 | 6 | v28_rule28_mult.md |
| r35a | multiplication: log-Fourier sooner than its random control | 4 | 6 | v34_rule34_35.md |
| r35b | multiplication: log-Fourier sooner than index-Fourier | 4 | 6 | v34_rule34_35.md |
| r29a | W_E learning rate x10 sooner than restart | 4 | 6 | v29_rule29_30.md |
| r29b | W_E frozen later than restart | 6 | 6 | v29_rule29_30.md |
| r30 | Fourier sooner than full-rank shrink to the same norm | 6 | 6 | v29_rule29_30.md |
| r43 | straight-line barrier follows key overlap (edited lines) | 15 | 18 | mode_conn.md |
| r46a | wrong-frequency Fourier slower than own, start 0.25 | 6 | 6 | v46_rule46_wrongfreq.md |
| r46b | wrong-frequency Fourier slower than own, start 0.5 | 6 | 6 | v46_rule46_wrongfreq.md |
| r46c | wrong-frequency Fourier slower than own, start 0.8 | 5 | 6 | v46_rule46_wrongfreq.md |
| r46d | wrong-frequency Fourier sooner than restart, start 0.25 | 6 | 6 | v46_rule46_wrongfreq.md |
| r46e | wrong-frequency Fourier sooner than restart, start 0.5 | 6 | 6 | v46_rule46_wrongfreq.md |
| r46f | wrong-frequency Fourier sooner than restart, start 0.8 | 6 | 6 | v46_rule46_wrongfreq.md |
| r47a | per-base random slower than wrong-frequency Fourier, start 0.25 | 6 | 6 | v47_rule47a_rand.md |
| r47b | per-base random slower than wrong-frequency Fourier, start 0.5 | 6 | 6 | v47_rule47a_rand.md |
| r47c | per-base random slower than wrong-frequency Fourier, start 0.8 | 4 | 6 | v47_rule47a_rand.md |
| r47d | per-base random sooner than restart, start 0.25 | 6 | 6 | v47_rule47a_rand.md |
| r47e | per-base random sooner than restart, start 0.5 | 6 | 6 | v47_rule47a_rand.md |
| r47f | per-base random sooner than restart, start 0.8 | 6 | 6 | v47_rule47a_rand.md |
| r49a | composite moduli: recipe sooner than random (seed 0) | 12 | 12 | v49_rule49_composite.md |
| r49b | composite moduli: recipe sooner than restart | 12 | 12 | v49_rule49_composite.md |
