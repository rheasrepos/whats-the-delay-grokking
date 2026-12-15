# Check-in outline: findings with what is borrowed and what is new (Nov 17; numbers from the notes named)

| # | Finding | Number (source) | Borrowed from | New here | Rule / status |
|---|---|---|---|---|---|
| 0 | Setup | p = 113 and 97, 30% train, 1-layer transformer, AdamW lr 1e-3, wd 0.3/1/3, 3 seeds: 12 runs | Nanda et al. 2023 (task, model, optimizer) | wd sweep, second prime; init, trainable biases and float32 differ from Nanda (checked in v9) | - |
| 1 | The test plateau is the commutative symmetry | 0.27 all test pairs vs 0.000-0.001 clean pairs (pipeline.md) | Symmetry noted by He et al. 2026; Salah & Yevick remove it from training | Scoring every result on clean pairs | setup choice |
| 2 | No cut unlocks generalization early | No cut reaches 95% before the grok; W_U gain peaks at a median ~12 points (aligned_average.png) | Rank cut and validation-chosen rank: LASER (Sharma et al. 2024) | Applying it at pre-grok checkpoints, with controls | rules 1-2 |
| 3 | Best rank exceeds 2K | 8-24 vs 6-8 in 11/11 runs (recompute_k.md) | Key frequencies: Nanda | Neuron-level K with a tolerance; comparison with 2K | correction 14 |
| 4 | The cut is not selective | 0/12 reach halfway; cut covers -10% to 36% of the distance (neuron_q3.md); training accuracy 1.00 -> 0.14-0.38 after the cut (laser.npz) | Key / non-key split of neuron activity: Nanda | Rest share and the halfway test | rule 15; training-accuracy part descriptive |
| 5 | Training from a cut checkpoint groks sooner | 5/6 cells; median 500-1250 steps saved (cut_train.md); same at thresholds 0.5-0.99 (mirage_checks.md) | Closest prior work: Minegishi et al. (pruned subnetworks speed grokking) | A rank cut of one matrix at a pre-grok checkpoint, restart as control | rule 16; threshold check exploratory |
| 6 | A cut start is no closer to where training ends | Barrier same or higher in 7/8 cells; uncut barrier 0.38 -> 0.001 from 0.5 to 0.95 t_gen (interp_2K.md) | Path analysis: Frankle et al. 2020; barrier formula: Entezari et al. 2021 | Endpoints = cut checkpoint and the same run's later checkpoint | v13 (redo at 2K) |
| 7 | Internal measures move long before accuracy | Start at 0.33-0.58 t_gen; accuracy at 0.91 (transition_windows.md) | Effective rank: Roy & Vetterli 2007; rank falls at generalization: Yunis et al. 2024; progress measures: Nanda | All measures on one aligned time axis, 12 runs | exploratory |
| 8 | No measure is both early and hindsight-free | Online effective-rank onset fires 0.54-0.96 t_gen early (spectra_v11.log) | - | Online onset definition (rule 7) | rule 7 + exploratory |
| 9 | Holds under Nanda's exact setup | Rule-15 test 0/3; cut-then-train 5/6 cells; groks sooner (v9_nanda_match.md, v10_cut_train.md) | Nanda's init, frozen biases, float64 loss | The comparison | exploratory |

Side observation (not a finding): seed 1 is furthest through cleanup at 0.8 t_gen in all four groups (neuron_q3.md).
Figures: summary_fig1_training, checkin_rule15, checkin_rule16 or cut_train_km, aligned_average, transition_windows.
