# Project status and verdict table (Dec 2; collated by Claude from notes/pipeline.md; replaces notes/checkin_status.md,
# whose Nov 17 version is in notes/archive/checkin_status_nov17.md)
CONF = pre-registered pass; NULL = pre-registered fail; DESC = descriptive rule; EXPL = exploratory / post hoc.
FRESH = on seeds or models not used to design it. Numbers are quoted from the source files, not recomputed here.

| rule | question | verdict | type | source |
|---|---|---|---|---|
| 1-2 | Does a cut unlock generalization early? | Rule 2's +5-point mark: met by W_out 12/12, W_U 12/12, W_L 11/12, W_E 4/12 runs, late (lead 0.02-0.42 of t_gen); never by W_in, attention, random, bottom-k. No cut reaches 0.95 more than one checkpoint before the uncut model (2/12 one checkpoint early) | mixed (see note) | v_part1_gaps.md, v6_results.md, pipeline.md Nov 17 |
| 3, 7 | Effective-rank onset before the grok (uses t_gen / online) | descriptive | DESC | v_part1_gaps.md |
| 10 | Attention cuts (W_Q, W_K, W_V, W_O) under rules 1-2 | no unlock in 12/12 for each | NULL | v_part1_gaps.md |
| 12 | Greedy composed cuts (LASER's procedure) | descriptive | DESC | v_part1_gaps.md |
| 14 | Is the best rank 2K? | No, higher in 12/12 (was 11/11 before the wd0.3_s2 rerun; corrected Dec 3) | NULL | recompute_k.md, v_counts.md |
| 15 | Does the cut do what cleanup does? | No, 0/12 | NULL | neuron_q3.md, v_counts.md |
| 16 | Does a cut speed up later training? | 5 of 6 cells | CONF | cut_train.md |
| 17 | Width sweep on HPC (Part 1 questions) | not run (closed Dec 3; rule 44 tests the recipe at widths, not these questions) | not run | pipeline.md Nov 16-17, Dec 3 |
| 18 | Is that just norm? | Beyond norm; random subspace does as well | mixed | v14_norm_control.md |
| 19 | W_E Fourier projection vs norm-matched random (one fixed draw) at 0.5 | 6/6 sooner | CONF | v15_rule19.md |
| 20 (+addendum) | SVD cut of W_E vs random / vs Fourier | 0/6, 0/6 | NULL | v16_rule20.md, v29_rule29_30.md |
| 21 | W_E x W_U redundancy | 3/6, split by weight decay (fragile near the floor) | NULL | v17_rule21.md, v23_rule21_fine.md |
| 22 | No-hindsight recipe on seeds 3-5 | 4/4 primaries | CONF, FRESH | v18_rule22.md |
| 22 at p = 97 | same recipe | 3/3 per primary (pass mark 2 of 3) | CONF | v22_rule22_p97.md |
| 23 | Can the basis be found from training data? | No (both selectors) | NULL | v19_rule23.md |
| 24 | Circuit waiting downstream? | 3/6, unresolved | NULL | v20_rule24.md |
| 25 | Repeated cuts | W_U repeat helps 6/6; W_E repeat 2/6 | CONF / NULL | v21_rule25.md |
| 26 | Neuron redundancy falls at the grok | No, it rises 12/12 | NULL | barlow_r.md |
| 27 | Recipe in 2 layers | 6/6 per primary | CONF | v27_rule27_2layer.md |
| 28, 35 | Multiplication: index basis / discrete-log basis | index fails as predicted; log basis 4/6, 4/6 | CONF (35 weak) | v28_rule28_mult.md, v34_rule34_35.md |
| 29 | W_E lr x10 sooner; frozen W_E later | 4/6 (weak); 6/6 | CONF | v29_rule29_30.md |
| 30 | Fourier vs full-rank shrink to the same norm | 6/6 | CONF | v29_rule29_30.md |
| 31 | First 1000 steps after the cut | descriptive | DESC | postcut_trace.md |
| 32 | Constant time after the edit | 5/6 | CONF, FRESH (partly seen in rule 22) | v32_rule32.md |
| 33a, 33c | W_E statistic vs T; when SVD aligns with the circuit | exploratory; 33c fails | EXPL / NULL | we_stat_vs_T.md, laser_timing.md |
| 34 | Frozen W_U still groks | 2/6: freezing is not W_E-specific | NULL | v34_rule34_35.md |
| 36-37 | Strip the network / the edit | descriptive | DESC | v36_rule36_37.md |
| 38 | Recipe at 20% and 15% data | fails the pass mark | NULL | v38_rule38_lowdata.md |
| 39-41 | Swap, remove, locate | descriptive | DESC | v39_rule39_41.md |
| 42 | Flatness explains the edit | 0/6 | NULL | sharpness.md |
| 43 | Straight-line barrier follows key overlap | 15/18 (narrow) | CONF, FRESH | mode_conn.md |
| 44 | Recipe at widths 256, 512 | 8/8 cells | CONF, FRESH | v44_rule44_width.md |
| 45 | Edit in Pythia-160m | floor effect, uninformative | DESC (null) | pythia_edit.md |
| 46 | Wrong Fourier frequencies | still fast, 54/54 | DESC, FRESH | v46_rule46_wrongfreq.md |
| 47a | Random subspace, a different one per base | slower than wrong-frequency Fourier in 6/6, 6/6, 4/6 by start | DESC, FRESH | v47_rule47a_rand.md |
| 47b | Which frequencies the circuit uses | kept ones early; half original at 0.8 | DESC | freq47.md |
| 48 | J-lens lead (2 layers) | exploratory lead, confounded | EXPL | jlens48.md |
| 49 | Composite moduli 111, 115 | recipe sooner in 12/12 cells | DESC, FRESH | v49_rule49_composite.md |
| 50 | Per-matrix weight decay | only decay-everywhere groks | DESC | v50_rule50_wd.md |
| 51 | Curved mode connectivity | every pair connected | DESC | bezier51.md |
| 52 | SVD cut vs key restriction agreement | they disagree | DESC | agree52.md |
| 53 | Cuts rescaled to the original norm | speedup kept | DESC | v53_rule53_rescale.md |
| 54 | Directions beyond 2K | mostly diffuse | DESC | svdirs54.md |
| 55 | Post hoc robustness (time shares, stays grokked, composite keys) | see files | EXPL | robust55.md, keys55.md |

## Corrections and cautions to carry into the report
- Dec 3 correction (rules 1-2): this table and the README said "No" (no early unlock). By rule 2's own definition
  (validation-selected cut beats the uncut model by >= 5 points on the report half before t_gen) the output-side cuts DO
  unlock, late in the plateau; what they do not do is reach 0.95 earlier (Nov 17 check). Both statements are in
  v_part1_gaps.md / v6_results.md and pipeline.md Nov 17; the report should state both, with the definitions.
- Nov 27 corrections (three wrong numbers), fixed-seed random control in rules 19/22/27/44/49, T = first crossing:
  pipeline.md Nov 27. Rule 43's wording after rule 51; reproducibility across batches: pipeline.md Dec 1-2.
- Open: p = 97 key projection keeps only 0.60-0.69 accuracy (test1_keyproj.md); wd 0.3 edits never run; rule 48
  follow-up; transfer settings were not rerun with the per-base random control.
- Dropped with reasons: re-initialise + rank constraint, NTK drift (pipeline.md Dec 1).
- Composite key sets (rule 55c, keys55.md): 5 of 20 keys share a factor with n; too few to test for avoidance.
- Rhea's open blank: pipeline.md line 518 ("[Rhea to fill in]").

## Figures
figures/report_actII.png, figures/report_transfer.png (src/figs_report.py); per-rule figures named after their notes file.
