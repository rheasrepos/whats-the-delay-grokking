# Project status and verdict table (Dec 2; rows 57 on and the Dec 7-9 cautions added Dec 9; the Dec 2 version is
# notes/archive/project_status_dec2.md; collated by Claude from notes/pipeline.md; replaces notes/checkin_status.md,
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
| 56 | LASER in Pythia-160m across training (bios gender task) | floor: uncut report accuracy 0.487, inside the pre-set 0.45-0.55 band, so the grid was not run; uninformative | DESC (null) | pipeline.md Dec 4 (no notes file: the grid never ran) |
| 57A-D | Loss-surface descriptions (Fourier labels along the rule-51 curves, idealized models, gradient share, one 2-D plane) | descriptive; 36 of 36 curves re-fit with the same barriers | DESC | landscape57A.md, landscape57B.md, grad57.md, landscape57D.md |
| 57E | W_E's key part held from 0.25 | T longer than the restart's by 1,280 to 10,160 steps in 4 of 6, by 30 steps in 1, never reached in 1; random part held: longer by 90 to 1,140 steps in 6 of 6 | DESC | v57_rule57E.md, v57r_rand_draws.md |
| 57F | W_E's key part zeroed and kept at 0 from 0.25 | T longer than the restart's in 3, shorter in 3; random part zeroed (shared draw): shorter in 6 of 6 | DESC | v57z_rule57F.md, v57r_rand_draws.md |
| 57F at 0.8 | Same, from 0.8 | T longer than the restart's in 6 of 6 (1.6x to 3.2x); random part zeroed: all draws longer in 2 bases, shorter in 3, within 50 steps in 1; ending keys share 0 of K with the zeroed keys in 6 of 6 | EXPL (post hoc, Dec 7) | v57z8_zero80.md |
| 57G | Key part zeroed in the trained model, no training | clean accuracy 0.03-0.08 (removes 62-76% of W_E's squared norm); random part of the same dimension 0.87-1.00 (removes 2-7%) | DESC | ablate57.md, ablate57r.md |
| 57G controls | Same norm removed another way | random directions 0.02-0.06; top-2K SVD directions 0.02-0.08; shrink to the same norm 0.98-1.00 in 4 bases, 0.51 and 0.19 in 2 | EXPL (post hoc, Dec 7) | ablate57n.md |
| sign tests | Exact one-sided sign test, Holm across the 41 cited counts | 3 of 41 adjusted p < 0.05 (all n = 12) | EXPL | signtests.md, cited_counts.md |
| path views | One base run with no circuit assumed (path plane, per-pair losses, answer table, two neurons) | descriptive; plane holds 91% of the path's variance | EXPL (post hoc, Dec 8) | pathviews.md |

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
- Dec 7 CORRECTION (reproducibility): continuations from the same checkpoint are not bit-reproducible. Replays: T = 140
  both times (metrics within 1e-3); 21,150 -> 21,100; 7,820 -> 7,800 and 7,610. Rhea's Dec 7 reading covers moves of tens
  (no effect) and hundreds (close comparisons reported as ties); the 210-step case has not been applied to any comparison
  yet (her decision, open). pipeline.md Dec 7-8.
- NOT RUN: the 126 per-base random draws for the transfer settings (replay gate failed twice, Dec 8); notes/v_prand.md
  shows them as missing, so the "transfer settings were not rerun with the per-base random control" item above stays open.
- Dec 5: the first random control for the hold and zeroing tests was one draw shared across bases (design error, logged);
  per-base draws r1, r2 added (v57r_rand_draws.md, ablate57r.md).
- Dec 9: notes/cut_mechanism.md header sentence corrected to the script's wording; no number changed.
- Rhea's open readings: the hold result and outcome (b) from Dec 4; the 0.25 vs 0.8 zeroing results; the norm-matched
  ablation controls; how counts with n = 6 are worded given the sign tests.
- Rhea's open blank: pipeline.md line 518 ("[Rhea to fill in]").

## Figures
figures/report_actII.png, figures/report_transfer.png (src/figs_report.py); per-rule figures named after their notes file.
Dec 7-9: figures/holdzero.png (src/holdzero_fig.py), figures/pathplane_contour.png and figures/clean_loss_heatmap.png
(src/pathviews_figs.py); eleven widgets in blog/assets/html/2026-04-27-rank-cuts-grokking/ (scripts/blog_widgets.py), including transfer.html
(the transfer settings, read from notes/v_prand.md).
