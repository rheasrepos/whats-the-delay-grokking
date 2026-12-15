# Figure inferences (Rhea's readings, card by card; started Nov 17)

Each entry: what Rhea inferred, then what the saved data supports. These are interpretations, not rule 1-17 verdicts.

## Card 1: summary_fig1_training.png (training curves, p = 113, wd 1, seeds 0-2)
- Rhea: the ~27% test plateau exists because the model exploits the symmetry (a,b)/(b,a); on pairs where it cannot,
  accuracy stays at the floor. So symmetric test data inflates the score, and you may not want it in the test set.
  Open question she raised: if the DATA had no such symmetry, would generalization itself change?
- Supported: plateau accuracy ~0.27 on all test pairs vs 0.000-0.001 on clean pairs (pipeline.md, laser v4 results).
  This is why every result uses the clean split.
- Not supported as worded: "even more delayed grokking" on clean pairs. Both curves are the SAME model scored two
  ways, and they jump together: all-pairs vs clean grok step 17897/17897, 14346/14637, 20602/20602
  (notes/fixed_points.md). The symmetry raises the plateau's height; it does not move the grok.
- Untested here: training without the symmetry (e.g. only pairs with a <= b, or a non-commutative operation).
  Prior work: Salah & Yevick train on j >= i only and still see grokking.

## Card 2: checkin_rule15.png (rest share at 0.8 t_gen: uncut, after the rank-2K cut, end of training)
- Rhea: seed-1 runs sit lower overall; wd3_s2 stands out; the black-red gap might widen when the process is faster;
  red near the halfway mark is the good case; asked what the line length means and why the measure is MLP-only.
- Line length (black to blue) = how much rest share training still removes after 0.8 t_gen, i.e. cleanup still to come.
- Share of that distance the cut covers, (black - red) / (black - blue), from notes/neuron_q3.md: -10% to 36%
  (rule 15 needs 50%). Highest: wd3_s0 36%, wd0.3_s1 34%, wd1_s1 31%. Zero or negative: wd3_s2, wd0.3_s0, p97_s2.
- Supported: both seed-1 runs at p = 113 (wd 1, wd 3) have the lowest uncut values (0.48, 0.27) and end near 0.01.
- Not supported: gap vs speed. Gaps by setting: wd 3 (fastest) 0.178 / 0.073 / 0.002; wd 0.3 (slowest)
  -0.016 / 0.122 / 0.106. No ordering by speed.
- Pattern that does show (eyeballed from 12 values, not tested): the cut lowers rest share most when the uncut value
  is in the middle (0.45-0.65) and does nothing or raises it when the uncut value is still above ~0.73.
- wd3_s2 is the run where cleanup is latest (0.909 at 0.8 t_gen), not the best-trained one; its end value 0.100 is mid-range.
- MLP-only: rest share follows Nanda's neuron-level analysis. The direct paths from embeddings and attention to the
  logits are not split this way; that they are negligible was not checked here (limitation).
- Rhea (follow-up): the low black values cluster. Checked: it is the SEED. Seed 1 has the lowest uncut rest share
  at 0.8 t_gen in all four groups (wd 1: 0.48 vs 0.71 / 0.77; wd 0.3: 0.45 vs 0.73 / 0.56; wd 3: 0.27 vs 0.64 / 0.91;
  p = 97: 0.52 vs 0.65 / 0.82), and seed 2 the highest in three of four. Lower = further through cleanup at that
  moment, not a better final model. The seed fixes both the init and the train/test split, so the cause is not separated.

## Card 3: checkin_rule16.png (cut minus restart, clean grok step, by cell)
- Rhea: rank cuts help cleanup, because cutting saves a considerable number of steps to generalization.
- Supported: the cut run groks sooner than the restart in >= 5/6 base runs in 5 of 6 cells (cut_train.md). Share of
  the REMAINING time saved vs restart (median, pipeline.md v8 entry): 0.18 / 0.22 / 0.24 from 0.5 t_gen and
  0.42 / 0.32 / 0.53 from 0.8 t_gen (wu_val / wout_val / wu_2K). Against the whole run it is roughly 5-10%.
- Not established: that the speedup comes from helping cleanup. The cut also removes most of the matrix's norm
  (W_U at 2K keeps a median 0.25-0.32 of squared norm), and lower weight norm alone is known to speed grokking.
  Rule 16's only control is the no-cut restart; there is no norm-matched control (same norm removed without
  choosing the top directions: uniform rescaling, or a random / bottom-k subspace of equal norm).
- Candidate for further work: that norm-matched control. It separates "low rank helps" from "less norm helps".

## Card (Fig2): aligned_average.png (12 runs aligned at the grok, each measure in its own units)
- Rhea: the spike in the accuracy added by the cut, and its sharp end at the grok, is the most interesting feature.
  The run-to-run band is much thinner for effective rank and accuracy than for rest share, overlap and circuit share.
- Spike: the gain peaks at a median of about 12 points near 0.95 t_gen and is zero after the grok. The fall is a
  ceiling: once the uncut model is at 100% there is nothing to add. The rise happens in the same late window where
  overlap is climbing (transition_windows.md). Reading (not measured): the cut model's accuracy curve runs slightly
  ahead of the uncut one, and the spike is the gap between the two while both are rising.
- Band widths (from the figure; end values from neuron_q3.md / recompute_k.md): accuracy and effective rank end at
  nearly the same value in every run; rest share ends at 0.008-0.21 and overlap at the reference checkpoint is
  0.62-0.99. So runs agree on what they compute and on how low-rank W_L becomes, and differ in how purely
  Fourier the final solution is.
- Caveat on that: the three wide measures all depend on the key-frequency set (K = 3 or 4, read at the end of
  training); accuracy and effective rank do not. Part of the extra spread may come from that definition.

## Card (Fig4alt): cut_train_km.png (share of base runs not yet grokked; cut vs restart)
- Rhea: cutting earlier (0.5) also speeds things up; 0.8 should show the larger effect; does the benefit start even
  earlier, i.e. does it grow continuously with the start time?
- Supported: at 0.5 t_gen the W_U cuts beat the restart in 5/6 and 6/6 base runs, W_out in 4/6 (cut_train.md).
  Share of remaining time saved (median): 0.18-0.24 from 0.5, 0.32-0.53 from 0.8 (pipeline.md v8 entry).
- Unknown: the shape between and before those two points. Only two start times were run, so "continuous" cannot be
  read off. Nothing earlier than 0.5 exists.
- Hypothesis for the planned extension (to be written as a rule before running): the benefit of a cut appears once
  the circuit starts entering W_L's top directions. Overlap starts rising at a median 0.39 t_gen and effective rank
  at 0.33 (transition_windows.md), so cuts at ~0.1-0.25 t_gen should give little or no speedup.
- Also visible (corrected after Rhea pointed out the black curve ends ON the dotted line): the restart finishes
  sooner than the original run in 5 of 6 base runs at each start (0.84-0.88 of the remaining time from 0.5,
  0.77-0.93 from 0.8) and at the same time in the sixth (1.00). At 0.5 the cut curves rejoin the restart at the slow end.

## Card (Fig5): transition_windows.png
- Rhea: the curves are unstable at the top; odd that they all meet after the dotted line; purple reaches the line
  first, then orange. Also asked what the effective-rank curve means, and for time on the x axis in every figure.
- "All meet at the top" is built in: 100% is defined as each measure's own end-of-training value.
- Instability near 100%: overlap and circuit share overshoot and wobble after the grok (their bars carry the arrows).
- Order of starts (10% line), medians over 12 runs: effective rank 0.33, overlap 0.39, circuit share 0.44,
  rest share 0.58, accuracy 0.91 (transition_windows.md). Purple is first; orange is the last internal measure.
- Time-on-x versions: rule 16 = cut_train_km.png; rule 15 = rule15_over_time.png (src/rule15_time_fig.py, new).
  From that figure: the rank-2K cut lowers rest share only between about 0.55 and 1.0 of the grok step; the median
  gap peaks at 0.09 near 0.74; before ~0.5 the cut slightly RAISES rest share (median -0.008 at 0.3).

## Summary of Rhea's readings so far (cards 1-3, Fig2, Fig4alt, Fig5)
Held: plateau = symmetry, so score on clean pairs; seed 1 is furthest through cleanup; cutting at 0.5 also helps,
less than at 0.8; runs agree in accuracy and effective rank but not in the circuit measures; the cut's gain is a
short spike before the grok. Corrected: clean pairs are not "more delayed" (same grok step); wd3_s2 is the latest
cleanup, not the best run; gap vs speed has no pattern; "cuts help cleanup" is not shown (norm confound); the
restart curve ends on the dotted line. Open, from her questions: data without the symmetry; earlier cut starts
and other matrices; whether the benefit of a cut grows continuously with start time; init vs split seed.
