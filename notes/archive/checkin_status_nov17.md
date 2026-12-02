# Project status (updated Nov 17 by Claude from notes/pipeline.md; replaces the Nov 15 collation in notes/archive/)

Mid-point check-in submitted Nov 16 (Google Doc "Mid-point check-in outline: LASER rank cuts and grokking").

## Pre-registered verdicts
| question | rule | verdict | source |
|---|---|---|---|
| Does a cut unlock generalization early? | 1-2 | No: same checkpoint as uncut in 10/12 runs, one checkpoint early in 2 | pipeline.md Nov 17 check |
| Is the best rank 2K? | 14 | No, higher: best k 8-24 vs 2K = 6-8, above 2K in 11/11 runs | notes/recompute_k.md |
| Does the cut do what cleanup does? | 15 | No: halfway mark reached in 0/12 runs (covers -10% to 36%) | notes/neuron_q3.md |
| Does a cut speed up later training? | 16 | 5 of 6 cells pass (not W_out at 0.5) | notes/cut_train.md |
| Is that speedup just weight norm? | 18 | No, but not the top directions either: P1 6/6, P2 0/6, N1 0/6 at 0.8 ("beyond norm, but a random subspace of the same rank and norm does as well") | notes/v14_norm_control.md |
| Barrier at 2K | v13 | No geometric shortcut in 7 of 8 cells | notes/interp_2K.md |

## Exploratory (not rule verdicts)
- Open search on saved checkpoints, explore runs only: notes/open_search_explore.md, notes/open_search_spikes_explore.md.
  Post-hoc read: Fourier concentration of W_E and W_U and effective rank of W_U change fastest at the grok in 6/6 runs.
  Hold-out runs (wd 0.3, wd 3) stay blind until notes/open_search_rule.md is written.
- Mirage checks, transition windows, training accuracy after the cut, Nanda-matched runs: see pipeline.md Nov 13-17.

## Figures (current)
- Per-run: figures/<run>_laser_2K.png (src/laser_run_fig.py, Nov 17). Old k* versions in figures/archive_stale/.
- Check-in figures: ~/Desktop/checkin_figures/.

## Queue (each experiment needs a rule written by Rhea first)
1. Hold-out check of the open-search pattern (needs notes/open_search_rule.md).
2. Night 2: cut-then-train at earlier starts, all matrices, random-subspace cuts at several ranks.
3. Night 3: seeds 3-5, more weight-decay values, cut-then-train at wd 0.3.
4. Night 4: init seed vs split seed (needs --split_seed in train.py).
5. Night 5: width sweep, Mac/Colab size (amend rule 17 first).
Analysis only: key-frequency projection vs top-2K cut; "rest share" validity and other paths; scale-free unlock check.
Housekeeping still open: sensitivity.py version decision; git init (Rhea runs it).
