# Status for the Nov 16 mid-point check-in (collated Nov 15 by Claude)

Collated from existing notes only. No run, script or figure was regenerated, and no result is interpreted here.
Each line points to the file the number comes from.

## Pre-registered verdicts (rules in notes/pipeline.md)
| question | rule | verdict as recorded | source |
|---|---|---|---|
| Does a cut unlock generalization before the grok? | 1-2 | No cut reaches 95% clean accuracy early; validation-selected W_U cut gains +6.9 to +22.5 points pre-grok in 12/12 runs | pipeline.md "v7 plan" (v6 outcome line), notes/v6_results.md |
| Is the best rank 2K? | 14 | Best k at the pre-grok peak is 8-24 vs predicted 2K = 6-8, above 2K in every run (10 runs) | notes/recompute_k.md |
| Does the cut remove what cleanup removes? | 15 | Rest share at least halfway to the reference in 0 of 12 runs (0.8 t_gen, rank 2K) | notes/neuron_q3.md |
| Does a cut speed up the training that follows? | 16 | Passes in 5 of 6 (start, cut) cells; fails for W_out at 0.5 t_gen (4/6) | notes/cut_train.md |
| Early signal without hindsight | 3, 7 | Online effective-rank onset reported beside the t_gen-based one | logs/spectra_v11.log, figures/spectra_all.png |

## Exploratory, outside rules 1-16
- Nanda-matched init (v9): groks sooner; rule-15 test 0/3. notes/v9_nanda_match.md
- Cut-then-train on Nanda-matched runs (v10): 5/6 cells pass the 3/3 analogue; fails for W_out at 0.8 t_gen (2/3). notes/v10_cut_train.md
- Cut mechanism: notes/cut_mechanism.md (key set from the reference checkpoint, so not hindsight-free)

## TA feedback of Oct 30 (Feedback_08_Rhea_Madhogarhia.docx) against what exists
| suggestion | where it was addressed |
|---|---|
| Confirm the shared setup with the instructor | README "Relationship to the Honors ML project"; not verifiable from this folder |
| Keep the no-hindsight progress measure as a core contribution | pipeline.md Nov 10 audit and rule 7 |
| Plot singular-value spectra of W_L and W_out across training | src/spectra.py, figures/*_spectra.png, spectra_all.png |
| Sweep k instead of fixing 10; compare best k to 2K | rule 11 fine grid (k = 4-24), notes/recompute_k.md |
| Cut MLP-input, embedding and attention matrices | rule 10, notes/v6_results.md, notes/fixed_points.md |
| Vary weight decay | wd 0.3, 1, 3 runs, 3 seeds each |

## Open threads I could not close without rerunning or writing for you
1. notes/recompute_k.md still excludes zp113_f03_wd0.3_s2 (pre-v11). Needs `python src/recompute_k.py`.
2. notes/cut_mechanism.md says "Runs: 11"; v6_results.md, fixed_points.md, sensitivity.md carry the 80k-run wd0.3_s2 numbers.
3. Blog draft: every section is still a [TODO]; fig3 predates rule 15; the cut-then-train section needs a new figure.
4. Deferred to Dec 15 by your own rules: composite-modulus control (rule 8), per-matrix weight decay, Bezier path, re-initialise + rank constraint.
5. Not found in this folder: the check-in document itself. pipeline.md (Nov 10) mentions a "check-in draft"; it is not here.
6. Housekeeping only you can do: pilot.sh is empty, paper/ is empty, _to_delete/train_pre_v8.py.bak is waiting for deletion, the folder is not a git repo.
