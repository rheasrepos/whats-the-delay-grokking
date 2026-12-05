# Does a rank cut do grokking's cleanup?

Science of Deep Learning (Prof. Pratyusha Sharma) course project, Fall 2026. Rhea Madhogarhia.
Updated Dec 2 (factual update by Claude from `notes/pipeline.md`; the Nov 17 version is `notes/archive/README_nov17.md`,
the original proposal README is `notes/archive/README_proposal_oct21.md`).

## Question
Grokking on modular addition ends with a cleanup phase in which weight decay removes memorization (Nanda et al. 2023).
LASER (Sharma et al. 2024) shows that cutting a weight matrix to low rank, with no retraining, can improve a trained
model. Can a rank cut do the cleanup? The project then follows what the answer pointed to: the token embedding.

## Results (every number has a source file; verdict table in `notes/project_status.md`)
**Part 1: rank cuts are not cleanup.**
- Cuts of W_out, W_U and W_L chosen on validation pairs gain >= 5 points before the natural grok in 11-12 of 12 runs,
  but only late (0.04-0.42 of t_gen before it), and no cut reaches 0.95 accuracy more than one checkpoint before the
  uncut model (rules 1-2, `notes/v_part1_gaps.md`, pipeline.md Nov 17); attention cuts never do (rule 10). The best rank
  is above 2K in 12 of 12 runs
  (`notes/recompute_k.md`); the cut is not selective, 0 of 12 runs reach the rule-15 halfway mark (`notes/neuron_q3.md`).
- Training continued from a cut checkpoint groks sooner than a no-cut restart in 5 of 6 cells (rule 16), beyond what norm
  explains, but a random subspace of the same rank and norm does as well (rule 18, `notes/v14_norm_control.md`); rescaling
  the cut back to the original norm keeps the speedup (rule 53, `notes/v53_rule53_rescale.md`).
- The directions beyond 2K are mostly diffuse, not Fourier modes at other frequencies (rule 54); an SVD cut and a
  key-frequency restriction of W_U make different predictions (rule 52); weight decay on W_U and W_out alone does not
  grok within 40k steps (rule 50).

**Part 2: the embedding.**
- Projecting the token embedding W_E onto a Fourier basis mid-plateau ends the plateau: with W_E's own top frequencies the
  grok comes 130-610 steps after the edit at 0.25 / 0.5 / 0.8 of the plateau, while the uncut run needs 650-21,150
  (rule 32, `notes/v32_rule32.md`).
- Wrong Fourier frequencies also work (170-960 steps, 54/54 runs; own frequencies a median 1.55x faster; rule 46). A random
  subspace of the same size and norm is slower than the wrong-frequency projection in 6, 6 and 4 of 6 base runs at the three starts (rule 47a); shares of the restart's
  time are in `notes/robust55.md`. An SVD (LASER) cut of W_E is slower than the random projection (rule 20 and addendum).
- The finished circuit uses the frequencies the edit kept when the edit is early; at 0.8 about half of the original
  frequencies return (rule 47b, `notes/freq47.md`).
- A trigger and size rule fixed in advance on seeds 0-2 transfer unchanged to new seeds, p = 97, 2 layers, widths 256 and
  512, and composite moduli 111 and 115 (rules 22, 27, 44, 49); they fail the pass mark at 15-20% training data (rule 38).
- Not explained by sharpness (rule 42) or weight norm (rules 30, 53). Solutions with different key frequencies are joined
  by a low-loss curve although the straight line between them has a barrier (rules 43, 51).

**Limits.** One task family (modular arithmetic), 1-2 layers, edits at weight decay 1 and 3 only. The Fourier basis must
be supplied: selectors trained on the training data did not find it (rule 23). Pythia-160m could not do the addition
task, so transfer to language models is untested (rule 45). Many rules reuse the same six base runs; the fresh-seed rules
are 22, 32, 43, 44, 46, 47, 49. From-scratch runs are not bit-reproducible across batches (pipeline.md, Dec 2), so all
comparisons are between continuations of the same saved checkpoint.

## Setup
Nanda et al.'s modular addition: p = 113 (and 97, 111, 115), 30% of pairs for training, 1-layer transformer (d_model 128,
4 heads, 512 MLP units, ReLU, no LayerNorm), full-batch AdamW, lr 1e-3, weight decay 0.3 / 1 / 3. Differences from Nanda:
PyTorch default init, trainable MLP biases, float32 loss (checked in v9 with `train.py --nanda_init`). Results are scored
on "clean" test pairs, whose swap (b, a) is not in training. T = steps from an edit to the first evaluation with clean
accuracy >= 0.95 (a "stays above 0.95" check is in `notes/robust55.md`).

## The record
`notes/pipeline.md` is the dated record: every rule (1-55) was written there before the run it governs, with Rhea's
decisions, and every result, correction and dropped item is logged. EXPLORATORY / POST HOC labels mark anything defined
after results were seen. `notes/review_nov27.md` and the Nov 27 entry hold an independent review's corrections;
`notes/lit_novelty_nov27.md` is a novelty check (citations there are not all verified).

## Layout
    src/train.py              training; --init_from / --cut (all edits: SVD, Fourier, random, wrong-frequency, rescaled ...)
    src/laser.py, key_check.py, neuron_q3.py, recompute_k.py     Part 1 analyses
    src/cut_train_plan.py, recipe_plan.py, const_plan.py, wrongfreq_plan.py, rand47_plan.py   build the continuation runs
    src/v*_summary.py         one summary per rule -> notes/v*_rule*.md
    src/sharpness.py, mode_conn.py, bezier51.py, jlens48.py, svdirs54.py, agree52.py, freq47.py   analyses on checkpoints
    src/robust55.py, keys55.py, posthoc_checks.py    post hoc checks;  src/figs_report.py  report figures
    run_v*.sh                 launch scripts, in order (each resumable)
    tools/runviz/, runviz.json, runviz.html          the run visualizer (self-contained page)
    notes/                    results and the record;  figures/  figures;  blog/  final report (ICLR Blog Track format)
    runs/, logs/              checkpoints, metrics and logs (not in git);  scripts/old/  superseded code versions

## Reproduce
    python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-lock.txt
    python src/train.py --group zp --p 113 --train_frac 0.3 --wd 1 --steps 40000 --seed 3 --eval_every 100 --save_ckpts all --stop_after_grok 2000 --no_trajectories --name zp113_f03_tf_s3
    python src/const_plan.py      # prints the rule-32 continuation commands (run_v32.sh runs them)
    python src/v32_summary.py     # -> notes/v32_rule32.md

## AI use
Experimental decisions, predictions and pass marks are Rhea's (recorded per rule in `notes/pipeline.md`). Claude (Anthropic)
wrote code, rule wording, summaries and reviews; its errors and corrections are logged in the same file.

## Relationship to the Honors ML project (disclosed in both reports)
The training script started as a fork of the Honors ML (Kamath) scaffold on Oct 21 and does not import from it. No code or
runs are shared after that. That project studies a defect measure; this one studies rank cuts and embedding edits.

## Deadlines
Dec 14-15: presentations. Dec 15, 5pm: final report (ICLR Blog Track format) and code.
