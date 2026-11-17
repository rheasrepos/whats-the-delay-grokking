# Does a rank cut do grokking's cleanup?

Science of Deep Learning (Prof. Pratyusha Sharma) course project, Fall 2026. Rhea Madhogarhia.
The original Oct 21 proposal README (scaling of the group-rule defect) is kept in `notes/archive/README_proposal_oct21.md`;
the project's question changed after the proposal feedback.

## Question
Grokking on modular addition ends with a cleanup phase in which weight decay removes memorization
(Nanda et al. 2023). LASER (Sharma et al. 2024) shows that cutting a weight matrix to low rank, with no retraining,
can improve a trained model. Can a rank cut do the cleanup?

## Answer so far (details and sources in `notes/checkin_status.md`)
- No cut unlocks generalization before the natural grok (rules 1-2).
- The best rank is above the predicted 2K in 11 of 11 runs (correction 14, `notes/recompute_k.md`).
- The cut does not do what cleanup does: 0 of 12 runs reach the rule-15 halfway mark (`notes/neuron_q3.md`).
- Training continued from a cut checkpoint groks sooner than a no-cut restart in 5 of 6 cells (rule 16, `notes/cut_train.md`).
- A cut start is not closer to where training ends: its barrier is the same or higher in 7 of 8 cells (`notes/interp_2K.md`).

## Setup
Nanda et al.'s modular addition: p = 113 (and 97), 30% of pairs for training, 1-layer transformer
(d_model 128, 4 heads, 512 MLP units, ReLU, no LayerNorm), full-batch AdamW, lr 1e-3, weight decay 0.3 / 1 / 3,
three seeds each: 12 base runs. Differences from Nanda: PyTorch default init, trainable MLP biases, float32 loss
(checked in v9 with `train.py --nanda_init`). Results are scored on "clean" test pairs, whose swap (b, a) is not in training.

## The record
`notes/pipeline.md` is the dated record: every analysis rule (1-17) was written there before the run it governs,
and every correction is logged. Anything labelled EXPLORATORY was defined after results were seen.

## Layout
    src/train.py            training; --init_from / --cut for cut-then-train; --nanda_init
    src/laser.py            rank cuts on every checkpoint (all matrices, rank grids, validation-selected rank)
    src/interp.py           straight-line paths from (cut) checkpoints to the reference checkpoint
    src/spectra.py          singular values and effective rank over training
    src/key_check.py        key frequencies (neuron level) -> notes/key_check.md
    src/recompute_k.py      everything that depends on K, with the neuron-level K -> notes/recompute_k.md
    src/neuron_q3.py        rule 15: rest share -> notes/neuron_q3.md
    src/cut_train_plan.py, src/ct_summary.py    rule 16: cut-then-train -> notes/cut_train.md
    src/versions.py         guard: stops a script if runs mix laser.py versions
    src/*_fig.py, src/mirage_checks.py, src/interp_summary.py   figures and exploratory summaries
    src/defect.py, src/measures.py   early-pipeline helpers; laser.py still imports four functions from them
    run_v6.sh ... run_v13_interp.sh  the launch scripts, in order; slurm/ = the planned width sweep (rule 17, not run)
    notes/                  results and the record;  figures/  current figures (archive_stale/ = superseded)
    blog/                   final report draft, ICLR Blog Track format
    runs/, runs_archive/    checkpoints and saved analysis outputs (not in git)
    scripts/old/, _to_delete/   retired scripts and files waiting for deletion

## Reproduce
    pip install -r requirements.txt
    python src/train.py --group zp --p 113 --train_frac 0.3 --wd 1 --steps 40000 --seed 0 --name zp113_f03_tf_s0 --no_trajectories
    python src/laser.py runs/zp113_f03_tf_s0 && python src/interp.py runs/zp113_f03_tf_s0 --k 8
    python src/spectra.py runs/zp113_f03_tf_s0 && python src/key_check.py && python src/neuron_q3.py && python src/recompute_k.py

## Relationship to the Honors ML project (disclosed in both reports)
The training script started as a fork of the Honors ML (Kamath) scaffold on Oct 21 and does not import from it.
That project studies a defect measure; this one studies rank cuts. Overlaps (shared setup, width runs) are listed
under rule 17 in `notes/pipeline.md`.

## Deadlines
Nov 16: mid-point check-in. Dec 14-15: presentations. Dec 15, 5pm: final report (ICLR Blog Track format) and code.
