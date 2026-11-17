# How exactly is the group rule learned, and how does that scale?

Science of Deep Learning (Prof. Pratyusha Sharma) course project — Rhea Madhogarhia. Idea approved Oct 21.
Target: conference-level paper (workshop length), Dec deadline.

## Relationship to the Honors ML project (disclosed in both reports)
Honors ML (Kamath) project = *defining* the defect measure, proving the bound, and the defect-penalty intervention,
on a fixed setup (p=59,113; S5). This project is **independent** (own code, own experiments, own paper): it asks
how the exactness of the learned rule *scales*, and compares it against other training-dynamics lenses.
Code started as a fork of the Honors ML scaffold on Oct 21; it does not import from it.

## Question
When a network groks a finite group, it ends up implementing the rule approximately: representations R(g) with
R(g)R(h) ≈ R(g+h). How does the *degree* of approximation — and the moment it snaps into place — depend on
the size of the problem and the size of the model?

## Experiments (sweeps; ≥3 seeds each)
1. **p-sweep** (Z_p, p ∈ {23, 59, 97, 113, 173, 251}): time-to-grok, sharpness of the transition, post-grok
   defect floor. Hypothesis: larger groups are learned more approximately (higher floor), later, and less sharply.
2. **Model-size sweep** (d_model, d_mlp, n_layers; MLP and transformer): does a bigger model grok slower (Liu et al.
   2022 / Varma et al. 2023 would predict yes under fixed weight decay) and reach a lower floor?
3. **Train-fraction × weight-decay grid** at fixed p: the phase diagram, with the defect as the order parameter.
4. **Lens comparison** on the same checkpoints: defect vs Nanda's restricted/excluded loss vs Fourier concentration
   vs spectral dynamics of the weight matrices (Yunis et al. 2024: effective rank / top singular values). Which lens
   moves first, and do they agree on the transition across the sweeps?
5. (stretch) Structural analog: Murty, Sharma, Andreas & Manning 2023 use tree-structuredness as the "rule" for
   hierarchical grokking in Dyck/agreement tasks. Can the same scaling questions be asked there?

## Course deadlines (from Brightspace, posted Oct 5)
- Oct 26, 5pm: 1–2 page proposal PDF (research question; methodology incl. DL methods; evaluation metrics). Register team in spreadsheet.
- Nov 16, 5pm: mid-point check-in (TA feedback)
- Dec 14–15: presentations; Dec 15, 5pm: final report in **ICLR 2026 Blog Track format** + code repo

## Plan
- by Oct 26: proposal submitted
- by Nov 14: pipeline + measures done; p-sweep and model-size sweep run; first figures (for check-in)
- by Nov 30: phase diagram, lens comparison; blog draft (paper/)
- Dec 1–14: polish, related work, figures, talk

## Layout
    src/train.py     training with size knobs; checkpoints to runs/<name>/
    src/measures.py  all lenses on every checkpoint (defect, Fourier concentration, restricted/excluded loss, spectral)
    src/sweeps.py    prints the train commands for each sweep
    src/analyze.py   per-run summary stats, seed aggregation, sweep figures
    src/defect.py    defect definitions (see notes/pipeline.md on why v0 was degenerate)
    notes/pipeline.md  what each piece does, definitions, timing, next steps
    lit/        papers (Nanda 2023; Murty+Sharma 2023; Yunis 2024; Chen, Bruna & Bietti 2025; Sreeram+Sharma)
    notes/      lit notes, derivations, experiment log
    runs/       outputs (gitignored)
    figures/    plots
    paper/      LaTeX draft

## Quickstart
    pip install -r requirements.txt
    python src/train.py --group zp --p 59 --train_frac 0.5 --steps 30000 --stop_after_grok 3000 --name zp59_f05_tf_s0
    python src/measures.py runs/zp59_f05_tf_s0          # -> figures/zp59_f05_tf_s0_lenses.png
    python src/sweeps.py p_sweep --seeds 1 > pilot.sh   # then run the lines, then:
    python src/analyze.py runs/p_sweep_*

## Log
- Oct 21: folder created; scaffold forked; lit moved in from "project research".
- Oct 22: pipeline complete (train / measures / sweeps / analyze); found the Fourier-projected defect is degenerate
  and replaced it with a linear-action defect (notes/pipeline.md); validated all lenses on a p=59 grokking run.
- Nov 15 (note added by Claude): everything above the Log describes the Oct 22 scaling plan. The project since Oct 28 is
  the LASER rank-cut question; the current record is notes/pipeline.md (rules 1-16, v6-v11) and the report draft is
  blog/_posts/2026-04-27-rank-cuts-grokking.md, not paper/ (empty). Status for the Nov 16 check-in: notes/checkin_status.md.
