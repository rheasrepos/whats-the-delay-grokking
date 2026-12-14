---
layout: distill
# TODO (Rhea): rewrite the title and description around getting to generalization sooner (Dec 14 feedback); LASER is now an appendix. The file name and bibliography name must match the PR slug 2026-12-15-rm7722-rank-cuts-grokking.
title: Does a Rank Cut Do Grokking's Cleanup?
description: Grokking ends with a cleanup phase in which weight decay removes memorization. We test whether a low-rank cut of the output matrices can do that cleanup directly in a small transformer trained on modular addition. The cut does not remove memorization the way training does, but training that continues from a cut checkpoint generalizes sooner.
date: 2026-04-27
future: true
htmlwidgets: true

# Anonymize for review. Real names go in only for the camera-ready version.
authors:
  - name: Anonymous

# authors:
#   - name: [NAME]
#     url: "[URL]"
#     affiliations:
#       name: [AFFILIATION]

# must be the exact same name as the post
bibliography: 2026-04-27-rank-cuts-grokking.bib

# Each name must match its section heading exactly, or the links break.
toc:
  - name: Introduction
    subsections:
      - name: A picture of the plateau
  - name: Background
    subsections:
      - name: Grokking and the cleanup phase
      - name: The Fourier circuit
  - name: Setup
  - name: Where is the delay?
  - name: Editing the embedding ends the plateau
    subsections:
      - name: The edit and its controls
      - name: Time to grok after the edit
      - name: Which frequencies the circuit ends with
  - name: Is the embedding's key part needed?
    subsections:
      - name: Holding or zeroing it during training
      - name: Removing it from the trained model
  - name: A recipe without hindsight, and where it transfers
  - name: What it is not
  - name: Related work
  - name: Limitations
  - name: Future work
  - name: Conclusion
  - name: AI-use statement
  - name: Appendix
    subsections:
      - name: LASER rank cuts
      - name: Early signals that need no hindsight
      - name: Rules and decision log
---

<!-- TEMPLATE NOTES (delete before submitting)
  Citations:  <d-cite key="nanda2023progress"></d-cite>
  Footnotes:  <d-footnote>text</d-footnote>
  Math:       $$ ... $$ for both inline and display (display = on its own line with blank lines around it)
  Figures:    {% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/NAME.png" class="img-fluid" %}
  Only four things may change in the pull request: this file, its .bib, and its img/ and html/ folders.
  Every [TODO] below is a placeholder (structure rebuilt Dec 9 from notes/blog_outline.md; previous version notes/archive/blog_post_pre_dec9.md).
  Numbers come from notes/*.md. Interactive figures: assets/html/ (scripts/blog_widgets.py).
-->

## Introduction

[TODO: 2-3 paragraphs. The question, why it matters, and the answer in one sentence each. Outline: notes/blog_outline.md sections 0 and 1.]

- Question (reframed Dec 14 after Prof. Sharma's feedback): a small transformer memorizes modular addition in about 3% of the time it takes to generalize, then sits on a long plateau <d-cite key="power2022grokking"></d-cite><d-cite key="nanda2023progress"></d-cite>. How can we get it to generalization sooner, and what is the plateau spent on?
- [TODO: one sentence: I started with LASER rank cuts <d-cite key="sharma2024truth"></d-cite>; they do not do the cleanup and their speedup is generic (Appendix: LASER rank cuts).]
- Answer: [TODO]

[TODO: headline results table, 5-6 rows (TA feedback, outline section 0). Numbers: notes/project_status.md.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/report_actII.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Any Fourier basis vs a random subspace vs no edit. Source: src/figs_report.py.]
</div>

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/report_transfer.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. The recipe in the transfer settings.]
</div>

### A picture of the plateau

[TODO: 1 paragraph. One run (base seed 3), POST HOC and descriptive: say so. Facts: notes/pathviews.md. The plane holds 91% of the path's variance; points are projections. Do not present as evidence on its own.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/pathplane_contour.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Left: training loss. Right: clean test accuracy, same plane and path. One slice, not the whole landscape.]
</div>

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/clean_loss_heatmap.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Per-pair loss for training pairs (top) and clean test pairs (bottom), every checkpoint.]
</div>

[TODO: one sentence linking to the rotatable version.] [Interactive 3-D version]({{ 'assets/html/2026-04-27-rank-cuts-grokking/pathplane3d.html' | relative_url }})

## Background

### Grokking and the cleanup phase

[TODO: grokking <d-cite key="power2022grokking"></d-cite>; memorization, circuit formation, cleanup <d-cite key="nanda2023progress"></d-cite>.]

<div class="l-page">
  <iframe src="{{ 'assets/html/2026-04-27-rank-cuts-grokking/answertable.html' | relative_url }}" frameborder="0" scrolling="auto" height="860px" width="100%"></iframe>
</div>
<div class="caption">
  [TODO: caption for the interactive figure.]
</div>

### The Fourier circuit

[TODO: the algorithm the trained network uses <d-cite key="nanda2023progress"></d-cite>; key frequencies. Math to state: outline section 6c, last bullets.]

$$
\cos\big(w(a+b)\big) = \cos(wa)\cos(wb) - \sin(wa)\sin(wb), \qquad w = \frac{2\pi k}{p}
$$

## Setup

[TODO: task, model, training, base runs, clean test split, definition of T (steps from an edit to the first evaluation with clean accuracy >= 0.95), pre-registration. Outline section 2; README "Setup". Check against the original setup: notes/v9_nanda_match.md, notes/v10_cut_train.md.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/summary_fig1_training.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Training curves of the base runs.]
</div>

## Where is the delay?

[TODO: 1-2 paragraphs. Open search: about 48 measures at every checkpoint, held-out test written before it ran (pass = 4 of 6 runs spiking within 2 checkpoints of the grok). Pass: Fourier concentration of W_E 6/6 and of W_U 6/6, effective rank of W_L 4/6; weight size, weight-decay term, gradient norm, biases 0/6. Recorded reading: description, not mechanism. This motivates editing W_E. Sources: notes/pipeline.md Nov 17; figure presentation_figures/s06_to_WE_edit_open_search_CODE_NAMES.png (copy into the post's img folder if used).]

## Editing the embedding ends the plateau

[TODO: 1-2 sentences introducing this part, following from "Where is the delay?": if the plateau is the time W_E takes to get Fourier structure, handing it that structure should end the plateau. State the edit precisely: W_E's token rows projected onto their own top-K Fourier frequencies; all other weights unchanged. Outline section 4.]

### The edit and its controls

[TODO: own frequencies vs wrong frequencies vs a random subspace of the same size and norm vs no edit. Sources: notes/v32_rule32.md, notes/v46_rule46_wrongfreq.md, notes/v47_rule47a_rand.md.]

<div class="l-page">
  <iframe src="{{ 'assets/html/2026-04-27-rank-cuts-grokking/wefourier.html' | relative_url }}" frameborder="0" scrolling="auto" height="1100px" width="100%"></iframe>
</div>
<div class="caption">
  [TODO: caption for the interactive figure.]
</div>

### Time to grok after the edit

[TODO: T after the edit at 0.25 / 0.5 / 0.8 vs the restart's T. Source: notes/v32_rule32.md.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/two_timescale.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. T after the edit vs T of the restart, by start.]
</div>

### Which frequencies the circuit ends with

[TODO: final keys inside the kept set at 0.25 / 0.5 / 0.8; partial projection; selectors trained on data did not find the basis. Sources: notes/freq47.md; outline section 4, last three bullets.]

## Is the embedding's key part needed?

[TODO: 1-2 sentences. Key part = W_E's component on cos/sin of the frequencies the base run ends with (chosen with hindsight). Descriptive and post hoc: say so. README "Part 3".]

### Holding or zeroing it during training

[TODO: held from 0.25; zeroed from 0.25; zeroed from 0.8; random part of the same size as the control; which frequencies the zeroed runs end with. Sources: notes/v57_rule57E.md, notes/v57z_rule57F.md, notes/v57z8_zero80.md, notes/v57r_rand_draws.md. Rhea's pre-stated readings: notes/pipeline.md, Dec 4 night.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/holdzero.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. T per base run: no edit, key part held, random part held, key part zeroed, random part zeroed; left 0.25 start, right 0.8 start.]
</div>

### Removing it from the trained model

[TODO: no training. Sources: notes/ablate57.md, notes/ablate57r.md, notes/ablate57n.md.]

| Change to W_E in the trained model | Clean accuracy across the 6 base runs |
|---|---|
| Key part zeroed (removes 62-76% of W_E's squared norm) | 0.03 to 0.08 |
| Random directions removing the same norm (3 draws) | 0.02 to 0.06 |
| Top-2K SVD directions | 0.02 to 0.08 |
| Shrunk to the same norm, direction kept | 0.98 to 1.00 in 4 runs; 0.51 and 0.19 in 2 |
| Random part of the same dimension (removes 2-7%) | 0.87 to 1.00 |

<div class="caption">
  [TODO: caption. Numbers copied from the three notes files above; check before submitting.]
</div>

## A recipe without hindsight, and where it transfers

[TODO: trigger and K fixed on seeds 0-2, applied unchanged to new seeds, p = 97, 2 layers, widths 256 and 512, n = 111 and 115; where it fails (15-20% data; multiplication). Outline section 5. Say that the random control in these settings is one shared draw; per-base draws were not run.]

<div class="l-page">
  <iframe src="{{ 'assets/html/2026-04-27-rank-cuts-grokking/transfer.html' | relative_url }}" frameborder="0" scrolling="auto" height="560px" width="100%"></iframe>
</div>
<div class="caption">
  [TODO: caption for the interactive figure.]
</div>

## What it is not

[TODO: sharpness; straight-line barriers vs curved low-loss paths <d-cite key="frankle2020linear"></d-cite>; freezing W_E or W_U; re-initialising everything but the edited W_E. Outline section 6.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/bezier51.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Straight-line and curved-path barriers between solutions.]
</div>

## Related work

[TODO: outline section 8, plus <d-cite key="xu2025groktransfer"></d-cite>. Use the verified wordings in notes/citations_dec2.md; do not cite from memory.]

## Limitations

[TODO: outline section 7, plus (Dec 7-9, README "Limits"): continuations are not bit-reproducible (replays moved T by 0, 50, 20 and 210 steps); 3 of 41 cited counts survive the Holm-corrected sign test (notes/signtests.md); the per-base random draws for the transfer settings were not run; the path views are one run and post hoc.]

## Future work

[TODO: Rhea writes this section from the notes below and outline section 7b.]
<!-- FUTURE WORK NOTES (Dec 7; Rhea's list, pasted as she gave it; working notes, not post text).
Before publishing: the review version is anonymous, so the Honors ML project can be mentioned only without
identifying it, or left out until camera-ready; any mention needs the disclosure line used in both READMEs.
Candidate citations (verified Dec 7): hoogland2024stagewise (developmental interpretability, LLC stages),
hu2025unlearning (relearning brings back unlearned knowledge).

* Timing an intervention to test a stage. Dev interp mostly detects stages by observation. Your SDL edits at 0.25, 0.5 and 0.8 of the plateau ask whether the time of an intervention changes its effect. Your data: T after the edit stays at 130–610 steps whenever you edit, while the restart's T shrinks steadily (rule 32's secondary result, 6 of 6). Whether that means the plateau isn't a series of required stages for this mechanism is your interpretation.
* Validating a signal by intervening. Honors has a signal (the defect leads in transformers). SDL has interventions. The dev-interp move is: does an intervention that ends the plateau also move the signal right away? That would test whether the signal tracks the mechanism or just correlates with time. It's a future-work idea, not something to run now.
* Structure coming back. SDL rule 47b (about half the frequencies return after the 0.8 edit) and the Honors un-grokking runs both show that removed structure can return. That's a dev-interp point about how stable stages are, and it links to the unlearning literature from before.
* Signals that need no hindsight. SDL has a section on early signals that don't need hindsight, and the Honors defect is computed online from outputs only. Detecting a stage without hindsight is an open problem dev interp cares about.
-->

## Conclusion

[TODO: 1 paragraph.]

## AI-use statement

[TODO: outline section 7c; README "AI use".]

## Appendix

### LASER rank cuts

[TODO (Dec 14, Prof. Sharma's feedback): keep this short; the main story is getting to generalization sooner. Where I started: can a LASER rank cut do grokking's cleanup? Answer: no (rest share moved halfway in 0 of 12 runs), and the speedup when training continues matches a random subspace of the same rank.]

[TODO: what a rank-k cut is; which matrices we cut.]

$$
W^{(k)} = \sum_{i=1}^{k} s_i \, u_i v_i^\top
$$

[TODO: 1-2 sentences introducing this part. Outline section 3.]

#### Does a cut unlock generalization early?

[TODO: validation-selected cuts gain >= 5 points before the grok but late; no cut reaches 0.95 early; attention cuts never. Sources: notes/v_part1_gaps.md; notes/project_status.md (Dec 3 correction).]

<div class="l-page">
  <iframe src="{{ 'assets/html/2026-04-27-rank-cuts-grokking/rankcut.html' | relative_url }}" frameborder="0" scrolling="auto" height="620px" width="100%"></iframe>
</div>
<div class="caption">
  [TODO: caption for the interactive figure.]
</div>

#### What does a cut remove?

[TODO: neuron-level rest share; the cut moves it less than halfway in 0 of 12 runs. Source: notes/neuron_q3.md.]

$$
s = \frac{\lVert L_{\text{rest}} \rVert^2}{\lVert L_{\text{key}} \rVert^2 + \lVert L_{\text{rest}} \rVert^2}
$$

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/checkin_rule15.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Rest share at 0.8 of the grok step: uncut, after the rank-2K cut, end of training; dashed = halfway mark.]
</div>

#### Does a cut speed up the training that follows?

[TODO: cut-then-train against the restart; the norm control and the random-subspace control; rescaling to the original norm. Sources: notes/cut_train.md, notes/v14_norm_control.md, notes/v53_rule53_rescale.md.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/cut_train_km.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Cut-then-train vs restart.]
</div>

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/checkin_rule16.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Cut-then-train with the random-subspace control.]
</div>


### Early signals that need no hindsight

[TODO: effective rank of W_L <d-cite key="roy2007effective"></d-cite>, the circuit-versus-rest norm signal, lead against grok time across weight decay.]

$$
\operatorname{erank}(W) = \exp\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \frac{s_i}{\sum_j s_j}
$$

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/aligned_average.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Measures aligned to the grok step.]
</div>

### Rules and decision log

[TODO: point to notes/pipeline.md (every rule written before its run) and notes/project_status.md (verdict table).]

