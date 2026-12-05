---
layout: distill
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
  - name: Background
    subsections:
      - name: Grokking and the cleanup phase
      - name: LASER rank cuts
  - name: Setup
  - name: Experiments
    subsections:
      - name: Does a cut unlock generalization early?
      - name: What does a cut remove?
      - name: Does a cut speed up the training that follows?
      - name: Which early signal needs no hindsight?
      - name: Robustness
  - name: Limitations
  - name: Conclusion
---

<!-- TEMPLATE NOTES (delete before submitting)
  Citations:  <d-cite key="nanda2023progress"></d-cite>
  Footnotes:  <d-footnote>text</d-footnote>
  Math:       $$ ... $$ for both inline and display (display = on its own line with blank lines around it)
  Figures:    {% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/NAME.png" class="img-fluid" %}
  Only four things may change in the pull request: this file, its .bib, and its img/ and html/ folders.
  Every [TODO] below is a placeholder. Numbers come from notes/*.md; rules 15 and 16 are in notes/pipeline.md.
-->

## Introduction

[TODO: 2-3 paragraphs. The question, why it matters, and the answer in one sentence each.]

- Question: grokking's last phase is a cleanup of memorization <d-cite key="nanda2023progress"></d-cite>. LASER shows that cutting the rank of a weight matrix can improve a trained model without retraining <d-cite key="sharma2024truth"></d-cite>. Can a rank cut do the cleanup?
- Answer: [TODO]

## Background

### Grokking and the cleanup phase

[TODO: grokking <d-cite key="power2022grokking"></d-cite>; memorization, circuit formation, cleanup, and the Fourier circuit <d-cite key="nanda2023progress"></d-cite>.]

### LASER rank cuts

[TODO: what a rank-k cut is; which matrices we cut.]

$$
W^{(k)} = \sum_{i=1}^{k} s_i \, u_i v_i^\top
$$

## Setup

[TODO: task, model, training, the nine base runs (plus p = 97), clean test split, reference checkpoint, pre-registered rules.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/summary_fig1_training.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption.]
</div>

## Experiments

### Does a cut unlock generalization early?

[TODO: Q1. Source: notes/v6_results.md and the laser results.]
<!-- NOTE (Dec 3, Claude): rules 1-2 verdict corrected; see notes/project_status.md (Dec 3 correction) and notes/v_part1_gaps.md. -->

[TODO: figure. The Nov 9 unlock figure was archived (rank was chosen on test labels). The red panel of aligned_average.png shows the validation-selected W_U gain.]
<div class="caption">
  [TODO: caption.]
</div>

### What does a cut remove?

[TODO: rule 15, neuron-level rest share. Source: notes/neuron_q3.md.]

$$
s = \frac{\lVert L_{\text{rest}} \rVert^2}{\lVert L_{\text{key}} \rVert^2 + \lVert L_{\text{rest}} \rVert^2}
$$

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/checkin_rule15.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption. Rest share at 0.8 of the grok step: uncut, after the rank-2K cut, end of training; dashed = halfway mark.]
</div>

### Does a cut speed up the training that follows?

[TODO: rule 16, cut-then-train against the restart control. Source: notes/cut_train.md.]

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/cut_train_km.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption.]
</div>

### Which early signal needs no hindsight?

[TODO: effective rank of W_L <d-cite key="roy2007effective"></d-cite>, the circuit-versus-rest norm signal, lead against grok time across weight decay.]

$$
\operatorname{erank}(W) = \exp\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \frac{s_i}{\sum_j s_j}
$$

{% include figure.liquid path="assets/img/2026-04-27-rank-cuts-grokking/aligned_average.png" class="img-fluid" %}
<div class="caption">
  [TODO: caption.]
</div>

### Robustness

[TODO: exploratory checks, outside the pre-registered rules. Nanda-matched setup (notes/v9_nanda_match.md, notes/v10_cut_train.md); no shared basin <d-cite key="frankle2020linear"></d-cite>.]
<!-- STALE (Dec 3, Claude): "no shared basin" predates rule 51. Straight-line barriers only; every pair is joined by a low-loss curve (bezier51.md). -->

## Limitations

[TODO: seeds per setting, one continuation per cell, 100-step evaluation grid, run-to-run drift on MPS, rank 2K uses the reference checkpoint.]
<!-- STALE (Dec 3, Claude): later rules use 10-step evaluation, not only the 100-step grid. -->

## Conclusion

[TODO: 1 paragraph.]
