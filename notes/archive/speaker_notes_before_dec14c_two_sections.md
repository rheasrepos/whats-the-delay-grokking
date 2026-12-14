########## SLIDE 1 p
SLIDE TEXT: Does LASER mimic “cleanup” during grokking? | An interpretability project! How deeply can we understand how a model implements a rule? | one run (seed 3), post hoc
--- NOTES (431 words)
This is one training run of a tiny transformer learning addition mod 113, fit onto the two directions the weights moved most. Dots are equally spaced in time. We see that the network memorizes by step 300 but doesn't generalize until about step 27,700, and most of that time the dots bunch up: the weights barely move. I want you to now thinkback to the laser paper, where we remove the smallest rank of matrices post hoc… I wondered, could a LASER rank cut do what grokking's cleanup does? And potentially mimic or speed up this slow process? 
does a LASER rank cut do what grokking's cleanup does?
 As we know, the phenomen of grokking is this appearance of genearlization of a model onto a test set after a period of no improvement of test accuracy for many training steps. So Those accuracy graph looks like this….. Drawon whiteboard, plateau… but thai training path shows something else. That many of the training steps are dedicated to this slow little drift and turn in training… can we figure out where that slowdown comes from?? ONe idea i had when we were reading the grokking and laser papers in class 

—---------
  - This graph shows what happens if you project a model’s run's training path onto the plane of the two directions the weights moved most, and color the plane by training loss (left) and clean test accuracy (right).
  - Here we see that the plane holds 91% of the path's variance; memorized at step 300, grokked at 27,700.
  - Which means: the dots are equally spaced in time, so bunched dots mean the weights barely moved over those steps; the run is slow here. 




OK BUT REALLYThis graph you’re seeing is the training path of a transformer on the grokking task from nanda et al’s paper, modular addition.


DONT READ: 
Readings
Graph anatomy (path map, one run, seed 3)
- Axes: PC 1 and PC 2 of the training path = the two directions the weights moved most; units = |step 0 - end|.
- Left color: training loss (nats, log scale); teal = low, orange = high; thin contour lines at powers of ten.
- Right color: clean test accuracy; teal = high; lines at 0.5 and 0.95.
- Black line with white dots: the weights over training, one dot per saved checkpoint, equally spaced in time. Labels: step 0, memorized (step 300), plateau, grokked (step 27,700), star = end (step 30,000).
- The color under a dot is not exactly that checkpoint's own loss (the plane is a slice).


########## SLIDE 2 h5a4ca5dda51ec545_0_0
SLIDE TEXT: REVIEW: GROKKING
--- NOTES (801 words)
SO to review. Nanda et al. found the exact circuit a 1-layer transformer uses for addition mod 113, so this task comes with a known answer. LASER replaces one weight matrix with its top-k singular directions after training, no retraining. Both have a kind of cleanup: Nanda's cleanup phase is represented by weight decay removing the memorization after the circuit forms
SO are these two kinds of cleanup the same, do they do similar things, and can one help the other?


______________

Was another idea we read about later in the qwuarter—- 'emergence is a mirage' (Schaeffer et al. 2023) and how grokking relates to it and whether or not LASER could explain something like excluded loss…. 


_____
===== GRAPH-BY-GRAPH SCRIPT =====
* Training curves (seeds 0-2)
  - This graph shows what happens if you just train the model normally on addition mod 113 with 30% of pairs.
  - Here we see that training accuracy reaches 1 by about step 400-500; all-pairs test accuracy sits near 0.27 (commutativity); clean test accuracy stays near 0, then jumps at steps 17,897 / 14,637 / 20,602.
  - Which means: ___ — THERES A BIG PLATEUAU THAT IS NOT MEMOERIZATION AND NOT GENERLAIZAITON SO HOW DO WE SHORTEN IT? IS IT NECESSARY? 
  - Data supports: the standard grokking pattern in this setup; memorizing takes about 3% of the time to grok.
* Circle figure (NOT yet checked against its script)
  - This graph shows what happens if you read the trained embedding W_E on the cos/sin plane of one key frequency (29).
  - Here we see that each number sits at an angle on a circle; a = 10, b = 30 and a + b = 40 are marked.
  - Which means we know our model has the capability toimplement modular adidiotn.. It has learned a matheamtically cobssitnet way to actually solve teh problem. 
  - Data supports: Nanda et al.'s picture: numbers as angles, adding numbers as adding angles. Check the script before showing it.

===== BACKUP: facts for questions (Claude) =====

- Plateau figure: seeds 0-2, p = 113, 30% of pairs. Dashed line = CLEAN grok (fixed Dec 12): steps 17,897 / 14,637 / 20,602 (seed 1 used to show 14,346, the old all-pairs cutoff).
- Orange line sits near 0.27 because of commutativity: held-out pairs whose swap (b, a) was trained are right. Clean pairs (swap also held out) stay near 0 (check-in; noted by He et al. 2026).
- Memorization (train acc >= 0.99) at about step 400-500, grok at 14k-21k: memorizing takes about 3% of the time to grok.
- Borrowed from Nanda et al. 2023: addition mod 113, 30% of pairs, 1-layer transformer (d = 128, 4 heads, 512 MLP neurons), full-batch AdamW, lr 1e-3, weight decay 1, 40,000 steps. Different: init, trainable biases, float32. Exact Nanda setup gives the same pattern (v9_nanda_match.md). Added: weight decay 0.3 and 3, p = 97, clean test split.
- slide_circle: W_E rows of one checkpoint on the cos/sin plane of frequency 29; a = 10, b = 30, a + b = 40 marked. NOT checked against its script.
- LASER (Sharma, Ash & Misra 2023): replace one matrix by its top-k singular directions, no retraining; layer and rank chosen on validation data.



Readings
- Circle: 'the model has learned a mathematically consistent way to solve the problem': PARTLY. The circle shows W_E places numbers at angles for one frequency (as Nanda's algorithm needs). This plane holds only 29% of W_E's squared norm, it is one frequency of one run, and it shows the embedding, not the whole computation. Safer: 'the embedding puts numbers on a circle, the first step of Nanda's algorithm'.
- The angles printed on the circle check out by hand: 10 x 29 mod 113 = 64, 30 x 29 mod 113 = 79, 40 x 29 mod 113 = 30.

Graph anatomy
- Training curves: 3 panels = seeds 0, 1, 2. x = training step (LOG scale); y = accuracy (0-1). Grey = training accuracy; orange = test accuracy on all held-out pairs; neon green = clean test accuracy (swap also held out). Dashed vertical line = the grok (clean accuracy reaches 0.95), labeled with its step.
- Circle: each grey dot = one number a (0-112), its W_E row projected onto the cos/sin directions of frequency 29, scaled to unit radius; angle measured from number 0. Orange arrow = a = 10, blue = b = 30, green = a + b = 40; arcs = their angles. Run zp113_f03_tf_s3, final checkpoint (step 30,000); key frequencies 29, 11, 41, 23.
- Layer keys: bright = used on this slide; hatched = measured; CUT / EDIT = changed; faint = untouched. Matrix colors: W_E orange, W_U teal, W_out blue, W_L green, W_in yellow, neurons purple.


########## SLIDE 3 h5a4ca5dda51ec545_0_11
SLIDE TEXT: METHOD: | Task: a + b mod 113, 30% of pairs in training (Nanda et al. 2023)

1-layer transformer: d_model 128, 4 heads, 512 MLP neurons

Full-batch AdamW, weight decay 1, 40k steps | Clean pairs | test pairs whose swap is also held out | Time to grok | t₀ = step of the cut or edit | Restart | same checkpoint, no edit, fresh optimizer, keep training (the baseline) | Time saved | 97% = the edit needs 3% of the restart's steps | Hold / zero | each step; P = key freqs (or random)
--- NOTES (523 words)
Same setup as Nanda. Three terms I'll use throughout: clean pairs are test pairs whose swap is also held out; T is the steps from a cut or edit until clean accuracy hits 0.95; the restart is the same checkpoint with no edit and a fresh optimizer, kept training. Time saved is one minus T edited over T restart.
- Setup: I took Nanda et al.'s grokking setup (same task: addition mod 113, 30% of pairs for training) and borrowed LASER for rank cutting.
- Definitions I'll use:
  - Clean pairs: test pairs (a, b) whose swap (b, a) is also not in the training set.
  - T: training steps from a cut or edit until clean test accuracy first reaches 0.95.
  - Restart: keep training from the same checkpoint with no cut (the baseline).

===== BACKUP: facts for questions =====

- Model: a 1-layer transformer (Nanda's architecture: d_model 128, 4 heads, 512 MLP neurons). Not an LLM, not a standalone MLP.
- W_E: the token embedding; one row per input number a = 0..p-1 (128 entries each). The '=' row is never edited.
- Frequencies: Fourier frequencies over W_E's rows (the number line): frequency k = the pair cos(2 pi k a / p), sin(2 pi k a / p), k = 1..(p-1)/2.
- Key frequencies: the K frequencies the finished run's neurons use (read at the last checkpoint = hindsight).
- Key part of W_E: W_E's piece along the cos/sin patterns of the key frequencies (2K directions in number space).
- Random part: W_E's piece along 2K random directions in the same number space (same size, not Fourier).
- Hold = reset that piece to its starting value after every training step. Zero = set it to 0 and keep it at 0.
- Edit = project W_E's rows onto the constant plus the cos/sin of its top-K frequencies at that checkpoint, then keep training.

Figures: none (definitions).
- Clean test pairs: held-out pairs whose swap (b, a) is also held out.
- T = training steps from an edit until clean test accuracy first reaches 0.95. t_mem = first step with training accuracy >= 0.99.
- Share of the restart's time saved = 1 - T_edit / T_restart (notes/pct_speedups.md).
- Controls: restart from the same checkpoint (no edit), random subspace of the same size, shrink to the same norm, wrong frequencies.
- Every test written in notes/pipeline.md before it ran; experiment freeze since Dec 3 except approved post hoc views.
- Replays move T by 0, 50, 20 and 210 steps (Mac GPU float noise, not bitwise); your Dec 12 reading: no main claim changes.



Schematic anatomy
- Each block is a weight matrix drawn at its real shape: W_E 114 x 128 (113 numbers + '='), 4 heads each with W_Q, W_K, W_V (32 x 128), W_O 128 x 128, W_in 512 x 128, 512 ReLU neurons, W_out 128 x 512, W_U 113 x 128.
- Arrows = data flow; circled + = adding into the residual stream; dashed curve = W_L = W_U W_out (113 x 512).
- Nothing highlighted here on purpose: this is the plain architecture.


########## SLIDE 4 h5a4ca5dda51ec545_0_5
SLIDE TEXT: What can changing rank of matrices tell us about how a network learns? What properties of an algorithm or a solution does the rank of a matrix hold in the network? | LASER
--- NOTES (1097 words)
I ran LASER at every checkpoint, not just at the end, picking the rank on validation data. 
Left: one run, accuracy with each matrix cut, and the rank picked. 
Right: all 12 runs lined up at the grok. The circuit predicts rank 2K; the rank picked is above 2K in all 12. [your reading]

  - Cut: replace one matrix (W_U, W_out or W_L) with its top-k singular directions at a checkpoint, no retraining.
  - Uncut: the same checkpoint, unchanged.
  - Cut-then-train: cut with LASER at a checkpoint, then keep training from the cut weights.

- LASER gives us a tool: change the rank of one matrix in a transformer and see what happens. What does that tell us for interpretability?
- Idea: use LASER to study grokking, not only after training but during it. (This is what the project does: the cut is applied at every checkpoint.)
- Hope: learn what the rank of a matrix really means for the solution, and what these variables in our models mean in practice.
- These graphs: LASER run on the grokking task at every checkpoint, with the rank picked on validation data.


===== GRAPH-BY-GRAPH SCRIPT =====

* LASER over training (one run, seed 0)
  - This graph shows what happens if you cut W_U, W_out or W_L to rank 2K = 8 at every saved checkpoint and evaluate, with no retraining.
  - Here we see that through the plateau cut and uncut are both near 0 on clean pairs; from about 0.9 of the grok step the cut falls behind; after the grok the cut keeps only about 0.2-0.8; the rank picked on validation is 15-25.
  - Which means: ___
  - Data supports: the rank cut does not unlock generalization early; the best rank is above 2K in 12/12 runs.
* Rest share and effective rank of W_L (your figure, 12 runs)
  - This graph shows what happens if you align all 12 runs to their grok step and track two internal measures.
  - Here we see that rest share starts falling at a median 0.58 of the grok step (0.37-0.90), halfway at 0.88, done at 1.00, before clean accuracy rises in 12/12; effective rank of W_L falls gradually, then sharply near the grok.
  - Which means: ___
  - Data supports: the network reorganizes internally before accuracy moves (uses the final key frequencies = hindsight).

1. Memorization (dotted line, about step 400-500): training accuracy 1, clean accuracy near 0.
2. Plateau: clean accuracy flat; cut and uncut both near 0. Meanwhile the internal measures (panel 3) are already moving: rest share starts falling at a median 0.58 of the grok step (0.37-0.90), before clean accuracy rises in 12/12 (uses final keys = hindsight).
3. Near the grok: the cut falls behind from about 0.9; panel 4 shows the measures changing fastest here (Fourier concentration of W_E and W_U spike within 2 checkpoints of the grok in 6/6 held-out runs; effective rank of W_L 4/6).
4. After the grok: uncut reaches 1; cut keeps about 0.2-0.8; the rank picked on validation is 15-25, above 2K = 8.
5. Right figure (your own): the same rest share and effective rank of W_L, 12 runs aligned to the grok step.
- Definitions to say once: cut = one matrix replaced by its top-k singular directions at that checkpoint, no retraining; uncut = same checkpoint unchanged; rest share = fraction of the MLP's logit signal carried by non-circuit neurons; effective rank = exp(entropy of normalized singular values); Fourier concentration = share of a matrix's non-constant energy in its 5 strongest frequencies (current checkpoint only).

Figure: presentation_figures/s03_rank_laser_2K_one_run.png (one run, seed 0; relabeled Dec 13)
- Top: W_U, W_out, W_L cut to rank 2K = 8 at every checkpoint, no retraining. Through the plateau cut and uncut are both near 0; from about 0.9 of the grok step the cut falls behind; after the grok the cut keeps only about 0.2-0.8.
- At 0.5 of the grok step the rank-2K cut drops TRAINING accuracy from 1.000 to a median 0.12 (W_U), 0.25 (W_out), 0.30 (W_L); all-pairs test accuracy from about 0.27 to 0.03-0.09 (pipeline.md Nov 17).
- Second panel: the rank picked on validation sits around 15-25 for W_out and W_L, above 2K. Best rank is above 2K in 12/12 runs (recompute_k.md). (An earlier '8-24, 6 of 8' line was mine, not a finding.)
- Why you expected it to work (proposal): W_L = W_U W_out is about rank 10 in Nanda's circuit; weight decay on the two factors penalizes the product's nuclear norm (Srebro et al. 2004), so cleanup might be gradual rank reduction. The nuclear-norm link assumes an L2 penalty; AdamW's decay is applied separately, so it is approximate.
- Weight movement figure: registered APPENDIX ONLY (post hoc, Dec 12). If you put it here, say it is post hoc.



DONT READ
Graph anatomy, left figure (one run, zp113_f03_tf_s0, clean grok step 17,897); x in every panel = training step / clean grok step (dashed = grok at 1.0, dotted = memorization)
- Panel 1: y = clean test accuracy. Neon green = uncut; teal = W_U cut to rank 8 (2K); blue = W_out cut to rank 8; green = W_L cut to rank 8.
- Panel 2: y = rank picked on the validation half (log scale); teal = W_U, blue = W_out, green = W_L; dashed horizontal = 2K = 8.
- Panel 3: y = each measure rescaled to 0-1 within the run. Orange = Fourier concentration of W_E; teal = Fourier concentration of W_U; dark teal = effective rank of W_U; green = effective rank of W_L; purple = rest share (non-circuit part).
- Panel 4: y = speed of change of each measure (1 = its peak after memorization), same colors.
Graph anatomy, right figure (all 12 base runs aligned at the grok)
- Thin lines = runs; thick line = median; shaded band = middle half of runs; dashed = the grok. x = training time as a fraction of the grok step.
- Panels: clean test accuracy; accuracy added by the W_U cut (points); rest share; overlap of top-2K directions with the circuit; circuit share of W_L's norm; effective rank of W_L (relative to its value at memorization).
COLOR FLAG: this right-hand figure is an OLDER color version of the same six-panel figure that is on INITIAL CONCLUSION (here clean accuracy is black, rest share orange, effective rank purple; there clean accuracy is neon green, rest share purple, effective rank green). Use one version on both slides, or say 'same figure' and show it once.


########## SLIDE 5 h5a4ca5dda51ec545_0_21
SLIDE TEXT: INITIAL CONCLUSION
--- NOTES (1483 words)
So, answer one: a LASER cut doesn't do what cleanup does. The non-circuit share moves halfway in 0 of 12 runs. Cutting and then training does speed up grokking, but a random subspace of the same rank does just as well, so it's not about LASER's directions. And a surprise: I predicted neurons would get less redundant at the grok; they got more correlated in 12 of 12.

- My first reading of cut-then-train was "cuts help cleanup". That led to the norm-matched controls, which showed the speedup is not LASER-specific (idea_lineage #4).
- I ran a lot of experiments; these four figures are the most important for the LASER question.
- Aligned average: all 12 base runs aligned to the grok step, so you can see the training dynamics before the grok in every run: clean test accuracy, accuracy added by the cut, rest share, and so on.
- Neuron redundancy (explore and held-out runs): one of the more surprising results. I predicted it would fall at the grok; it rises in 12/12.
- Cut-then-train: steps saved vs the restart, for each start point and each matrix cut.
- Rest share for each of the 12 runs: uncut (at 0.8 of the grok step), after the rank-2K cut, and at the end of training.
- Answer: a LASER cut does not do what cleanup does (rest share moves halfway in 0/12). It helps somewhat when you keep training, but that is not specific to LASER: a random subspace of the same rank does as well. Shrinking the weights to the same norm does not (0/6). So the speedup is not about LASER's directions.
- Why 2K: each key frequency needs a cos and a sin direction, so Nanda's circuit has rank about 2K (K = 3-4 key frequencies, 2K = 6-8). Ranks 4-24 were all tested; the rank picked on validation data is never below 2K and is above 2K in 12/12 (recompute_k.md).
- Transition: cleanup did not come from the cut. Next: what moved during the plateau (open search), which led to the W_E edit.


===== GRAPH-BY-GRAPH SCRIPT =====

* Aligned average (12 runs)
  - This graph shows what happens if you align all 12 base runs to the grok step and average clean accuracy, accuracy added by the cut, rest share and other measures.
  - Here we see that the validation-picked cut adds >= 5 points before the grok for W_out and W_U in 12/12, but only late (0.04-0.42 of the grok step before it); no cut reaches 0.95 more than one checkpoint early.
  - Which means: ___
  - Data supports: the cut helps a little just before the grok, not during most of the plateau.
* Neuron redundancy (explore and held-out runs)
  - This graph shows what happens if you measure how correlated the MLP neurons are over training.
  - Here we see that it rises in 12/12 (about 0.021 at memorization, 0.037-0.062 at the grok, up to 0.111 later); your prediction that it falls at the grok failed.
  - Which means: ___
  - Data supports: redundancy goes up, not down, around the grok. Do not say it 'jumps 3x'.
* Cut-then-train
  - This graph shows what happens if you cut with LASER at a checkpoint and then keep training, compared with the restart.
  - Here we see that it saves a median 18-53% of the restart's time (slower in 2 of 36 runs); a random subspace of the same rank does as well; shrinking to the same norm never beats the restart (0/6).
  - Which means: ___
  - Data supports: the speedup is not specific to LASER's directions, and not just smaller weights.
* Rest share per run
  - This graph shows what happens if you cut at 0.8 of the grok step and compare rest share uncut, after the rank-2K cut, and at the end of training.
  - Here we see that the cut moves rest share halfway to its end value in 0/12 runs; in some runs it raises it.
  - Which means: ___
  - Data supports: the LASER cut does not do what cleanup does.

- Say aloud: here K = the key frequencies of the finished circuit (3-4). On the edit slides K means something different.


- 'Loss landscape graph showing the restart and the edited run don't reach the end in the same time': no figure shows both runs on a landscape. The path map is ONE base run, no edit. The time difference is in report_actII and two_timescale (T); how the two endpoints relate is bezier51 (connected by a low-loss curve, a barrier on the straight line). A figure with both paths would be a new post hoc analysis (would need registering first).
- 'Which Nanda LASER curves?': nanda113_f03_s0-2 *_laser(_curves).png come from your exact-Nanda-setup check (v9_nanda_match.md): same pattern (rest share 0/3, cut-then-train 5/6 cells), and those runs grok sooner (7,539 / 8,170 / 17,897 clean). Backup only: they were never restyled (no plain names).
- 'Gel electrophoresis figures': if you mean the open-search spike plots (rows of ticks), they are on the OBSERVATION -> W_E EDITS slide. If you mean the per-pair loss heatmap, OTHER INTERESTING OBSERVATIONS.
- 'I don't know what pathplan contour is': a 2-D slice of the training-loss surface for one run; axes = the two directions the weights moved most; dots = checkpoints. Notes on OTHER INTERESTING OBSERVATIONS.
- 'Post cut trace has aligned spikes': postcut_trace = first 1000 steps after the W_E edit, every 100 steps, descriptive. tf_s0: clean acc 0.03 -> 0.97 by 300 steps; Fourier concentration of W_U 0.20 -> 0.59 and effective rank of W_L 47 -> 30 by 700 steps (postcut_trace.md). It is on FINAL RESULTS.
- 'Biggest change in rest share' and 'drop in effective rank of W_L': see the facts below.

Figures: s05_conclusion_a_rest_share.png, s05_conclusion_b_cut_then_train.png, s05_conclusion_c_aligned_average.png, s05_conclusion_d_neuron_redundancy_barlow.png
- holdzero is a Part 3 result about the edit: it belongs on Results.
- Rest share: the rank-2K cut moves it halfway to its end-of-training value in 0/12 runs; in some runs the cut raises it (neuron_q3.md).
- Rest share over training (transition_windows.md, 12 runs): starts falling at a median 0.58 of the grok step (0.37-0.90), halfway at 0.88, done at 1.00; it starts before clean accuracy rises in 12/12. It uses the final key frequencies (hindsight).
- Cut-then-train: saves a median 18-53% of the time the restart still needs, per cell; slower in 2 of 36 runs (notes/pct_speedups.md). A random subspace of the same rank does as well (cut sooner than random 0/6 at 0.8); shrink to the same norm never beats the restart (0/6) (v14_norm_control.md). Sign test: Holm-adjusted p = 1.0.
- Aligned average: validation-picked cuts add >= 5 points before the grok for W_out 12/12, W_U 12/12, late (lead 0.04-0.42 of the ALL-PAIRS grok step). W_U gains +6.9 to +22.5 points (v6); median peak about 12. No cut reaches 0.95 more than one checkpoint early (2/12 one checkpoint early).
- Effective rank of W_L falls gradually, then sharply near the grok.
- Neuron redundancy (barlow_r.md): your prediction was that it FALLS at the grok: failed; it rises in 12/12. R about 0.021 at memorization, 0.037-0.062 at the grok, up to 0.111 later; its largest spike is near the grok in only some runs (held-out 0/6). Do not say it 'jumps 3x at grokking'.



Readings
- 'a LASER cut does not do what cleanup does (0/12)': SUPPORTED.
- 'helps somewhat when you keep training, but not specific to LASER': SUPPORTED (random subspace of the same rank does as well; same-norm shrink 0/6). The random-subspace result is NOT on this slide's figure (its caption says 'not shown'); say where it comes from.
- 'neuron redundancy: predicted to fall at the grok, rises in 12/12': SUPPORTED.
Graph anatomy
- Rest share per run: x = base run (12); y = rest share (non-circuit share of the MLP's logit signal, 0-1). Black circle = uncut at 0.8 of the grok; green square = right after the rank-2K cut; black triangle = end of training; grey dash = halfway mark between uncut and end.
- Cut-then-train: x = start point (0.5 or 0.8 of the grok) and what was cut; y = clean grok step of the cut run minus the uncut restart (training steps; below 0 = the cut run groks sooner). Purple circles = weight decay 1; coral squares = weight decay 3; black bar = median; 'n/6' on top = runs below 0.
- Neuron redundancy: x = training step / clean grok step (dashed = grok); y = R, mean squared correlation between MLP neuron activations. One line per run; left = explore runs, right = held-out runs. Line colors only tell runs apart.
- Six-panel (top right): see the rank slide's DONT READ; thin = runs, thick = median, band = middle half.
COLOR FLAG: rest share is purple here but orange on the rank slide's version of the same figure.


########## SLIDE 6 h5a4ca5dda51ec545_0_16
SLIDE TEXT: OBSERVATION -> W_E EDITS -> can we causally intervene to test if they are important in forming the solution to a known problem? | At the grok (dashed line), these change fastest: Fourier concentration of W_E (6/6) and of W_U (6/6), effective rank of W_L (4/6), held-out runs
--- NOTES (1294 words)
So what is the speedup? I tracked about 48 measures at every checkpoint. On held-out runs, the ones that change fastest right at the grok are the Fourier structure of the embedding W_E and of W_U, 6 of 6. That's description, not mechanism, so I tested it by intervening: edit W_E's Fourier structure directly mid-training and see how fast it generalizes.
 the boxed cluster is where their ticks pile up on the dashed grok line.]

- The question that started the open search: "do spikes across all measures line up with the grok?" (idea_lineage #7)
- My reading of the spike plot: "description, not mechanism."
- I see the spike plot as a gel-electrophoresis-type figure (bands = where each measure moves), and the W_E edit on the next slide as the causal test of what it shows.
- Questions that led to the gradient-share figure: is the low-loss valley the Fourier valley; how close are trained weights to the algorithm; does gradient descent push toward the circuit? (idea_lineage #18)
- I also asked about slow, gradual measures, not just big jumps (answered in the facts block below: overlap, rest share and circuit fraction pass halfway before clean accuracy).
- Initial conclusion: a LASER cut followed by training does speed up grokking, but the speedup is not specific to LASER, so LASER is not the same as grokking's cleanup.
- So LASER is part of a broader speedup that any same-rank subspace gives. What is that speedup?
- After the midterm check-in I started editing the embeddings. What led there (all logged in pipeline.md, Nov 16-17):
  1. Norm-matched controls (TA's check-in feedback): a random subspace of the same rank speeds things up as much as the LASER cut; shrinking to the same norm does not (0/6).
  2. Open search: about 48 measures at every checkpoint of 12 runs, explore/held-out split. Held-out runs: Fourier concentration of W_E 6/6 and of W_U 6/6 change fastest at the grok; effective rank of W_L 4/6. Weight size, weight-decay term, gradient norm and biases 0/6. My reading: description, not mechanism.
  3. My proposal had said a null result would mean memorization lives upstream of W_L, in the embeddings.
  4. That evening: first W_E edit registered (project W_E onto the constant plus its top-K frequencies, then keep training), against a random-subspace control.
- The spike figure (rows of ticks) is where I explored what could be behind the speedup: the Fourier structure of the embedding changed fastest right at the grok.
- So I tested it by intervening: edit the Fourier structure of W_E directly, keep training, and measure how fast the model generalizes (T), against controls (restart, random subspace, wrong frequencies).

===== GRAPH-BY-GRAPH SCRIPT =====

* Open search spike figure (rows of ticks)
  - This graph shows what happens if you compute about 48 measures at every checkpoint and mark where each changes fastest after memorization.
  - Here we see that on held-out runs, the Fourier concentration of W_E (6/6) and W_U (6/6) and the effective rank of W_L (4/6) change fastest within 2 checkpoints of the grok; weight size, weight-decay term, gradient norm and biases 0/6.
  - Which means: ___
  - Data supports: description, not mechanism (your recorded reading): the Fourier structure of W_E is what moves at the grok.
* Gradient share on W_E (grad57)
  - This graph shows what happens if you measure what share of the gradient on W_E points into the final circuit's subspace.
  - Here we see that it is above the random baseline throughout and rising (e.g. 0.082 at 0.1 to 0.173 at 0.8 of the grok step, baseline 0.062), then 0.43-0.62 at the grok.
  - Which means: ___
  - Data supports: the gradient already leans toward the circuit during the plateau (hindsight); it does not explain why the plateau is long.


- The spike test only looks at each measure's biggest jump. Gradual measures (progress_alignment.md, exploratory, hindsight): median point where each is halfway through its change, as a fraction of the grok step: overlap with the circuit's 2K directions 0.78, rest share 0.84, circuit fraction 0.90, clean accuracy 0.96, effective rank of W_L 0.96. Circuit measures pass halfway before accuracy in most runs.
- Rest share starts falling at a median 0.58 of the grok step, before clean accuracy rises in 12/12 (transition_windows.md).
- LASER's top directions move toward the circuit gradually through the plateau; the predicted step at the grok failed (laser_timing.md, rule 33c). After the grok, overlap > 0.5 in 12/12.
- The gradient on W_E shifts gradually toward the circuit subspace during the plateau (grad57.md).
- All of these need the final key frequencies (hindsight). The no-hindsight onset (10% change) fired at 0.02-0.15 for almost every measure: too sensitive.
- Nanda et al.'s progress measures (restricted and excluded loss; check exact definitions in the paper) use the final circuit's key frequencies to show the circuit forming gradually in the plateau and cleanup after. Rest share, overlap and circuit fraction are progress measures in the same spirit, with the same hindsight limit. A no-hindsight one was tried and failed (rule 33c).

Figures: s06_to_WE_edit_open_search_CODE_NAMES.png, s06_to_WE_edit_b_gradient_share_grad57.png
- Open search (Nov 17): about 48 measures at every checkpoint, no training; held-out test written before it ran (pass = 4/6 runs spiking within 2 checkpoints of the grok). Pass: Fourier concentration of W_E 6/6, of W_U 6/6, effective rank of W_L 4/6. Fail: weight size of W_U 0/6, gradient norm 0/6, bias norms 0/6, weight-decay term 0/6. Your recorded reading: 'description, not mechanism'.
- That evening you registered the first W_E edit (rule 19). Also on Nov 17: the random subspace matched the W_U cut (rule 18), and your proposal had said a null would mean 'memorization lives upstream of W_L, in the embeddings'.
- The spike figure's rows are code names (four/w_e = Fourier concentration of W_E; notes/measure_names.md).
- grad57 (descriptive; uses the final keys = hindsight): share of the gradient on W_E inside the final circuit subspace is ABOVE the random baseline throughout and rising (e.g. tf_s3: 0.082 at 0.1, 0.173 at 0.8, baseline 0.062), then 0.43-0.62 at the grok. Not 'near baseline'; it does not explain why the plateau is long.



DONT READ: (Claude, Dec 14: checks on your readings + what every mark on each graph is)
Readings
- Spike plot as 'gel electrophoresis' (bands = where each measure moves): fine AS AN ANALOGY. One difference to say if asked: a gel separates by size; here a tick's position is the time of a measure's fastest change.
- 'the W_E edit is the causal test of what this shows': PARTLY. The edit tests the Fourier structure of W_E only, not the other measures that spike (W_U's Fourier concentration, W_L's effective rank).
- Title 'test if THEY are important': say what 'they' is ('the Fourier structure of W_E').
- 'description, not mechanism': SUPPORTED, your recorded reading.
Graph anatomy
- Spike figure (held-out runs): one row per measure (code names: four/w_e = Fourier concentration of W_E, four/w_u = of W_U, erank/w_l = effective rank of W_L, etc.). x = training step / clean grok step (dashed at 1.0 = grok). Each tick = a spike (local maximum) in that measure's speed of change; tick size = spike height. Tick color = which of the 6 held-out runs. The orange boxes and arrows are added on the slide.
- Gradient share (grad57), 3 panels: gradient on W_E / actual change of W_E between checkpoints / W_E itself. y = share of squared norm inside the final circuit's subspace (constant + cos/sin of the key frequencies), 0-1. x = training step / clean grok step (LOG scale; dotted = grok). Dashed horizontal = what a random subspace of the same size would hold, (2K+1)/p. Line colors = the six fresh base runs (identity only).


########## SLIDE 7 hcb20c171f5e4048_0_0
SLIDE TEXT: 
--- NOTES (312 words)
The two interventions side by side. A LASER cut keeps the top singular directions learned from the matrix itself. The Fourier edit projects the embedding onto fixed cosine and sine waves, keeping only its strongest few frequencies. [your one line on why this matters]
It shows how your two interventions differ on the same kind of matrix: the LASER cut keeps the top singular directions learned from the matrix itself; the Fourier edit projects W_E onto fixed cos/sin waves picked by frequency. Moved to just before FINAL RESULTS, because the edit half is what the results test; the cut half was introduced on the review slide.

===== GRAPH-BY-GRAPH SCRIPT =====
* Cut vs edit (illustration on a toy 113 x 16 matrix, not run data)
  - Top row: LASER cut, W -> U_k U_k^T W: keep the top-k singular directions of W.
  - Bottom row: Fourier edit, W_E -> B B^T W_E: keep only W_E's part along the constant plus cos/sin of K chosen frequencies, then keep training.
  - Which means: ___
  - Data supports: an illustration only; both keep a small subspace, and they differ in where it comes from.


Graph anatomy (illustration on a toy 113 x 16 matrix, not run data)
- Heatmaps: rows = number a (0-112), columns = d; color = entry value (orange / teal = the two signs; white near 0).
- Top row (LASER cut): bar chart = singular values; teal = the top k = 4 kept, grey = dropped. Waves = the kept directions, learned from W itself. Right = the matrix after the cut (rank 4).
- Bottom row (Fourier edit): bar chart = power per frequency k (1-56); orange = the top K = 2 kept. Waves = fixed cos/sin waves (plus a constant). Right = the matrix after the edit (rank 5 = constant + cos/sin of 2 frequencies).


########## SLIDE 8 h5a4ca5dda51ec545_0_26
SLIDE TEXT: FINAL RESULTS | Colors: TOP figure orange = WRONG frequencies, blue = own.
BOTTOM figures orange = THE EDIT, blue = random.
--- NOTES (1532 words)
Colors first: top, orange is wrong frequencies; bottom, orange is the edit. Top: after the edit, runs grok in a few hundred steps, saving 90-97% of the restart's time. Wrong frequencies save almost as much, 87-96%; a random subspace of the same size only 58-79%. Bottom: wherever in the plateau I edit, the time after is about the same. And keeping the trained W_E while re-initializing everything else groks 4-43x faster. [your reading; yours from below: 'the delay lives mainly in W_E']


- I asked: does editing mid-training matter, and what is new if it brings no extra benefit? Facts: Hampton et al. 2026 edit at init (Sphere + Fourier; Fourier alone gave a modest gain); here the edit is mid-training; total time from step 0 was not compared (future work).
- Re-init test (rule 24, 0.5 start): my reading "the delay lives mainly in W_E." Trained uncut W_E + everything else re-initialized groks in 290-4,560 steps vs 3,805-20,602 from scratch (4-43x, 6/6; counts only steps after the re-init).

- Say aloud: K here is different from the rank slides. Here K = the number of frequencies the edit keeps, chosen from W_E at that checkpoint (2-6). There K = the key frequencies of the finished circuit (3-4).

===== GRAPH-BY-GRAPH SCRIPT =====
* 1. Edit vs controls
  - This graph shows what happens if you take W_E at 0.25, 0.5 or 0.8 of the grok step, project its token rows onto K Fourier frequencies plus the constant, and keep training.
  - Here we see that own frequencies grok in 130-610 steps vs 650-21,150 for the restart (75-98% of the restart's time saved); wrong frequencies are nearly as fast; a random subspace is slower.
  - Which means: ___
  - Data supports: the Fourier structure, not just any change to W_E, shortens the plateau.
* 4. First 1000 steps after the edit (one run)
  - This graph shows what happens if you watch the network every 100 steps right after the edit.
  - Here we see that clean accuracy 0.03 -> 0.45 -> 0.83 -> 0.97 by step 300, 1.0 by 700; Fourier concentration of W_U 0.20 -> 0.59 and effective rank of W_L 47 -> 30 by 700.
  - Which means: ___
  - Data supports: editing only W_E, the rest of the network reorganizes within hundreds of steps (descriptive, one run).
* 5. Two timescales
  - This graph shows what happens if you make the edit at different times and measure the time to grok, edited vs restart.
  - Here we see that after the edit T < 600 at all three edit times in 5/6; the restart's T is long and shrinks the later you start.
  - Which means: ___
  - Data supports: once W_E has Fourier structure, the rest takes a roughly fixed short time. 'The plateau is the time to get W_E there' is a reading, not shown directly.



[BACKUP - Claude, Dec 13: what the Fourier edit shows; facts, the reading is yours]
- Structure, not size: median share of the restart's time saved at 0.25 / 0.5 / 0.8 = own frequencies 97 / 96 / 90%, wrong frequencies 96 / 93 / 87%, random subspace of the same size 58 / 74 / 79% (pct_speedups.md). A full-rank shrink to the same norm: Fourier sooner in 6/6 (rule 30).
- Which frequencies matters less: own only 1.2-2.1x faster than wrong at 0.25 and 0.5. Outline: 'the basis does most of the work'.
- The circuit forms on the frequencies the edit kept: wrong-frequency runs edited at 0.25 grok with those frequencies and 0 of the original keys (freq47.md); final keys inside the kept set 1.00 at 0.25 and 0.5, 0.50 at 0.8.
- Not shown: that the model's own learned frequencies cause grokking.
- Prior work: Hampton et al. 2026, random frequency sets at INIT give a similar speedup; this extends it to mid-training edits (lit_novelty_nov27.md).

[BACKUP - Claude, Dec 14: from your Dec 3 office-hours doc; facts only]
- Restart = fresh optimizer: checkpoints save weights only (no optimizer state), so every branch, restart included, starts a new AdamW (src/sharpness.py; pipeline.md). Your OH doc: resetting the optimizer alone speeds things up a little (no number for this in the repo).
- Re-memorize, then generalize (exploratory, rule 31, remem_then_generalize.png): after the edit, training accuracy is back to 0.95 in roughly 50-160 steps, clean test accuracy reaches 0.95 a few hundred steps later (read from the figure); two multiplication runs (log-Fourier basis) take thousands.
- Rigor: many rules reuse the same 6 base runs; '>= 4 of 6' passes 34% of the time by chance (Bin(6, 0.5); blog_outline.md), so general claims rest on the fresh-seed rules. From-scratch grok steps move by up to about 27% between batches (your OH doc), so every comparison is within a batch.

[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figures: s07_results_a_edit_vs_controls.png, s07_results_b_transfer.png, s07_results_c_holdzero.png, s07_results_d_two_timescale_REDRAW.png, s07_results_e_first_1000_steps_postcut.png
- Edit: W_E's token rows projected onto the constant plus cos/sin of its top-K frequencies at that checkpoint (K = 2-6); nothing else changed.
- Share of the restart's time saved (median, fresh seeds 3-5): own frequencies 97% / 96% / 90% at 0.25 / 0.5 / 0.8; wrong frequencies 96% / 93% / 87%; random subspace 58% / 74% / 79%. Own: 75-98% in all 18 cells (130-610 steps vs 650-21,150).
- Wrong frequencies still fast in 54/54; 1.2-2.1x slower than own at 0.25 and 0.5. Wrong beats random in 6/6, 6/6 and only 4/6 at 0.8.
- T < 600 at all three edit times in 5/6 runs; the restart's T shrinks from 0.25 to 0.8 in 6/6.
- Transfer: recipe fixed on seeds 0-2, applied unchanged to new seeds, p = 97, 2 layers, widths 256/512, n = 111/115. E.g. p = 97: 370-480 steps vs no edit 10,510-15,170 (96-97% saved). The random control there is ONE shared draw; per-base draws registered but not run (replay gate failed twice). Not '1-2 orders of magnitude over random'. At 20% data only the recipe groks (3/3; nothing else does within 40k steps); at 15% nothing groks, recipe included (rule 38); multiplication: index basis fails, discrete-log basis passed its pre-set bar (4/6 vs matched random; T = 160-430 where it works; both misses were the K = 3 runs). Promising, not fully tested (one setting, 6 runs). Still only modular arithmetic.
- Hold/zero (key part = final keys, hindsight): held from 0.25: 1-48% longer in 5, never in 1. Zeroed from 0.25: 21% shorter to 35% longer. Zeroed from 0.8: 59-221% longer in 6/6, and the zeroed runs end with 0 of their original keys in 6/6. Slows grokking but does not stop it: not 'causal necessity'.
- Trained model, no training: key part zeroed 0.03-0.08 clean acc; random directions removing the same norm 0.02-0.06; top-2K SVD 0.02-0.08; shrink to same norm 0.98-1.00 in 4, 0.51 and 0.19 in 2.
- First 1000 steps after the edit (one run, tf_s0): clean acc 0.03 -> 0.45 (100 steps) -> 0.83 (200) -> 0.97 (300) -> 1.0 (700). Not '1.0 within 200 steps'.
- two_timescale file in presentation_figures is the corrected one (plain legend).



DONT READ: (Claude, Dec 14: checks on your readings + what every mark on each graph is)
Readings
- No readings written yet ('Which means: ___').
Graph anatomy
- Edit vs controls: 3 panels = edit at 0.25 / 0.5 / 0.8 of the grok. x = condition (own Fourier, wrong Fourier, random subspace, no edit). y = steps from the edit to clean accuracy >= 0.95 (LOG scale). Grey line = one base run (fresh seeds 3-5, 6 runs). Blue circle = own frequencies; orange square = wrong frequencies; teal triangle = random subspace; grey diamond = no edit. Wrong and random = mean of 3 draws.
- Table: median share of the restart's time saved, fresh seeds 3-5.
- Two timescales: x = when the edit was made (edit step / base run's clean grok step); y = steps from the edit to clean accuracy >= 0.95 (LOG). Orange = W_E Fourier projection (the edit); light blue = random token projection (same size and norm); grey/black = no edit (restart). Left = seeds 0-2 (where the pattern was noticed), right = seeds 3-5 (rule 32 test). One line per base run and condition.
- First 1000 steps after the edit: x = training steps after the edit (0-1000, every 100). Panels: clean test accuracy; Fourier concentration of W_U; effective rank of W_L; attention from '=' to the two operands; key-frequency share of MLP neuron activations; training loss along the straight line from the uncut W_E to the edited W_E. Orange = edit, light blue = random projection, grey = restart.
FLAG: this figure draws one line per base run and condition, so it is NOT one run. The numbers in your notes (0.03 -> 0.97 by step 300) are from one run (tf_s0). Say 'in this run' when you quote them.
COLOR FLAGS: on the edit-vs-controls figure ORANGE = WRONG frequencies and BLUE = own; on the two-timescale and first-1000-steps figures ORANGE = the edit and BLUE = random. Same slide, opposite meanings. Say it aloud, or recolor one later.


########## SLIDE 9 res2_slide
SLIDE TEXT: FINAL RESULTS (CONT.)
--- NOTES (797 words)
Is it tied or just correlated? I froze or zeroed the key-frequency part of W_E. Zeroing it late made grokking 59-221% slower in 6 of 6, and the runs grokked on other frequencies, the branch I predicted beforehand. Bottom: the edit recipe, fixed on three seeds, works unchanged on new seeds, p = 97, two layers, wider models, and at 20% data only edited runs grok. [your reading]

- Hold/zero came from my questions: "Are these things tied or just correlations?" (hold), then "isn't the point to see if it's necessary? so it's an ablation" (zero) (idea_lineage #19, #21).
- My reading, stated BEFORE the results (Dec 4): if key-zeroed runs grok on other frequencies, then "these particular frequencies are not necessary; some Fourier circuit is." Result from 0.8: slower in 6/6, and the runs grok on other frequencies (0 of the zeroed keys). That is the branch I predicted.
- Dec 13 I read hold/zero as "any removal helps." Data limit: removing a RANDOM part early (0.25) was faster in 6/6, but zeroing the KEY part at 0.8 was slower in 6/6. So "early random removal helps" fits; "any removal always helps" does not.

===== GRAPH-BY-GRAPH SCRIPT =====

* 2. Hold/zero
  - This graph shows what happens if you freeze (reset every step) or zero the part of W_E along the finished circuit's key frequencies, and keep training; controls do the same to a random part.
  - Here we see that holding the key part from 0.25: 1-48% longer in 5, never groks in 1; holding a random part is about the same as the restart. Zeroing from 0.8: 59-221% longer in 6/6, and the runs grok on other frequencies (0 of the zeroed keys). Zeroing a random part at 0.25 was faster than the restart in 6/6 (not registered in advance).
  - Which means: ___
  - Data supports: those particular frequencies are not required; the network finds others. Not 'causal necessity'.
* 3. Transfer
  - This graph shows what happens if you fix the recipe on seeds 0-2 (when to edit and K, read during training) and apply it unchanged to new seeds and settings.
  - Here we see that p = 97: 370-480 steps vs 10,510-15,170 with no edit (96-97% of the restart's time saved); also works at 2 layers, widths 256/512, n = 111/115; at 20% data only the recipe groks (3/3), at 15% nothing groks; multiplication: number-order basis fails, discrete-log basis passes 4/6 (promising, not fully tested).
  - Which means: ___
  - Data supports: within modular arithmetic the recipe does not need hindsight. The random control there is one shared draw.


[BACKUP - Claude, Dec 13: hold/zero by condition, % longer than the restart (median); pct_speedups.md, v57z_rule57F.md]
- Random part zeroed from 0.25: -41 to -7% (-28%), faster in 6/6. From 0.8: -27 to +28% (about -8%), mixed.
- Key part zeroed from 0.25: -21 to +35% (+4%), mixed. From 0.8: +59 to +221% (+111%), slower in 6/6; runs grok on other frequencies (0 of the zeroed keys).
- Key part held from 0.25: +1 to +48% (+33%), 1 run never groks. Random part held: +1 to +5% (+3%), about the restart.
- Data supports: early removal of a random part helps, and the network does not need those particular frequencies. Not: 'any removal always helps'.


DONT READ: (Claude, Dec 14: checks on your readings + what every mark on each graph is)
Readings
- See SAY above: 'any removal helps' is narrower in the data ('early random removal helps').
Graph anatomy
- Hold/zero: y = training steps from the start to clean accuracy >= 0.95 (LOG). x = what was done to W_E's key-frequency part. Left = start at 0.25 of the grok (no edit, key part held, random part held, key part zeroed, random part zeroed); right = start at 0.8 (no edit, key part zeroed, random part zeroed). Grey line = one base run (6 fresh runs); orange dot = that run (for random: mean of its 3 draws); small blue triangles = the individual random draws; red x = never reached 0.95 within the budget; red dotted line = 'did not reach 0.95'.
- Transfer: x = setting (seeds 3-5, p = 97, 2 layers, width 256, width 512, n = 111, n = 115); y = steps from the edit to clean accuracy >= 0.95 (LOG). Blue circles = the recipe (edit); teal triangles = random subspace; grey diamonds = no edit; black ticks = medians of runs that reached 0.95. Random control = one fixed draw (seed 0); one random run never reached 0.95 and is not drawn.
COLOR FLAGS: orange here = 'a run' and blue = 'random draws' (hold/zero), and blue = 'the edit' (transfer). On other slides orange = W_E / the edit.


########## SLIDE 10 h5a4ca5dda51ec545_0_31
SLIDE TEXT: OTHER INTERESTING OBSERVATIONS
--- NOTES (940 words)
Two things I found interesting but aren't the main result. The path map: one run's whole training path, where 91% of the movement fits on one plane. Mode connectivity: edited and unedited runs end on different frequencies, but a curved low-loss path connects them, so there may be many generalizing solutions. [your reading]
- Path map questions: is a rank cut like giving the ball on the path extra acceleration? Or is the third direction (off the plane) an extremely deep valley? Facts: no cut or edit is drawn on this plane (one run, no edit); checkpoints sit a median 0.27 of their distance off the plane; the plane holds 91% of the path's variance. Neither idea is tested here.
- Mode connectivity question: if random and wrong frequencies work, are there multiple generalizing solutions? Facts: base runs end on different keys by seed (e.g. [5, 18, 27, 48], [11, 20, 35], [40, 41, 51, 54]); wrong-frequency edits grok on the frequencies they were given; base and edited ends are joined by a low-loss curve.

- These are not part of the main result; they are things I found interesting while analyzing the training dynamics.
Path map and per-pair heatmap: exploratory, post hoc, one run. Mode connectivity: registered before running (rule 51), but descriptive, no main claim rests on it.
- The same path map is also on the title slide (as a teaser).

===== GRAPH-BY-GRAPH SCRIPT =====

[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Path map (one run, seed 3, post hoc)
  - This graph shows what happens if you project the training path onto the plane of the two directions the weights moved most and draw the training loss on that plane.
  - Here we see that the plane holds 91% of the path's variance; checkpoints sit a median 0.27 of their distance off it; memorized at step 300, grokked at 27,700.
  - Which means: ___
  - Data supports: a 2-D view of one run. 'Slow drift' is a reading.
* Per-pair loss heatmap (same run)
  - This graph shows what happens if you plot every pair's loss at every checkpoint.
  - Here we see that clean pairs stay high, then drop together; training-loss spikes start at about 26,800, before the grok at 27,700.
  - Which means: ___
  - Data supports: clean pairs generalize together, not one by one, in this run.
* Mode connectivity
  - This graph shows what happens if you connect a base run's end and its edited end by a straight line and by a fitted curve and measure the loss along each.
  - Here we see that the straight line crosses a barrier; the fitted curve stays near zero loss; the barrier follows key-frequency overlap in 15/18.
  - Which means: ___
  - Data supports: the edited and unedited ends are joined by a low-loss curve; the straight-line barrier tracks how many key frequencies they share (15/18, narrow).


[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figures: s08_observations_a_path_map.png, s08_observations_b_heatmap.png, s08_observations_c_mode_connectivity.png
- Path map (one run, seed 3, post hoc): a 2-D slice of the training-loss surface; axes = the two directions the weights moved most; holds 91% of the path's variance; checkpoints sit a median 0.27 of their distance off the plane. Memorized at step 300, grokked at 27,700, end 30,000. 'Slow drift' is a reading.
- Heatmap (same run): every pair's loss at every checkpoint. Clean pairs stay high, then drop together. Training-loss spikes start at about 26,800 (BEFORE the grok at 27,700), then about 28,500 and 29,600.
- Mode connectivity: straight lines between a base run's end and its edited end cross a barrier; a fitted curve stays near zero loss for every pair (rule 51). Straight-line barrier follows key-frequency overlap in 15/18 (narrow). Check-in: starting from a cut checkpoint is no closer to where training ends (barrier same or higher in 7/8 cells).
- Mirage (Schaeffer et al. 2023): the cut-then-train result holds at every threshold from 0.5 to 0.99 (mirage_checks.md); grokking here is a jump over training time, not model scale.
- bezier51 redrawn Dec 14; the right panel's two end tick labels were relabeled in the image to 0.61 and -0.03 (cosmetic).


DONT READ: (Claude, Dec 14: checks on your readings + what every mark on each graph is)
Readings
- Path-map questions (rank cut as 'acceleration'; off-plane 'deep valley'): NOT TESTED. No cut or edit is drawn on this plane.
- Mode connectivity, 'multiple generalizing solutions?': CONSISTENT with the data (different keys by seed; wrong-frequency edits grok on the frequencies given; ends joined by a low-loss curve), and with prior work, but this figure alone does not show how many solutions exist.
Graph anatomy
- Path map: see the title slide's DONT READ (same figure).
- Per-pair loss heatmap (same run): top row = training pairs, bottom row = clean test pairs; left = whole run, right = zoom on steps 25,000-30,000. x = training step; y = loss on the true answer (nats, LOG). Color = share of those pairs at that loss at that checkpoint (darker = more pairs). Teal line = the median pair; dotted = 25th / 75th percentile. Dashed verticals = memorized, grokked.
- Mode connectivity: x = position along the path (0 = base run's end, 1 = edited continuation's end); y = training loss (symlog scale). Grey = straight line between the two ends; orange = fitted quadratic Bezier curve (flat near 0). Left = pairs whose ends share <= 2/3 of their key frequencies; right = more. One pair of paths per edited line.


########## SLIDE 11 h5a4ca5dda51ec545_0_46
SLIDE TEXT: FUTURE WORK/seeded directions | Which tasks does Fourier structure speed up? Each is a test of a structure guess 
Subtraction mod p: number-order Fourier (prior work's method mostly fails here)
Division mod p: discrete-log Fourier, as for multiplication
a² + b², a² + ab + b² mod p: which basis wins?
S5 permutations (not commutative): group representations, not plain Fourier
Sparse parity: Walsh–Hadamard, Fourier over bits
Also: Fourier-initializing W_E from step 0 vs editing mid-training, total training time
--- NOTES (181 words)
Next: which other problems have a Fourier-like structure, including division; whether editing mid-training beats Fourier at initialization in total time; and trying this in a real language model, since Pythia-160m hit a floor.

- Check which problems are solvable with a Fourier structure, maybe unexpected ones (the list on the slide), including division.
- Init vs mid-training: does editing mid-training save total time compared with Fourier at init?
- "Did we even try LASER in an LLM?" (idea_lineage #17): Pythia-160m hit a floor, uninformative.


[BACKUP - Claude, Dec 13: facts only]
- Lazy -> rich (Kumar, Bordelon, Gershman & Pehlevan, arXiv 2310.06110): not tested here. Weight movement (appendix, post hoc): most matrices are far from their initial values by 0.25 of the grok step; W_E shrinks to about 0.18 of its initial size, so its distance is mostly weight decay. Distance in weight space, not the NTK change they measure.
- Basis from data: both selectors failed (rule 23).
- Pythia-160m: floor, uninformative.
- Closest prior work: Minegishi et al. arXiv 2310.19470 (grokked tickets; 'not due solely to reduced weight norms').


########## SLIDE 12 h5a4ca5dda51ec545_0_36
SLIDE TEXT: IMPACTS & OPEN QUESTIONS | IMPACTS
• Use known structure to speed training: project W_E onto a known structure (here Fourier) to shorten the plateau.
• Could this automate problems whose circuit is already known? Does it help in any setting?

OPEN QUESTIONS
• Why train a model on a rule we already know? Could this be turned into Fourier or algorithm discovery?
• Are there multiple generalizing solutions, if random and wrong frequencies work?
• Does a mid-training edit matter if Fourier at init does as well?
--- NOTES (334 words)
If you know a problem's structure, writing it into the embedding can shorten the plateau. But why train a model on a rule we already know? The more interesting direction may be using this to discover structure. And if wrong frequencies work too, there may be many generalizing solutions.

Impacts
- Use known structure to speed training: project W_E onto a known structure (here Fourier) to shorten the plateau.
- Maybe useful to automate solving problems where the circuit is already known; does it speed things up in any setting?
Open questions
- Why train a model on a rule we already know? Could this be used for Fourier or algorithm discovery instead?
- Are there multiple generalizing solutions, if random and wrong frequencies work?
- Does a mid-training edit matter if Fourier at init does as well?

- Finding the basis from training data failed (rule 23); for multiplication the working basis (discrete log) came from knowing the group structure.
- Multiple solutions: base runs end on different keys by seed; wrong-frequency edits grok on the frequencies they were given; consistent with Zhong et al. 2023 and He et al. 2026, not new.
- Init vs mid-training: Hampton et al. 2026 use Fourier at init (Sphere + Fourier; Fourier alone gave a modest gain); total time from step 0 was not compared here.


K defined twice; how strongly to state the plateau claim; the 'two rising curves' reading; the null progress measure (rule 33c failed); novelty vs Jeong et al. 2026; the stats bar (3 of 41 counts survive Holm); hold/zero at 0.25 vs 0.8.


DONT READ: (Claude, Dec 14: checks on your readings + what every mark on each graph is)
Readings
- 'Use known structure to speed training': SUPPORTED only within modular arithmetic (1-2 layer transformers).
- 'Automate problems whose circuit is known; does it help in any setting?': an open question, not shown.
- 'Fourier or algorithm discovery': open; the basis could not be found from training data (rule 23).


########## SLIDE 13 h5a4ca5dda51ec545_0_56
SLIDE TEXT: RECAP | 1. What did it teach us about deep learning?
Rank cuts do not do the cleanup and their speedup matches a random subspace
projecting W_E onto any Fourier basis saves 75-98% of the restart's time, wrong frequencies work too 
2. Did it change how models are trained? If yes, how?
In this task, a recipe without hindsight (trigger and K fixed on seeds 0-2) transfers to new seeds and settings. 
But you need to know the algorithm. So training probably already done…
No change to training outside modular arithmetic is shown.
3. At what scale?
Small: 1-2 layers, widths 128/256/512, p = 97 and 113, n = 111 and 115. 
At 20% data only the recipe groks (3/3); at 15% nothing groks
Pythia-160m was uninformative
--- NOTES (348 words)
1. Rank cuts do not do the cleanup (0/12) and their speedup matches a random subspace; projecting W_E onto any Fourier basis saves 75-98% of the restart's time; wrong frequencies work too (54/54).
2. In this task, a recipe without hindsight (trigger and K fixed on seeds 0-2) transfers to new seeds and settings. But the basis could not be found from training data (rule 23): you need to know the algorithm. No change to training outside modular arithmetic is shown.
3. Small: 1-2 layers, widths 128/256/512, p = 97 and 113, n = 111 and 115. At 20% data only the recipe groks (3/3); at 15% nothing groks. Pythia-160m hit a floor (uninformative).




[BACKUP - Claude, Dec 13: scope of each finding, for 'At what scale?'; facts only]
All: addition mod p, 30% of pairs in training, unless noted.
- LASER cut != cleanup (rest share 0/12): 1-layer transformer, width 128; p = 113 (wd 0.3/1/3) and p = 97; 12 runs, plus 0/3 in Nanda's exact setup.
- Cut-then-train speedup not LASER-specific: 1-layer, p = 113, wd 1 and 3; 6 runs.
- Open search (W_E Fourier concentration changes fastest at the grok): 1-layer; 6 explore + 6 held-out runs.
- W_E Fourier edit vs controls: 1-layer, p = 113, wd 1 and 3, fresh seeds 3-5; 6 base runs x 3 edit times.
- Recipe transfer (no hindsight): p = 97 (3 runs); 2-layer (6); widths 256/512 (8/8 cells); composite n = 111, 115 (6 bases).
- Little data: 20% only the recipe groks (3/3); 15% nothing groks.
- Multiplication mod 113: discrete-log basis passed 4/6 (one setting, 6 runs): promising, not fully tested.
- Hold/zero and two timescales: 1-layer, p = 113, 6 fresh runs. First 1000 steps after the edit: 1 run.
- Mode connectivity: 6 base runs x 3 edit times = 18 lines. Path map: 1 run.
- LLM: Pythia-160m (LASER over checkpoints; one arithmetic W_E edit): both hit a floor, uninformative.
- Overall: 1-2 layer transformers, widths 128-512, modular arithmetic only. Nothing shown at LLM scale or on non-arithmetic tasks.


########## SLIDE 14 h5a4ca5dda51ec545_0_41
SLIDE TEXT: QUESTIONS?
--- NOTES (0 words)

########## SLIDE 15 appx_div
SLIDE TEXT: Appendix
--- NOTES (0 words)

########## SLIDE 16 appx_1
SLIDE TEXT: Appendix: cut-then-train, share of runs not yet grokked
--- NOTES (142 words)
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Cut-then-train, share of base runs not yet grokked (wd 1 and 3, seeds 0-2)
  - This graph shows what happens if you cut W_U or W_out at 0.5 or 0.8 of the grok step, keep training, and track what share of the 6 base runs has not yet grokked, vs the restart.
  - Here we see that from 0.5 the W_U cuts beat the restart in 5/6 and 6/6 runs, W_out in 4/6; median share of remaining time saved 0.18-0.24 from 0.5 and 0.32-0.53 from 0.8 (figure_inferences.md, cut_train.md). No random control on this figure.
  - Which means: ___
  - Data supports: cuts plus training speed up the grok, more from 0.8; the random-subspace control (slide 5) shows it is not specific to LASER.



########## SLIDE 17 appx_2
SLIDE TEXT: Appendix: overlap of top singular directions with the circuit
--- NOTES (118 words)
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Overlap of top singular directions with the circuit (laser_timing)
  - This graph shows what happens if you measure how much the top-(2K+1) SVD directions of W_E and W_U overlap the final circuit subspace at every checkpoint.
  - Here we see that overlap is already 0.5-0.88 at some checkpoint before 0.9 of the grok step; after 1.1 it stays above 0.5 in 12/12 (min 0.71 for W_E, 0.64 for W_U). The predicted step at the grok failed (rule 33c).
  - Which means: ___
  - Data supports: LASER's directions approach the circuit gradually through the plateau; LASER's premise holds after cleanup.



########## SLIDE 18 appx_3
SLIDE TEXT: Appendix: straight-line barriers and key-frequency overlap
--- NOTES (77 words)
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Straight-line barriers vs key-frequency overlap
  - This graph shows what happens if you plot each base-to-edited straight-line barrier against how many key frequencies the two ends share.
  - Here we see that the barrier follows key-frequency overlap in 15/18 (narrow).
  - Which means: ___
  - Data supports: ends that use different frequencies are separated by a higher barrier.



########## SLIDE 19 appx_4
SLIDE TEXT: Appendix (post hoc): weight movement from initialization
--- NOTES (105 words)
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Weight movement from initialization (POST HOC, appendix only)
  - This graph shows what happens if you track each matrix's distance from its initial value and its size relative to init over training.
  - Here we see that most matrices are far from init by 0.25 of the grok step; W_E shrinks to about 0.18 of its initial size, so its distance is mostly weight decay.
  - Which means: ___
  - Data supports: distance in weight space only; not the lazy/rich (NTK) change Kumar et al. measure.



########## SLIDE 20 appx_5
SLIDE TEXT: Appendix: settings vs Nanda et al. 2023
--- NOTES (0 words)

########## SLIDE 21 appx_6
SLIDE TEXT: Appendix: method questions and where to look
--- NOTES (0 words)
