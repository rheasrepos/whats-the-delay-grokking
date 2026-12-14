REV B7K92FTBPVUYaw

################ SLIDE 1 p
  [i0] Does LASER mimic “cleanup” during grokking?
  [i1] An interpretability question. How deeply can we understand how a model implements a rule?
  [title_pathplane_cap] one run (seed 3), post hoc
  --- NOTES ---
This graph is the training path on the loss surface (one run, seed 3, post hoc; same figure as the slide-8 path map)
  - This graph shows what happens if you project a model’s run's training path onto the plane of the two directions the weights moved most, and color the plane by training loss (left) and clean test accuracy (right).
  - Here we see that the plane holds 91% of the path's variance; memorized at step 300, grokked at 27,700.
  - Which means that this image is showing us that dots that are closer together indicates a slow down in the training path of getting closer to the optimized solution. 
  - Data supports: a 2-D picture of one run, shown as a teaser; details on slide 8.

does a LASER rank cut do what grokking's cleanup does?


OK BUT REALLYThis graph you’re seeing is the training path of a transformer on the grokking task from nanda et al’s paper, modular addition. As we know, the phenomen of grokking is this appearance of genearlization of a model onto a test set after a period of no improvement of test accuracy for many training generations. So Those accuracy graph looks like this….. Drawon whiteboard, plateau… but thai training path shows something else. That many of the training steps are dedicated to this slow little drift and turn in training… can we figure out where that slowdown comes from?? ONe idea i had when we were reading the grokking and laser papers in class 



################ SLIDE 2 h5a4ca5dda51ec545_0_0
  [h5a4ca5dda51ec545_0_1] REVIEW: GROKKING
  [h5a4ca5dda51ec545_0_10] LASER
  --- NOTES ---
===== SAY: your story, ideas and questions =====

Was another idea we read about later in the qwuarter—- 'emergence is a mirage' (Schaeffer et al. 2023) and how grokking relates to it and whether or not LASER could explain something like excluded loss…. 

SO> TO REVIEW. 
- FOR GROKKING Nanda et al. found the circuit a 1-layer transformer uses for addition mod 113, so this small task comes with a known answer to check against which helped scope the project. 
- LASER: after training, replace one weight matrix with its top-k singular directions (drop the small ones), with no retraining.


The connection I saw was that Both papers have an idea or concept of “cleanupi”: Nanda's cleanup phase is represented by weight decay removing the memorization after the circuit forms

and LASER was dropping the small singular directions, which seemed like cleanup in its own way. 


SO THE first wuqesiotn, is are these two kinds of cleanup the same, do they do similar things, and can one help the other?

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

[BACKUP - Claude, Dec 13] The class's three framing questions (week 1 slides, 1-Intro.pdf: 'Questions in our mind'):
1. What did it teach us about deep learning?
2. Did it change how models are trained? If yes, how?
3. At what scale?
Facts you can answer them with (the answers themselves are yours):
1. Rank cuts do not do the cleanup (0/12) and their speedup matches a random subspace; projecting W_E onto any Fourier basis saves 75-98% of the restart's time; wrong frequencies work too (54/54).
2. In this task, a recipe without hindsight (trigger and K fixed on seeds 0-2) transfers to new seeds and settings. But the basis could not be found from training data (rule 23): you need to know the algorithm. No change to training outside modular arithmetic is shown.
3. Small: 1-2 layers, widths 128/256/512, p = 97 and 113, n = 111 and 115. At 20% data only the recipe groks (3/3); at 15% nothing groks. Pythia-160m hit a floor (uninformative).

THIS SHOULD PROB GO IN INITIAL CONCLUSION SLDIE?????

Figures: presentation_figures/s02_grokking_summary_fig1_training.png, s02_grokking_slide_circle_UNCHECKED.png
- Plateau figure: seeds 0-2, p = 113, 30% of pairs. Dashed line = CLEAN grok (fixed Dec 12): steps 17,897 / 14,637 / 20,602 (seed 1 used to show 14,346, the old all-pairs cutoff).
- Orange line sits near 0.27 because of commutativity: held-out pairs whose swap (b, a) was trained are right. Clean pairs (swap also held out) stay near 0 (check-in; noted by He et al. 2026).
- Memorization (train acc >= 0.99) at about step 400-500, grok at 14k-21k: memorizing takes about 3% of the time to grok.
- Borrowed from Nanda et al. 2023: addition mod 113, 30% of pairs, 1-layer transformer (d = 128, 4 heads, 512 MLP neurons), full-batch AdamW, lr 1e-3, weight decay 1, 40,000 steps. Different: init, trainable biases, float32. Exact Nanda setup gives the same pattern (v9_nanda_match.md). Added: weight decay 0.3 and 3, p = 97, clean test split.
- Grokking itself is background (Power et al. 2022), not a finding.
- slide_circle: W_E rows of one checkpoint on the cos/sin plane of frequency 29; a = 10, b = 30, a + b = 40 marked. NOT checked against its script.
- LASER (Sharma, Ash & Misra 2023): replace one matrix by its top-k singular directions, no retraining; layer and rank chosen on validation data.



################ SLIDE 3 h5a4ca5dda51ec545_0_11
  [h5a4ca5dda51ec545_0_12] METHOD:
  --- NOTES ---
===== SAY: your story, ideas and questions =====
DO I NEED THIS SLIDE? OR SHOULD I J UST DEFINE THEM AS I TLAK? AND MOVE THIS TO APPENDIX? IS THE SHEMATIC ON THIS PAGE GOOD? FOLD THIS INTO OTHER SPEAKRE NOTES? 
[Rhea's story, dictated Dec 13; wording tightened by Claude]
- Setup: I took Nanda et al.'s grokking setup (same task: addition mod 113, 30% of pairs for training) and borrowed LASER for rank cutting.
- Definitions I'll use:
  - Clean pairs: test pairs (a, b) whose swap (b, a) is also not in the training set.
  - T: training steps from a cut or edit until clean test accuracy first reaches 0.95.
  - Cut: replace one matrix (W_U, W_out or W_L) with its top-k singular directions at a checkpoint, no retraining.
  - Uncut: the same checkpoint, unchanged.
  - Cut-then-train: cut with LASER at a checkpoint, then keep training from the cut weights.
  - Restart: keep training from the same checkpoint with no cut (the baseline).

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: precise definitions]
- Model: a 1-layer transformer (Nanda's architecture: d_model 128, 4 heads, 512 MLP neurons). Not an LLM, not a standalone MLP.
- W_E: the token embedding; one row per input number a = 0..p-1 (128 entries each). The '=' row is never edited.
- Frequencies: Fourier frequencies over W_E's rows (the number line): frequency k = the pair cos(2 pi k a / p), sin(2 pi k a / p), k = 1..(p-1)/2.
- Key frequencies: the K frequencies the finished run's neurons use (read at the last checkpoint = hindsight).
- Key part of W_E: W_E's piece along the cos/sin patterns of the key frequencies (2K directions in number space).
- Random part: W_E's piece along 2K random directions in the same number space (same size, not Fourier).
- Hold = reset that piece to its starting value after every training step. Zero = set it to 0 and keep it at 0.
- Edit = project W_E's rows onto the constant plus the cos/sin of its top-K frequencies at that checkpoint, then keep training.

[BACKUP - Claude, Dec 13: facts and corrections only]
Figures: none (definitions).
- Clean test pairs: held-out pairs whose swap (b, a) is also held out.
- T = training steps from an edit until clean test accuracy first reaches 0.95. t_mem = first step with training accuracy >= 0.99.
- Share of the restart's time saved = 1 - T_edit / T_restart (notes/pct_speedups.md).
- Controls: restart from the same checkpoint (no edit), random subspace of the same size, shrink to the same norm, wrong frequencies.
- Every test written in notes/pipeline.md before it ran; experiment freeze since Dec 3 except approved post hoc views.
- Replays move T by 0, 50, 20 and 210 steps (Mac GPU float noise, not bitwise); your Dec 12 reading: no main claim changes.



################ SLIDE 4 hcb20c171f5e4048_0_0
  --- NOTES ---
WHY IS THIS SLIDE IMPORTANT IS IT IN THE RIGHT PLACE FOR WHERE ITS RESULT IS EXPLAINED


################ SLIDE 5 h5a4ca5dda51ec545_0_5
  [h5a4ca5dda51ec545_0_6] What can changing rank of matrices tell us about how a network learns? What properties of an algorithm or a solution does the rank of a matrix hold in the network?
  --- NOTES ---
===== SAY: your story, ideas and questions ===== (THIS SHOULD PROB BE SLIDE 3, RIGHT? NO? )
OR MAYBE SPEAKER NOTES FROM LAST SLIDE BELONG ON EHRE??? 
- LASER gives us a tool: change the rank of one matrix in a transformer and see what happens. What does that tell us for interpretability?
- Idea: use LASER to study grokking, not only after training but during it. (This is what the project does: the cut is applied at every checkpoint.)
- Hope: learn what the rank of a matrix really means for the solution, and what these variables in our models mean in practice.
- These graphs: LASER run on the grokking task at every checkpoint, with the rank picked on validation data.

- What can changing rank of matrices tell us about how a network learns? What properties of an algorithm or a solution does the rank of a matrix hold in the network? Maybe also add barlow figure here
  Matbe also add weight movement png.

===== GRAPH-BY-GRAPH SCRIPT =====

[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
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

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude: suggested chronological order for the panels; facts only, the reading is yours]
1. Memorization (dotted line, about step 400-500): training accuracy 1, clean accuracy near 0.
2. Plateau: clean accuracy flat; cut and uncut both near 0. Meanwhile the internal measures (panel 3) are already moving: rest share starts falling at a median 0.58 of the grok step (0.37-0.90), before clean accuracy rises in 12/12 (uses final keys = hindsight).
3. Near the grok: the cut falls behind from about 0.9; panel 4 shows the measures changing fastest here (Fourier concentration of W_E and W_U spike within 2 checkpoints of the grok in 6/6 held-out runs; effective rank of W_L 4/6).
4. After the grok: uncut reaches 1; cut keeps about 0.2-0.8; the rank picked on validation is 15-25, above 2K = 8.
5. Right figure (your own): the same rest share and effective rank of W_L, 12 runs aligned to the grok step.
- Definitions to say once: cut = one matrix replaced by its top-k singular directions at that checkpoint, no retraining; uncut = same checkpoint unchanged; rest share = fraction of the MLP's logit signal carried by non-circuit neurons; effective rank = exp(entropy of normalized singular values); Fourier concentration = share of a matrix's non-constant energy in its 5 strongest frequencies (current checkpoint only).

[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figure: presentation_figures/s03_rank_laser_2K_one_run.png (one run, seed 0; relabeled Dec 13)
- Top: W_U, W_out, W_L cut to rank 2K = 8 at every checkpoint, no retraining. Through the plateau cut and uncut are both near 0; from about 0.9 of the grok step the cut falls behind; after the grok the cut keeps only about 0.2-0.8.
- At 0.5 of the grok step the rank-2K cut drops TRAINING accuracy from 1.000 to a median 0.12 (W_U), 0.25 (W_out), 0.30 (W_L); all-pairs test accuracy from about 0.27 to 0.03-0.09 (pipeline.md Nov 17).
- Second panel: the rank picked on validation sits around 15-25 for W_out and W_L, above 2K. Best rank is above 2K in 12/12 runs (recompute_k.md). (An earlier '8-24, 6 of 8' line was mine, not a finding.)
- Why you expected it to work (proposal): W_L = W_U W_out is about rank 10 in Nanda's circuit; weight decay on the two factors penalizes the product's nuclear norm (Srebro et al. 2004), so cleanup might be gradual rank reduction. The nuclear-norm link assumes an L2 penalty; AdamW's decay is applied separately, so it is approximate.
- Weight movement figure: registered APPENDIX ONLY (post hoc, Dec 12). If you put it here, say it is post hoc.



################ SLIDE 6 h5a4ca5dda51ec545_0_21
  [h5a4ca5dda51ec545_0_22] INITIAL CONCLUSION
  --- NOTES ---
- My first reading of cut-then-train was "cuts help cleanup". That led to the norm-matched controls, which showed the speedup is not LASER-specific (idea_lineage #4).
- I ran a lot of experiments; these four figures are the most important for the LASER question.
- Aligned average: all 12 base runs aligned to the grok step, so you can see the training dynamics before the grok in every run: clean test accuracy, accuracy added by the cut, rest share, and so on.
- Neuron redundancy (explore and held-out runs): one of the more surprising results. I predicted it would fall at the grok; it rises in 12/12.
- Cut-then-train: steps saved vs the restart, for each start point and each matrix cut.
- Rest share for each of the 12 runs: uncut (at 0.8 of the grok step), after the rank-2K cut, and at the end of training.
- Answer: a LASER cut does not do what cleanup does (rest share moves halfway in 0/12). It helps somewhat when you keep training, but that is not specific to LASER: a random subspace of the same rank does as well. Shrinking the weights to the same norm does not (0/6). So the speedup is not about LASER's directions.
- Why 2K: each key frequency needs a cos and a sin direction, so Nanda's circuit has rank about 2K (K = 3-4 key frequencies, 2K = 6-8). Ranks 4-24 were all tested; the rank picked on validation data is never below 2K and is above 2K in 12/12 (recompute_k.md).
- Transition: cleanup did not come from the cut. Next: what moved during the plateau (open search), which led to the W_E edit.

Maybe an observations is holdzero.png

[Moved from the slide, Dec 14 cleanup: your working notes, kept here]
- The loss landscape graph that shows that the restart and the edited run dont reach teh optimoum in the same amount of time? 
  
  Which nanda laser curves to use? 
  
  My gel elecctorpheoresis figures are als interesting whre should they go 
  
  I dont know what pathplan contour is 
  
  Post cut trace also has some aligned spieks
  The biggest change in rest share seems improatn in a lot of these graphs? 
  And drop in effective rank of 2L

===== GRAPH-BY-GRAPH SCRIPT =====

[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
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

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: answers to the questions on this slide; facts only]
- 'Loss landscape graph showing the restart and the edited run don't reach the end in the same time': no figure shows both runs on a landscape. The path map is ONE base run, no edit. The time difference is in report_actII and two_timescale (T); how the two endpoints relate is bezier51 (connected by a low-loss curve, a barrier on the straight line). A figure with both paths would be a new post hoc analysis (would need registering first).
- 'Which Nanda LASER curves?': nanda113_f03_s0-2 *_laser(_curves).png come from your exact-Nanda-setup check (v9_nanda_match.md): same pattern (rest share 0/3, cut-then-train 5/6 cells), and those runs grok sooner (7,539 / 8,170 / 17,897 clean). Backup only: they were never restyled (no plain names).
- 'Gel electrophoresis figures': if you mean the open-search spike plots (rows of ticks), they go on the next slide (W_E edit bridge). If you mean the per-pair loss heatmap, slide 8.
- 'I don't know what pathplan contour is': a 2-D slice of the training-loss surface for one run; axes = the two directions the weights moved most; dots = checkpoints. Notes on slide 8.
- 'Post cut trace has aligned spikes': postcut_trace = first 1000 steps after the W_E edit, every 100 steps, descriptive. tf_s0: clean acc 0.03 -> 0.97 by 300 steps; Fourier concentration of W_U 0.20 -> 0.59 and effective rank of W_L 47 -> 30 by 700 steps (postcut_trace.md). It is a Results figure (slide 7).
- 'Biggest change in rest share' and 'drop in effective rank of W_L': see the facts below.

[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figures: s05_conclusion_a_rest_share.png, s05_conclusion_b_cut_then_train.png, s05_conclusion_c_aligned_average.png, s05_conclusion_d_neuron_redundancy_barlow.png
- holdzero is a Part 3 result about the edit: it belongs on Results.
- Rest share: the rank-2K cut moves it halfway to its end-of-training value in 0/12 runs; in some runs the cut raises it (neuron_q3.md).
- Rest share over training (transition_windows.md, 12 runs): starts falling at a median 0.58 of the grok step (0.37-0.90), halfway at 0.88, done at 1.00; it starts before clean accuracy rises in 12/12. It uses the final key frequencies (hindsight).
- Cut-then-train: saves a median 18-53% of the time the restart still needs, per cell; slower in 2 of 36 runs (notes/pct_speedups.md). A random subspace of the same rank does as well (cut sooner than random 0/6 at 0.8); shrink to the same norm never beats the restart (0/6) (v14_norm_control.md). Sign test: Holm-adjusted p = 1.0.
- Aligned average: validation-picked cuts add >= 5 points before the grok for W_out 12/12, W_U 12/12, late (lead 0.04-0.42 of the ALL-PAIRS grok step). W_U gains +6.9 to +22.5 points (v6); median peak about 12. No cut reaches 0.95 more than one checkpoint early (2/12 one checkpoint early).
- Effective rank of W_L falls gradually, then sharply near the grok.
- Neuron redundancy (barlow_r.md): your prediction was that it FALLS at the grok: failed; it rises in 12/12. R about 0.021 at memorization, 0.037-0.062 at the grok, up to 0.111 later; its largest spike is near the grok in only some runs (held-out 0/6). Do not say it 'jumps 3x at grokking'.



################ SLIDE 7 h5a4ca5dda51ec545_0_16
  [h5a4ca5dda51ec545_0_17] OBSERVATION -> W_E EDITS -> can we causally intervene to test if they are important in forming the solution to a known problem?
  --- NOTES ---
===== SAY: your story, ideas and questions ===== CAN WE PUT ARROWS ON THIS SLIDE OT IMPT PARTS OF TH EELECTROPHORESIS GRAPH? 

- The question that started the open search: "do spikes across all measures line up with the grok?" (idea_lineage #7)
- My reading of the spike plot: "description, not mechanism."
- I see the spike plot as a gel-electrophoresis-type figure (bands = where each measure moves), and the W_E edit on the next slide as the causal test of what it shows.
- Questions that led to the gradient-share figure: is the low-loss valley the Fourier valley; how close are trained weights to the algorithm; does gradient descent push toward the circuit? (idea_lineage #18)
- I also asked about slow, gradual measures, not just big jumps (answered in the facts block below: overlap, rest share and circuit fraction pass halfway before clean accuracy).
f- Initial conclusion: a LASER cut followed by training does speed up grokking, but the speedup is not specific to LASER, so LASER is not the same as grokking's cleanup.
- So LASER is part of a broader speedup that any same-rank subspace gives. What is that speedup?
- After the midterm check-in I started editing the embeddings. What led there (all logged in pipeline.md, Nov 16-17):
  1. Norm-matched controls (TA's check-in feedback): a random subspace of the same rank speeds things up as much as the LASER cut; shrinking to the same norm does not (0/6).
  2. Open search: about 48 measures at every checkpoint of 12 runs, explore/held-out split. Held-out runs: Fourier concentration of W_E 6/6 and of W_U 6/6 change fastest at the grok; effective rank of W_L 4/6. Weight size, weight-decay term, gradient norm and biases 0/6. My reading: description, not mechanism.
  3. My proposal had said a null result would mean memorization lives upstream of W_L, in the embeddings.
  4. That evening: first W_E edit registered (project W_E onto the constant plus its top-K frequencies, then keep training), against a random-subspace control.
- The spike figure (rows of ticks) is where I explored what could be behind the speedup: the Fourier structure of the embedding changed fastest right at the grok.
- So I tested it by intervening: edit the Fourier structure of W_E directly, keep training, and measure how fast the model generalizes (T), against controls (restart, random subspace, wrong frequencies).

[Moved from the slide, Dec 14 cleanup: your working notes, kept here]
- OBSERVATIONS -> W_E EDITS Instead??? What about the training dynamics that we were recognizing – can we causally intercvent to test f thye are improtnat in forming the oslutoin to a problem?  (copied from the slide title; title left until you approve a new one)

===== GRAPH-BY-GRAPH SCRIPT =====

[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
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

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: slow, gradual measures and Nanda's progress measures; facts only]
- The spike test only looks at each measure's biggest jump. Gradual measures (progress_alignment.md, exploratory, hindsight): median point where each is halfway through its change, as a fraction of the grok step: overlap with the circuit's 2K directions 0.78, rest share 0.84, circuit fraction 0.90, clean accuracy 0.96, effective rank of W_L 0.96. Circuit measures pass halfway before accuracy in most runs.
- Rest share starts falling at a median 0.58 of the grok step, before clean accuracy rises in 12/12 (transition_windows.md).
- LASER's top directions move toward the circuit gradually through the plateau; the predicted step at the grok failed (laser_timing.md, rule 33c). After the grok, overlap > 0.5 in 12/12.
- The gradient on W_E shifts gradually toward the circuit subspace during the plateau (grad57.md).
- All of these need the final key frequencies (hindsight). The no-hindsight onset (10% change) fired at 0.02-0.15 for almost every measure: too sensitive.
- Nanda et al.'s progress measures (restricted and excluded loss; check exact definitions in the paper) use the final circuit's key frequencies to show the circuit forming gradually in the plateau and cleanup after. Rest share, overlap and circuit fraction are progress measures in the same spirit, with the same hindsight limit. A no-hindsight one was tried and failed (rule 33c).

[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figures: s06_to_WE_edit_open_search_CODE_NAMES.png, s06_to_WE_edit_b_gradient_share_grad57.png
- Open search (Nov 17): about 48 measures at every checkpoint, no training; held-out test written before it ran (pass = 4/6 runs spiking within 2 checkpoints of the grok). Pass: Fourier concentration of W_E 6/6, of W_U 6/6, effective rank of W_L 4/6. Fail: weight size of W_U 0/6, gradient norm 0/6, bias norms 0/6, weight-decay term 0/6. Your recorded reading: 'description, not mechanism'.
- That evening you registered the first W_E edit (rule 19). Also on Nov 17: the random subspace matched the W_U cut (rule 18), and your proposal had said a null would mean 'memorization lives upstream of W_L, in the embeddings'.
- The spike figure's rows are code names (four/w_e = Fourier concentration of W_E; notes/measure_names.md).
- grad57 (descriptive; uses the final keys = hindsight): share of the gradient on W_E inside the final circuit subspace is ABOVE the random baseline throughout and rising (e.g. tf_s3: 0.082 at 0.1, 0.173 at 0.8, baseline 0.062), then 0.43-0.62 at the grok. Not 'near baseline'; it does not explain why the plateau is long.



################ SLIDE 8 h5a4ca5dda51ec545_0_26
  [h5a4ca5dda51ec545_0_27] FINAL RESULTS
  --- NOTES ---
===== SAY: your story, ideas and questions =====

- Hold/zero came from my questions: "Are these things tied or just correlations?" (hold), then "isn't the point to see if it's necessary? so it's an ablation" (zero) (idea_lineage #19, #21).
- My reading, stated BEFORE the results (Dec 4): if key-zeroed runs grok on other frequencies, then "these particular frequencies are not necessary; some Fourier circuit is." Result from 0.8: slower in 6/6, and the runs grok on other frequencies (0 of the zeroed keys). That is the branch I predicted.
- Dec 13 I read hold/zero as "any removal helps." Data limit: removing a RANDOM part early (0.25) was faster in 6/6, but zeroing the KEY part at 0.8 was slower in 6/6. So "early random removal helps" fits; "any removal always helps" does not.
- Re-init test (rule 24, 0.5 start): my reading "the delay lives mainly in W_E." Trained uncut W_E + everything else re-initialized groks in 290-4,560 steps vs 3,805-20,602 from scratch (4-43x, 6/6; counts only steps after the re-init).
- I asked: does editing mid-training matter, and what is new if it brings no extra benefit? Facts: Hampton et al. 2026 edit at init (Sphere + Fourier; Fourier alone gave a modest gain); here the edit is mid-training; total time from step 0 was not compared (future work).

- Say aloud: K here is different from the rank slides. Here K = the number of frequencies the edit keeps, chosen from W_E at that checkpoint (2-6). There K = the key frequencies of the finished circuit (3-4).

===== GRAPH-BY-GRAPH SCRIPT =====

[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* 1. Edit vs controls
  - This graph shows what happens if you take W_E at 0.25, 0.5 or 0.8 of the grok step, project its token rows onto K Fourier frequencies plus the constant, and keep training.
  - Here we see that own frequencies grok in 130-610 steps vs 650-21,150 for the restart (75-98% of the restart's time saved); wrong frequencies are nearly as fast; a random subspace is slower.
  - Which means: ___
  - Data supports: the Fourier structure, not just any change to W_E, shortens the plateau.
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

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: hold/zero by condition, % longer than the restart (median); pct_speedups.md, v57z_rule57F.md]
- Random part zeroed from 0.25: -41 to -7% (-28%), faster in 6/6. From 0.8: -27 to +28% (about -8%), mixed.
- Key part zeroed from 0.25: -21 to +35% (+4%), mixed. From 0.8: +59 to +221% (+111%), slower in 6/6; runs grok on other frequencies (0 of the zeroed keys).
- Key part held from 0.25: +1 to +48% (+33%), 1 run never groks. Random part held: +1 to +5% (+3%), about the restart.
- Data supports: early removal of a random part helps, and the network does not need those particular frequencies. Not: 'any removal always helps'.

[BACKUP - Claude, Dec 13: what the Fourier edit shows; facts, the reading is yours]
- Structure, not size: median share of the restart's time saved at 0.25 / 0.5 / 0.8 = own frequencies 97 / 96 / 90%, wrong frequencies 96 / 93 / 87%, random subspace of the same size 58 / 74 / 79% (pct_speedups.md). A full-rank shrink to the same norm: Fourier sooner in 6/6 (rule 30).
- Which frequencies matters less: own only 1.2-2.1x faster than wrong at 0.25 and 0.5. Outline: 'the basis does most of the work'.
- The circuit forms on the frequencies the edit kept: wrong-frequency runs edited at 0.25 grok with those frequencies and 0 of the original keys (freq47.md); final keys inside the kept set 1.00 at 0.25 and 0.5, 0.50 at 0.8.
- Not shown: that the model's own learned frequencies cause grokking.
- Prior work: Hampton et al. 2026, random frequency sets at INIT give a similar speedup; this extends it to mid-training edits (lit_novelty_nov27.md).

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



################ SLIDE 9 h5a4ca5dda51ec545_0_31
  [h5a4ca5dda51ec545_0_32] OTHER INTERESTING OBSERVATIONS
  --- NOTES ---
===== SAY: your story, ideas and questions =====

[Rhea's ideas and questions, Dec 14 collection: Claude's paraphrase of what she said in our Q&A]
- Path map questions: is a rank cut like giving the ball on the path extra acceleration? Or is the third direction (off the plane) an extremely deep valley? Facts: no cut or edit is drawn on this plane (one run, no edit); checkpoints sit a median 0.27 of their distance off the plane; the plane holds 91% of the path's variance. Neither idea is tested here.
- Mode connectivity question: if random and wrong frequencies work, are there multiple generalizing solutions? Facts: base runs end on different keys by seed (e.g. [5, 18, 27, 48], [11, 20, 35], [40, 41, 51, 54]); wrong-frequency edits grok on the frequencies they were given; base and edited ends are joined by a low-loss curve.

[Rhea's framing, dictated Dec 13; wording tightened by Claude]
- These are not part of the main result; they are things I found interesting while analyzing the training dynamics.
- [Claude: status of each] Path map and per-pair heatmap: exploratory, post hoc, one run. Mode connectivity: registered before running (rule 51), but descriptive, no main claim rests on it.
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

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: facts and corrections only; readings are yours]
Figures: s08_observations_a_path_map.png, s08_observations_b_heatmap.png, s08_observations_c_mode_connectivity.png
- Path map (one run, seed 3, post hoc): a 2-D slice of the training-loss surface; axes = the two directions the weights moved most; holds 91% of the path's variance; checkpoints sit a median 0.27 of their distance off the plane. Memorized at step 300, grokked at 27,700, end 30,000. 'Slow drift' is a reading.
- Heatmap (same run): every pair's loss at every checkpoint. Clean pairs stay high, then drop together. Training-loss spikes start at about 26,800 (BEFORE the grok at 27,700), then about 28,500 and 29,600.
- Mode connectivity: straight lines between a base run's end and its edited end cross a barrier; a fitted curve stays near zero loss for every pair (rule 51). Straight-line barrier follows key-frequency overlap in 15/18 (narrow). Check-in: starting from a cut checkpoint is no closer to where training ends (barrier same or higher in 7/8 cells).
- Mirage (Schaeffer et al. 2023): the cut-then-train result holds at every threshold from 0.5 to 0.99 (mirage_checks.md); grokking here is a jump over training time, not model scale.
- bezier51 redrawn Dec 14; the right panel's two end tick labels were relabeled in the image to 0.61 and -0.03 (cosmetic).



################ SLIDE 10 h5a4ca5dda51ec545_0_46
  [h5a4ca5dda51ec545_0_47] FUTURE WORK/seeded directions
  [h5a4ca5dda51ec545_0_48] Which tasks does Fourier structure speed up? Each is a test of a structure guess (registered before running):
Subtraction mod p: number-order Fourier (prior work's method mostly fails here)
Division mod p: discrete-log Fourier, as for multiplication
a² + b², a² + ab + b² mod p: which basis wins?
S5 permutations (not commutative): group representations, not plain Fourier
Sparse parity: Walsh–Hadamard, Fourier over bits
Also: Fourier-initializing W_E from step 0 vs editing mid-training, total training time
  --- NOTES ---
===== SAY: your story, ideas and questions =====

[Rhea's ideas, Dec 14 collection: Claude's paraphrase]
- Check which problems are solvable with a Fourier structure, maybe unexpected ones (the list on the slide), including division.
- Init vs mid-training: does editing mid-training save total time compared with Fourier at init?
- "Did we even try LASER in an LLM?" (idea_lineage #17): Pythia-160m hit a floor, uninformative.

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: facts only]
- Lazy -> rich (Kumar, Bordelon, Gershman & Pehlevan, arXiv 2310.06110): not tested here. Weight movement (appendix, post hoc): most matrices are far from their initial values by 0.25 of the grok step; W_E shrinks to about 0.18 of its initial size, so its distance is mostly weight decay. Distance in weight space, not the NTK change they measure.
- Basis from data: both selectors failed (rule 23).
- Pythia-160m: floor, uninformative.
- Closest prior work: Minegishi et al. arXiv 2310.19470 (grokked tickets; 'not due solely to reduced weight norms').



################ SLIDE 11 h5a4ca5dda51ec545_0_36
  [h5a4ca5dda51ec545_0_37] QUESTIONS?
  [h5a4ca5dda51ec545_0_38] Use known structure to speed training: project/cut W_E onto a known structure (here Fourier) to shorten the plateau.
- Maybe useful to automate solving problems where the circuit is already known; does it speed things up in any setting?
- My own counter-question: why train a model on a rule we already know? Could this instead be used for Fourier discovery or algorithm discovery?
- Facts for that: finding the basis from training data failed (rule 23); for multiplication the working basis (discrete log) came from knowing the group structure.
  --- NOTES ---

[BACKUP - Claude, Dec 13]
Avoid words stronger than the data: 'mechanism', 'causal', 'explains why the plateau is long', 'removes the toy-setting objection'. The interpretations are yours to make.



################ SLIDE 12 h5a4ca5dda51ec545_0_51
  [h5a4ca5dda51ec545_0_52] OPEN QUESTIONS
  [h5a4ca5dda51ec545_0_53] [Rhea's open questions, Dec 14 collection: Claude's paraphrase]
- Are there multiple generalizing solutions, if random and wrong frequencies work?
- Does a mid-training edit matter if Fourier at init does as well?
- Could the edit be turned around for algorithm or Fourier discovery, when we do not know the rule?
  --- NOTES ---
===== SAY: your story, ideas and questions =====

[Rhea's open questions, Dec 14 collection: Claude's paraphrase]
- Are there multiple generalizing solutions, if random and wrong frequencies work?
- Does a mid-training edit matter if Fourier at init does as well?
- Could the edit be turned around for algorithm or Fourier discovery, when we do not know the rule?

===== BACKUP: facts for questions (Claude) =====

[BACKUP - Claude, Dec 13: your open decisions]
K defined twice; how strongly to state the plateau claim; the 'two rising curves' reading; the null progress measure (rule 33c failed); novelty vs Jeong et al. 2026; the stats bar (3 of 41 counts survive Holm); hold/zero at 0.25 vs 0.8.



################ SLIDE 13 h5a4ca5dda51ec545_0_56
  [h5a4ca5dda51ec545_0_57] RECAP
  [h5a4ca5dda51ec545_0_58] 1. What did it teach us about deep learning?
2. Did it change how models are trained? If yes, how?
3. At what scale?
  --- NOTES ---
===== SAY: your story, ideas and questions =====

[Moved from the slide, Dec 14 cleanup: your working notes, kept here]
- THREE QUESTIONS FROM EACH CLASS
  
  WHat does this tell us about how models learn
  What scale… 
  Etc…..

===== BACKUP: facts for questions (Claude) =====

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

[BACKUP - Claude, Dec 13] Repeat the class's three questions (1-Intro.pdf) with your one-line answers:
1. What did it teach us about deep learning?
2. Did it change how models are trained? If yes, how?
3. At what scale?
Facts behind each are in slide 2's notes. The answers are yours.



################ SLIDE 14 appx_div
  [appx_div_t] Appendix
  --- NOTES ---


################ SLIDE 15 appx_1
  [appx_1_t] Appendix: cut-then-train, share of runs not yet grokked
  --- NOTES ---
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Cut-then-train, share of base runs not yet grokked (wd 1 and 3, seeds 0-2)
  - This graph shows what happens if you cut W_U or W_out at 0.5 or 0.8 of the grok step, keep training, and track what share of the 6 base runs has not yet grokked, vs the restart.
  - Here we see that from 0.5 the W_U cuts beat the restart in 5/6 and 6/6 runs, W_out in 4/6; median share of remaining time saved 0.18-0.24 from 0.5 and 0.32-0.53 from 0.8 (figure_inferences.md, cut_train.md). No random control on this figure.
  - Which means: ___
  - Data supports: cuts plus training speed up the grok, more from 0.8; the random-subspace control (slide 5) shows it is not specific to LASER.




################ SLIDE 16 appx_2
  [appx_2_t] Appendix: overlap of top singular directions with the circuit
  --- NOTES ---
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Overlap of top singular directions with the circuit (laser_timing)
  - This graph shows what happens if you measure how much the top-(2K+1) SVD directions of W_E and W_U overlap the final circuit subspace at every checkpoint.
  - Here we see that overlap is already 0.5-0.88 at some checkpoint before 0.9 of the grok step; after 1.1 it stays above 0.5 in 12/12 (min 0.71 for W_E, 0.64 for W_U). The predicted step at the grok failed (rule 33c).
  - Which means: ___
  - Data supports: LASER's directions approach the circuit gradually through the plateau; LASER's premise holds after cleanup.




################ SLIDE 17 appx_3
  [appx_3_t] Appendix: straight-line barriers and key-frequency overlap
  --- NOTES ---
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Straight-line barriers vs key-frequency overlap
  - This graph shows what happens if you plot each base-to-edited straight-line barrier against how many key frequencies the two ends share.
  - Here we see that the barrier follows key-frequency overlap in 15/18 (narrow).
  - Which means: ___
  - Data supports: ends that use different frequencies are separated by a higher barrier.




################ SLIDE 18 appx_4
  [appx_4_t] Appendix (post hoc): weight movement from initialization
  --- NOTES ---
[Claude, Dec 13: graph-by-graph script. 'Which means' is yours to fill; the 'data supports' line is the limit]
* Weight movement from initialization (POST HOC, appendix only)
  - This graph shows what happens if you track each matrix's distance from its initial value and its size relative to init over training.
  - Here we see that most matrices are far from init by 0.25 of the grok step; W_E shrinks to about 0.18 of its initial size, so its distance is mostly weight decay.
  - Which means: ___
  - Data supports: distance in weight space only; not the lazy/rich (NTK) change Kumar et al. measure.




################ SLIDE 19 appx_5
  [appx_5_t] Appendix: settings vs Nanda et al. 2023
  --- NOTES ---


################ SLIDE 20 appx_6
  [appx_6_t] Appendix: method questions and where to look
  --- NOTES ---


################ SLIDE 21 h5a4ca5dda51ec545_0_41
  --- NOTES ---

