# src/ index

Generated from each script's own docstring (first paragraph) on Dec 2. The full definitions are in the
docstrings; the rules are in `notes/pipeline.md`; the verdict table is `notes/project_status.md`.

Core: `train.py` (training and every weight edit, `apply_cuts`), `model.py`, `data.py`, `groups.py`.
Plans (`*_plan.py`) print the commands that `run_v*.sh` executes. Summaries (`v*_summary.py`) turn finished runs into `notes/`.

| script | what it does |
|---|---|
| `agree52.py` | Rule 52 (Dec 1; DESCRIPTIVE): prediction agreement between a LASER-style cut of W_U and the key-frequency restriction. python src/agree52.py # the 12 base runs -> notes/agree52.md (torch; run on the Mac) |
| `aligned_fig.py` | Two descriptive figures from saved outputs (no new metric; EXPLORATORY presentation, Nov 17). python src/aligned_fig.py figures/aligned_average.png Event-aligned average: every run aligned at its clean grok step (x = step / t_gen)... |
| `all_measures_fig.py` | All existing measures on one time axis per run (descriptive figure; no new metric, nothing is recomputed). |
| `barlow_r.py` | Rule 26 (Nov 22): Barlow-style neuron redundancy R across training. |
| `bezier51.py` | Rule 51 (Dec 1; DESCRIPTIVE): curved mode connectivity (Garipov et al. 2018) on the rule-43 lines. Saved checkpoints only; the only optimisation is of the curve's middle point. Needs torch (run on the Mac). |
| `checkin_figs.py` | Two descriptive figures for the check-in, from saved outputs only (no new metric): figures/checkin_rule15.png rest share at 0.8 t_gen per run: uncut, after the rank-2K W_L cut, end of training, with the rule-15 halfway mark (runs/... |
| `const_plan.py` | Rule 32 (v32): is the time from the W_E Fourier cut to the grok constant across cut times, on fresh seeds? Prints "name | command" lines for run_v32.sh. python src/const_plan.py |
| `ct_summary.py` | Rule 16 summary: clean-pair grok step after cut-then-train vs the restart control. Writes notes/cut_train.md. |
| `cut_mechanism.py` | EXPLORATORY (added Nov 13 after seeing v6-v8 results, so outside rules 1-16): why does the cut help only late? No training, no new cut grid. Reads checkpoints + laser.npz + recompute_k.npz; writes notes/cut_mechanism.md. Same defi... |
| `cut_train_plan.py` | Rule 16: cut-then-train. Prints one train.py command per condition (run_v8.sh executes them). |
| `data.py` | All (a, b) -> a*b pairs for a group, split into train/test with a fixed fraction. |
| `defect.py` | Helpers kept from the first pipeline: Fourier basis, key frequencies of an embedding, and the linear-action defect. |
| `dynamics_scan.py` | EXPLORATORY training-dynamics scan over every saved run (Nov 24). numpy + matplotlib only; reads metrics.npz/config.json. Thresholds fixed in this docstring BEFORE the first run of this script (chosen to match an earlier project's projec... |
| `export_layers.py` | Layer explorer export (Nov 24): one JSON with every saved checkpoint of the base run, for the 3-D layer viewer. Needs torch (run on the Mac). Reads only saved files of runs/zp113_f03_tf_s0; trains nothing. |
| `figs_report.py` | Report figures (Dec 1; plots of existing results only, no new metric). numpy + matplotlib. python src/figs_report.py # -> figures/report_actII.png, figures/report_transfer.png T = steps from the edit (start step) to the first eval... |
| `filmstrip_fig.py` | Film-strip visualization across training stages (rows) and weight objects (columns) for zp113_f03_tf_s0 (base run + ct16 blind SVD cut + ct15b W_E Fourier cut). |
| `fixed_points.py` | Re-analysis of saved v7 results (no new runs), answering three peer-review points: (a) t_gen measured on CLEAN test pairs (swap not in train), next to the old all-pairs t_gen; (b) cut gains at FIXED points (0.5, 0.8, 0.9, 0.95 of ... |
| `freq47.py` | Rule 47b (Nov 27; analysis of saved checkpoints, no training; DESCRIPTIVE): after a wrong-frequency edit (rule 46), which frequencies does the finished circuit use? python src/freq47.py -> notes/freq47.md (needs torch; run on the ... |
| `freq_after_cut.py` | EXPLORATORY (Nov 19): after the W_E Fourier cut, does the model keep the base run's key frequencies, or switch? Prompted by wd3_s2 (rest share rises to 0.88 at the grok); run on ALL six we_four continuations at start 0.5, plus the... |
| `groups.py` | Finite groups used in the project. Each group exposes: n : order of the group mul(a, b) : index of a*b (vectorized over numpy int arrays) table : (n, n) int array, table[a, b] = a*b name |
| `interp.py` | Q4 (geometry): does a LASER cut land in the same basin that training reaches from the same checkpoint? |
| `interp_summary.py` | v13: barrier results at the neuron-level rank 2K, next to the earlier ones at the old output-axis k*. python src/interp_summary.py # reads runs/<r>/interp.npz (new) and interp_oldk.npz (backup) -> notes/interp_2K.md Barrier = max ... |
| `inventory.py` | What has been tracked, and what has ever been read? numpy only; reads nothing heavier than .npz headers. |
| `jlens48.py` | Rule 48 (Nov 30; EXPLORATORY, descriptive; saved checkpoints only, no training): a J-lens lead in the 2-layer models. python src/jlens48.py # -> notes/jlens48.md, figures/jlens48.png, runs/<run>/jlens48.npz (torch; run on the Mac) |
| `key_check.py` | Detection check: how many key frequencies does each run use? Three definitions, same checkpoints. |
| `keys55.py` | Rule 55c (Dec 2; POST HOC, analysis of saved checkpoints; needs torch, run on the Mac): key frequencies of the composite- modulus base runs. python src/keys55.py # -> notes/keys55.md For zp111_f03_tf_s0-2 (n = 111 = 3 x 37) and zp... |
| `laser.py` | LASER cuts on grokking checkpoints (the SDL experiment). |
| `laser_run_fig.py` | Per-run rank-cut figures, redrawn at the neuron-level 2K (replaces figures/<run>_laser.png and _laser_curves.png, which used the superseded k*). Descriptive only: reads saved outputs, recomputes nothing. |
| `laser_timing.py` | Rule 33c (Nov 23): when does LASER's premise hold? At every saved checkpoint of the 12 base runs, how much of the top singular subspace of W_E (token rows) and of W_U (output-token rows) lies inside the run's circuit subspace? |
| `measures.py` | Training-dynamics lenses, computed on every checkpoint of a run (Z_p only for now). |
| `midpoint_fig.py` | Timing chart from notes/progress_alignment.md (EXPLORATORY, same definitions as src/progress_fig.py). One row per measure, one dot per run: the point in training (step / clean t_gen) where that measure is halfway between its plate... |
| `mirage_checks.py` | EXPLORATORY (Nov 17, outside rules 1-17): do the headline results depend on thresholded accuracy metrics? Motivated by Schaeffer, Miranda & Koyejo 2023 ("Are Emergent Abilities of LLMs a Mirage?"): a sharp, thresholded metric can ... |
| `mode_conn.py` | Rule 43 (Nov 25): does the straight-line loss barrier follow the key-frequency overlap? Replication on the fresh seeds 3-5. Saved checkpoints only; nothing is trained. Needs torch (run on the Mac). |
| `model.py` | Models with size knobs for the model-size sweep. Transformer defaults follow Nanda et al. 2023: 1 layer, 4 heads, d_model=128, d_mlp=512, ReLU, no LayerNorm, learned positional embeddings, readout from the last ('=') position. MLP... |
| `mult_plan.py` | Rule 35 (v35): multiplication Z_113^* with the RIGHT basis. Prints "name | command" lines for run_v34.sh. python src/mult_plan.py |
| `neuron_q3.py` | Rule 15: Q3 at the NEURON level (replaces the withdrawn output-axis Q3). |
| `open_search.py` | EXPLORATORY open search (Nov 17, outside rules 1-18): many per-matrix and per-circuit measures at every saved checkpoint of the 12 base runs. Nothing here is a test; it generates candidate patterns to be written down as a rule and... |
| `open_search_extra.py` | EXPLORATORY add-on to src/open_search.py (Nov 17, Rhea's request): training-objective markers at every saved checkpoint of the 12 base runs. Recomputed from the saved weights; nothing is trained. |
| `open_search_rsa.py` | EXPLORATORY: do the measures move TOGETHER, and is that pattern of togetherness the same across runs? An RSA-style comparison of the measures' dynamics (Nov 17, Rhea's request). |
| `open_search_spikes.py` | EXPLORATORY: where do the spikes of every open_search measure fall, relative to the grok? EXPLORE runs only by default (same split and same guard as src/open_search_summary.py). |
| `open_search_summary.py` | EXPLORATORY: timing of every open_search.npz measure, on the EXPLORE runs only by default. |
| `postcut_trace.py` | Rule 31 (Nov 23): what happens in the first few hundred steps after the W_E Fourier cut? Saved checkpoints only (the ct15b continuations at start 0.5 have one every 100 steps); nothing is trained. |
| `posthoc_checks.py` | Reproduces every number in notes/pipeline.md that was first computed by a one-off command (Nov 19-24) rather than by a saved script. numpy + matplotlib only (no torch); reads saved metrics.npz / config.json / logs / *_trace.npz. |
| `progress_fig.py` | EXPLORATORY (Nov 17; see notes/pipeline.md): every measure rescaled to its own progress, so curves are comparable. python src/progress_fig.py # -> figures/all_measures_progress.png, notes/progress_alignment.md progress = (y - plat... |
| `pythia_edit.py` | Rule 45 (Nov 26, DESCRIPTIVE first try; no prediction): the W_E Fourier edit in a real language model. Pythia-160m at 8 training checkpoints, NO training: replace the input embeddings of the number tokens ' 0' ... ' 98' with their... |
| `rand47_plan.py` | Rule 47a (v47, Nov 27; DESCRIPTIVE, no prediction - Rhea's choice): norm-matched random token projection of W_E at the rule-32 / rule-46 checkpoints, with a DIFFERENT random subspace per base and draw. Prints "name | command" line... |
| `method_plan.py` | Rule 22 (v18): the no-hindsight recipe. Calibrates on the 6 EXISTING base runs, then plans continuations for the 6 NEW base runs (seeds 3-5) using only information available at or before the cut step. |
| `recompute_k.py` | Correction 14: recompute everything that depends on the key-frequency set with the NEURON-LEVEL K (key_check.py). No new training and no new cut grid: reads checkpoints + laser.npz (v7) and writes runs/<name>/recompute_k.npz and n... |
| `rest_after_cut.py` | EXPLORATORY (Nov 18): does the W_E Fourier projection SKIP cleanup or make it happen fast? "rest share" at every saved checkpoint of a continuation (the ct15b_ rerun saves one every 100 steps), with the same definition as src/neur... |
| `robust55.py` | Rule 55a/55b (Dec 2; POST HOC robustness checks on saved metrics; numpy only; nothing trained). python src/robust55.py # -> notes/robust55.md 55a T(x) / T(restart) at the rule-32/46/47a checkpoints (seeds 3-5): own-frequency Fouri... |
| `rule15_time_fig.py` | Rule 15 with training time on the x axis (presentation of saved runs/<r>/neuron_q3.npz; no new metric). python src/rule15_time_fig.py # -> figures/rule15_over_time.png Left: rest share of the uncut model and of the same checkpoint... |
| `sensitivity.py` | Sensitivity of the headline numbers to the arbitrary thresholds (no thresholds are changed; this only reports). |
| `sharpness.py` | Rule 42 (Nov 25): sharpness after the W_E edit, and straight-line mode connectivity. Saved checkpoints only; nothing is trained. Needs torch + scipy (run on the Mac; CPU, float64). |
| `spectra.py` | TA item 3: singular-value spectra of W_L = W_U W_out and W_out across training. |
| `summary_figs.py` | Three-seed summary figures for the mid-point check-in. |
| `svdirs54.py` | Rule 54 (Dec 1; DESCRIPTIVE; saved checkpoints only): are the singular directions beyond 2K Fourier modes at non-key frequencies? (TA midterm feedback, Nov 17.) python src/svdirs54.py -> notes/svdirs54.md, figures/svdirs54.png (to... |
| `test1_keyproj.py` | Test 1 (EXPLORATORY, Nov 18): is "the best rank is above 2K" a subspace mismatch, or does the model need more than the circuit ("insulation")? |
| `train.py` | Train on a group-operation task with weight decay; save checkpoints and per-example trajectories. |
| `transition_fig.py` | EXPLORATORY (Nov 17; notes/pipeline.md). When does each measure START, reach HALFWAY and FINISH its change? python src/transition_fig.py # -> figures/transition_windows.png, notes/transition_windows.md progress = (y - plateau) / (... |
| `two_timescale_fig.py` | Rule 33b (Nov 23, descriptive companion to rule 32): steps from the cut to the clean grok, against when the cut was made, for the W_E Fourier cut, the random token projection and the plain restart. |
| `v14_summary.py` | Rule 18 summary (v14): norm-matched controls for the W_U rank-2K cut in cut-then-train. |
| `v15_summary.py` | Rule 19 summary (v15). Reads runs/ct15_* plus the reused rule-16 (ct_) and rule-18 (ct14_) restarts at 0.5 and 0.8. python src/v15_summary.py # -> notes/v15_rule19.md Definitions and pass marks: notes/pipeline.md rule 19 (fixed be... |
| `v16_summary.py` | Rule 20 summary (v16, LASER on W_E). Reads runs/ct16_* and the reused ct15_/ct14_/ct_ runs (training is deterministic). python src/v16_summary.py # -> notes/v16_rule20.md Definitions and pass marks: notes/pipeline.md rule 20 (fixe... |
| `v17_summary.py` | Rule 21 summary (v17, factorial cuts E x U x O x I). Reads runs/ct17_*; noise band from the ct14/ct restarts. python src/v17_summary.py # -> notes/v17_rule21.md Definitions and pass mark: notes/pipeline.md rule 21 (fixed before an... |
| `v18_summary.py` | Rule 22 summary (v18, no-hindsight recipe on new seeds 3-5). Reads runs/ct18_*. python src/v18_summary.py # -> notes/v18_rule22.md T = clean grok step - cut step (evaluated every 10 steps). Ties are not sooner. Pass marks: notes/p... |
| `v19_summary.py` | Rule 23 summary (v19, basis-free W_E projections). Reads runs/ct19_* and the reused ct15/ct16/ct14/ct runs. python src/v19_summary.py # -> notes/v19_rule23.md Definitions and pass marks: notes/pipeline.md rule 23 (fixed before any... |
| `v20_summary.py` | Rule 24 summary (v20, re-init control). Reads runs/ct20_*. python src/v20_summary.py -> notes/v20_rule24.md |
| `v21_summary.py` | Rule 25 summary (v21, repeated cuts). Reads runs/ct21_* and the one-shot runs. python src/v21_summary.py -> notes/v21_rule25.md |
| `v29_summary.py` | Rules 29-30 summary. Reads runs/ct29_* and the reused ct/ct14/ct15 runs. python src/v29_summary.py -> notes/v29_rule29_30.md |
| `v32_summary.py` | Rule 32 summary. Reads runs/ct32_*. python src/v32_summary.py -> notes/v32_rule32.md |
| `v34_summary.py` | Rules 34-35 summary. python src/v34_summary.py -> notes/v34_rule34_35.md |
| `v36_summary.py` | Rules 36-37 summary (descriptive by Rhea's choice: no predictions). Reads runs/ct36_*; reference = ct20 we_four (10-step). python src/v36_summary.py -> notes/v36_rule36_37.md |
| `v39_summary.py` | Rules 39-41 summary (descriptive by Rhea's choice: no predictions). Reads runs/ct39_* (10-step evaluation) and ct20 we_four. python src/v39_summary.py -> notes/v39_rule39_41.md |
| `v44_summary.py` | Rule 44 summary (v44: the rule-22 recipe, unchanged, at widths 256 and 512). Reads runs/ct44_*. python src/v44_summary.py # -> notes/v44_rule44_width.md T = clean grok step - cut step (evaluated every 10 steps). Ties are not soone... |
| `v46_summary.py` | Rule 46 summary (DESCRIPTIVE, no prediction): wrong-frequency projection vs the real Fourier cut (ct32 we_four) and the restart (ct32 restart), same bases / starts / K. python src/v46_summary.py -> notes/v46_rule46_wrongfreq.md T ... |
| `v47_summary.py` | Rule 47a summary (DESCRIPTIVE): four conditions at the same checkpoint and K, seeds 3-5, starts 0.25 / 0.5 / 0.8: we_four (ct32), wrong-frequency Fourier (ct46, mean of 3 draws), random token subspace (ct47, mean of 3 draws, a dif... |
| `v49_summary.py` | Rule 49 summary (DESCRIPTIVE): composite moduli n = 111 (3 x 37) and 115 (5 x 23), wd 1, seeds 0-2; rule 22's recipe unchanged (p = 113 calibration). python src/v49_summary.py -> notes/v49_rule49_composite.md (torch for the last c... |
| `v50_summary.py` | Rule 50 summary (DESCRIPTIVE): per-matrix weight decay, p = 113, wd 1, seeds 0-2, from scratch. python src/v50_summary.py -> notes/v50_rule50_wd.md (torch for the last checkpoint) wdall = decay on every parameter (fresh reference,... |
| `v53_summary.py` | Rule 53 summary (DESCRIPTIVE): cuts rescaled back to the original Frobenius norm (Omnigrok check). python src/v53_summary.py -> notes/v53_rule53_rescale.md T = clean grok step - start step (10-step evaluation). At 0.5 the unrescal... |
| `v9_summary.py` | v9 robustness check (NOT part of rules 1-16): does the Nanda-matched setup change the results? Compares zp113_f03_tf_s{0,1,2} (our init, trainable MLP biases, float32 loss) with nanda113_f03_s{0,1,2} (train.py --nanda_init; otherw... |
| `versions.py` | Guard: never build one table or figure from laser outputs of different laser.py versions. |
| `wd_fig.py` | TA items 3 + 6: do the no-hindsight signals move with the grok time across weight decay? |
| `we_stat_vs_T.py` | Rule 33a (Nov 23, EXPLORATORY by Rhea's choice: no pass mark, definitions fixed before computing). Does one statistic of W_E, taken right after an intervention, predict how long the run then takes to grok, across very different in... |
| `wrongfreq_plan.py` | Rule 46 (v46, Nov 27; DESCRIPTIVE, no prediction - Rhea's choice): wrong-frequency Fourier projection of W_E. Prints "name | command" lines for run_v46.sh. python src/wrongfreq_plan.py |
