# Archived figures (moved Nov 17, not deleted). Do not use in the check-in or the report.

| file | why it is stale |
|---|---|
| summary_fig2_q1_unlock.png | Nov 9. Best rank per checkpoint was picked on TEST labels (before rule 1). |
| summary_fig3_q3_removed.png | Nov 9. The output-axis "what the cut removes" numbers were withdrawn (correction 14); replaced by rule 15 (checkin_rule15.png). |
| summary_fig4_early_warning.png | Nov 9. ||C|| vs ||M|| and overlap computed with the old key-frequency set (K from the output axis / embedding). |
| summary_fig5_q2_rank.png | Nov 9. Compares best rank with a predicted 2K = 10 from the old K = 5; neuron-level K is 3-4 (2K = 6-8). |
| summary_fig6_wd.png | Nov 9. Uses the test-label unlock, the old C/M split, and the 80k-step wd0.3_s2 run. |
| *_lenses.png (4 files) | Oct 22 - Nov 4, from measures.py: early pipeline, includes the degenerate Fourier defect and the embedding K = 5. |
| zp59_f05_tf_s0_laser*.png (2) | Nov 4 pilot at p = 59 with laser v2; never part of the results. |
| all_measures_progress.png, midpoints.png | Nov 17. Not wrong, but hard to read (unitless progress axis; one point per curve). Replaced by transition_windows.png and aligned_average.png. |
| *_interp_oldk.png (12 files) | Barrier paths cut at the old output-axis rank; redone at 2K in v13. |
| *_laser_oldk.png, *_laser_curves_oldk.png (24 files) | Nov 17. Per-run rank-cut figures drawn with the superseded output-axis k*; replaced by figures/<run>_laser_2K.png (src/laser_run_fig.py). |

Dec 13 (Rhea): summary_fig3_q3_removed.png and summary_fig5_q2_rank.png moved to figures/_to_delete/ as *_stale_nov9.png (moved, not deleted).
