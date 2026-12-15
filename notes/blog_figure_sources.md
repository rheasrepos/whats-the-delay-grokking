# Where every blog figure and widget comes from (Dec 15)

Post: blog/_posts/2026-12-15-rm7722-whats-the-delay.md. Assets: blog/assets/img|html/2026-12-15-rm7722-whats-the-delay/.
Most scripts read cached run outputs under runs/ (gitignored, so not on GitHub): rebuilding from GitHub alone
means rerunning training first (src/ training and experiment scripts, logged in notes/pipeline.md).
Scripts write to figures/ or presentation_figures/; the copy into blog/assets/ is a manual step.

| blog asset | script | output it copies | needs torch | manual step after the script |
|---|---|---|---|---|
| key_* (architecture markers) | src/arch_diagram.py | presentation_figures/keys/key_<name>.png | no | copy |
| pathplane_contour, clean_loss_heatmap | src/pathviews_figs.py | figures/ | no | copy |
| report_actII, report_transfer | src/figs_report.py | figures/ | no | copy |
| summary_fig1_training, summary_fig5_q2_rank | src/summary_figs.py | figures/ | no | copy |
| open_search | src/open_search_spikes.py / open_search_export.py | figures/open_search_spikes_holdout_postmem.png | no | copy, renamed |
| open_search_gels_main/rest | src/fig_gels.py (SUBSET=1/2) | figures/ | no | copy |
| open_search_gels_main/rest_scaled | src/fig_gels.py (ALIGN=1 SUBSET=1/2) | figures/*_scaled.png | no | copy |
| plateau_story_* | src/fig_plateau_story.py | figures/ | no | copy |
| two_timescale | src/two_timescale_fig.py | figures/ | no | copy |
| holdzero | src/holdzero_fig.py | figures/ | no | copy |
| bezier51 | src/bezier51.py | figures/ | yes | copy |
| svdirs54 | src/svdirs54.py | figures/ | yes | copy |
| laser_timing | src/laser_timing.py | figures/ | yes | copy |
| sharpness | src/sharpness.py | figures/ | yes | copy |
| barlow_r | src/barlow_r.py (or src/barlow_r_replot.py from cache) | figures/ | barlow_r.py yes; replot no | copy |
| checkin_rule15/16 | src/checkin_figs.py | figures/ | no | copy |
| aligned_average, cut_train_km | src/aligned_fig.py | figures/ | no | copy |
| edit_vs_cut | src/edit_vs_cut_fig.py | presentation_figures/edit_vs_cut.png | no | copy |
| grad_share_we | src/grad57.py | figures/grad57.png (deck copy: presentation_figures/s06_to_WE_edit_b_gradient_share_grad57.png) | yes | copy, renamed |
| post_edit_first1000 | src/postcut_trace.py | figures/postcut_trace.png (deck copy s07_results_e_...) | yes | top row only: PIL crop (0, 75, 2240, 625) of the 2240x1200 deck copy |
| freq_final_keys, holdzero_schematic, method_timeline | src/blog_extra_figs.py notes/ <out> | (out dir) | no | copy |
| spikeanim.html | src/build_spikeanim.py | | no | copy |
| transfer.html | src/figs_report.py | | no | copy; visible "recipe" renamed "method" by hand (Dec 14) |
| answertable, embedcloud, neurons3d, rankcut, wefourier .html | scripts/blog_widgets.py | | no | Dec 15 hand edits (caption cleanup; embedcloud suggested views, ring/order chart and color toggle): pre-edit copies in notes/archive/widgets_before_dec15_clean/, embedcloud_before_views.html, embedcloud_before_ring.html; edit code in scripts/old/blog_bigedit_dec15.py and notes/pipeline.md |

Figure titles in the post: src/blog_figure_titles.json. Standalone HTML preview: built outside the repo (pandoc), not needed for the PR.
| tbl_removal, tbl_lasting, tbl_signtests, tbl_transition | src/blog_table_figs.py (reads notes/ablate57*.md, robust55.md, signtests.md, transition_windows.md) | figures/tbl_*.png | no | copy |
| pythia_edit | src/pythia_edit.py | figures/pythia_edit.png | yes | copy |
| composite.html | src/build_composite_widget.py (reads notes/keys55.md) | blog html | no | none |
| grok_circle | src/slide_circle.py | presentation_figures/s02_grokking_slide_circle_UNCHECKED.png | yes | PIL crop (0, 0, 1015, 1000) |
| strip_edit | src/blog_strip_fig.py | figures/strip_edit.png | no | copy |
| weight_movement | src/weight_movement.py (via scripts/run_torch_figs.sh) | figures/weight_movement.png | yes | copied by the script |
