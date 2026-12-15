# Figures: dated snapshots and Dec 2 updates

Every figure here is drawn by a script in `src/` from saved runs; `scripts/check_figures.py` redraws them and compares
pixels (results in `notes/check_figures.md`). Stale figures from before Nov 17 are in `archive_stale/` (own README).

Three figures are kept as dated snapshots because a redraw from today's data differs. The original stays under its
old name (older notes refer to it); the redraw from the same script, unchanged, is saved next to it with `_dec2`.

| original (date drawn) | updated copy (Dec 2) | why they differ |
|---|---|---|
| `zp113_f03_wd{0.3,3}_s{0,1,2}_laser_2K.png` (Nov 17) | `..._laser_2K_dec2.png` | These 6 runs were the open-search hold-out set. `src/laser_run_fig.py` hides the open-search curves for hold-out runs until `notes/open_search_rule.md` exists (written Nov 17, 18:04), so the Nov 17 versions show only "rest share". The Dec 2 copies show all curves. |
| `dynamics_scan.png`, `notes/dynamics_scan.md` (Nov 24) | `dynamics_scan_dec2.png`, `notes/dynamics_scan_dec2.md` | `src/dynamics_scan.py` scans every run in `runs/`: 966 runs on Nov 24, 1323 on Dec 2. |
| `open_search_spikes_explore.png`, `notes/open_search_spikes_explore.md` (Nov 17, 06:56) | `open_search_spikes_explore_dec2.png`, `notes/open_search_spikes_explore_dec2.md` | Drawn before the same day's extension of `src/open_search_spikes.py` (extra measures from `open_search_extra.npz`, the 2-checkpoint window). The `_postmem` and hold-out versions were drawn with the extended code and match it. |

The `_dec2` copies were drawn on Dec 2 by `python scripts/check_figures.py --fast` (numpy-only writers, run in the
device VM; matplotlib 3.10.9), then copied here. No new analysis or metric. Dec 6: the `_dec2` copies were redrawn with the
restyled scripts (labels only; `scripts/redraw_figs.py`); the dated originals are untouched.

## Figure style (Rhea, Dec 4; applies to every figure script)
- Training time (steps, or steps as a fraction of the grok step) goes on the x-axis, increasing left to right, whenever
  the figure shows something changing over training.
- Title: "<what is on y> vs <what is on x>", naming the measure and the unit or entity measured (e.g. "training steps",
  "clean test accuracy", "share of variance").
- Subtitle (one smaller grey line): what the figure shows and how to read it (what one line / dot is, which rule,
  descriptive or pre-registered).
- Axis labels give the unit and the scale when it is not linear ("(log scale)").
- Legends use plain words, not code names (e.g. "W_E Fourier projection", not "we_four").
- Every label change is checked with scripts/fig_data_check.py: the plotted data must be identical to git HEAD.
- Implementation: `src/figstyle.py` `header(fig, title, subtitle)`; restyle checked with `scripts/fig_data_check.py` (runs the
  script) or, for scripts too slow to re-run, `scripts/text_only_check.py` (static). Dec 6 status in `notes/pipeline.md`.
