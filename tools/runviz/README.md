# runviz

Point it at a folder of training runs and get one interactive HTML page (no server, works offline, one file you can
email or keep next to the results). Written for the grokking project, but nothing in it is specific to that project.

```
pip install -e tools/runviz          # once, inside the project's venv (only needs numpy)
python -m runviz runs -o runviz.html # add --layers explore/layers_*.json for the layer explorer
```

## What a run needs
A subfolder with `config.json` (any JSON; nested keys are flattened to `a.b`) and `metrics.npz` holding a 1-D array
`step` plus any 1-D arrays of the same length (losses, accuracies, ...). Any other `.npz` in the folder that also has a
`step` array is picked up automatically, and its series appear as `<file>/<key>`.

## Views
- **Curves**: one metric for many runs, coloured by any config field, filtered by any field or a name regex; x axis =
  step, steps since the run's start, or step divided by an event (e.g. its grok step); log axes.
- **Hyperparameter → outcome**: a config field against a per-run outcome (event steps, final/min/max of each series).
  Runs where the event never happened are counted, not plotted.
- **Run detail**: up to 8 runs side by side, every series they have, plus a table of the config fields that differ.
- **Sweeps (step × k)**: any 2-D array shaped (checkpoints, k) whose file also has a 1-D axis named in `sweep_axes`
  (default `ks`), e.g. LASER accuracy for every rank cut at every checkpoint: heatmap plus a slice at one checkpoint.
- **Profiles**: arrays over a non-step axis named in `profile_x` (default `alphas`), e.g. loss along an interpolation
  line; they appear in the Curves metric list as `<file>:<axis>::<key>`.
- **Scalars**: every 0-d number in any .npz (barriers, kstar, onsets, ...) becomes an outcome `<file>/<key>`.
- **Layer explorer** (optional): 3-D views from `explore/layers_*.json` files written by `src/export_layers.py`.

## Project config (`runviz.json`, optional)
```json
{
  "title": "My project runs",
  "exclude": ["smoke*"],
  "name_fields": ["^(?P<prefix>[a-z]+\\d*)_(?P<rest>.+)$"],
  "time_offset_field": "start_step",
  "events": {"t_mem": "train_acc>=0.99", "t_gen": "test_acc>=0.95"},
  "defaults": {"metric": "test_acc", "color": "wd", "outcome": "t_gen"},
  "note": "Shown as a banner at the top.",
  "layers_caption": "Shown under the layer explorer.",
  "exclude_npz": ["laser_v*"]
}
```
`name_fields`: regexes tried in order on each run's folder name; named groups become fields `name.<group>`
(useful when the condition is only in the name). `events`: first step at which `series>=value` or `series<=value`.

Series are downsampled to ~400 points per run, keeping the largest jumps so sharp transitions survive. uses no
external libraries in the page; everything is inline.
