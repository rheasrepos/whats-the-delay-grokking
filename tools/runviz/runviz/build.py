import base64, datetime, gzip, json, os
from .load import load_config, load_runs

HERE = os.path.dirname(os.path.abspath(__file__))


def build(runs_dir="runs", out="runviz.html", config=None, layers=(), title=None):
    """Write the dashboard. Returns (path, number of runs, MB written)."""
    cfg = load_config(config)
    runs, skipped = load_runs(runs_dir, cfg)
    L = []
    for f in layers:
        try:
            L.append(json.load(open(f)))
        except Exception as e:
            print(f"runviz: skipping layer file {f}: {e}")
    data = dict(
        title=title or cfg.get("title") or f"runviz: {os.path.abspath(runs_dir)}",
        built=datetime.date.today().isoformat(),
        skipped=skipped,
        note=cfg.get("note", ""),
        runs=runs,
        layers=L,
        layersCaption=cfg.get("layers_caption", ""),
        eventNames=list(cfg["events"]),
        defaults=cfg.get("defaults", {}),
        glossary=cfg.get("glossary", {}),
    )
    blob = base64.b64encode(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), 6)).decode()
    html = (
        open(os.path.join(HERE, "template.html")).read().replace("__TITLE__", data["title"]).replace("__DATA__", blob)
    )
    open(out, "w").write(html)
    return out, len(runs), os.path.getsize(out) / 1e6
