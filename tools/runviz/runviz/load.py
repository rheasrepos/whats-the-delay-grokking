"""Read a runs/ folder into one plain dict: per run, its config fields, its time series, and its outcomes.

Generic: a run is any folder with a config.json and at least one .npz holding a 1-D array called 'step' (the main one is
metrics.npz by default). Every other 1-D array in that .npz with the same length as 'step' becomes a series. Extra .npz
files in the run folder are scanned the same way and their series are named '<file>/<key>'. Nothing else is assumed.
Project-specific extras come from an optional JSON config (see README): name-parsing regexes, events, excluded runs.
"""

import fnmatch, glob, json, os, re
import numpy as np

DEFAULT = {
    "main": "metrics.npz",  # npz whose series are the primary curves
    "extra_npz": "auto",  # "auto" = every other .npz with a 'step' array; or a list of file names; [] = none
    "exclude": ["smoke*"],  # run-name globs to skip
    "name_fields": [],  # regexes with named groups, tried in order on the run name; groups become fields
    "time_offset_field": None,  # config field holding the run's start step (for 'steps since start')
    "events": {},  # name -> "series>=value" or "series<=value": first step where it holds
    "max_points": 400,  # per series, after downsampling
    "max_str_len": 80,  # config strings longer than this are dropped
    "note": "",  # banner text shown at the top of the page
    "hide_fields": ["name", "wall_s", "device"],  # config fields not offered as filters / colours
    "exclude_npz": [],  # file-name globs left out of the page (still on disk), e.g. old versions
    "profile_x": ["alphas"],  # 1-D arrays used as an x axis for 'profiles' (curves not over training steps)
    "sweep_axes": ["ks"],  # 1-D arrays used as the second axis of 2-D (step x k) 'sweeps'
    "relative_steps": [],  # extra .npz stems whose 'step' counts from the run's start; shifted to absolute steps
    "scalars": True,  # 0-d numbers in any .npz become per-run outcomes '<file>/<key>'
}


def load_config(path):
    cfg = dict(DEFAULT)
    if path and os.path.exists(path):
        cfg.update(json.load(open(path)))
    return cfg


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[pre + k] = v
        elif isinstance(v, list) and len(v) <= 8 and all(isinstance(x, (int, float, str)) for x in v):
            out[pre + k] = str(v)
    return out


def _down(step, ys, m):
    """Keep at most ~m points: an even spread plus the points where any series changes most (so sharp transitions,
    like a grok, survive)."""
    n = len(step)
    if n <= m:
        return np.arange(n)
    keep = set(np.linspace(0, n - 1, m * 2 // 3).astype(int).tolist())
    jump = np.zeros(n - 1)
    for y in ys:
        y = np.asarray(y, float)
        r = np.nanmax(y) - np.nanmin(y)
        if np.isfinite(r) and r > 0:
            jump = np.maximum(jump, np.nan_to_num(np.abs(np.diff(y)) / r))
    keep.update((np.argsort(jump)[::-1][: m - len(keep)] + 1).tolist())
    return np.array(sorted(keep))


def _series(path, m):
    try:
        with np.load(path, allow_pickle=False) as Z:
            if "step" not in Z.files:
                return None
            st = np.asarray(Z["step"], float)
            if st.ndim != 1 or len(st) < 2:
                return None
            S = {
                k: np.asarray(Z[k], float)
                for k in Z.files
                if k != "step" and Z[k].ndim == 1 and len(Z[k]) == len(st) and np.issubdtype(Z[k].dtype, np.number)
            }
    except Exception:
        return None
    if not S:
        return None
    o = np.argsort(st, kind="stable")
    st = st[o]
    S = {k: v[o] for k, v in S.items()}
    i = _down(st, list(S.values()), m)
    r = lambda a: [None if not np.isfinite(x) else float(f"{x:.5g}") for x in a[i]]
    return {"step": r(st), "series": {k: r(v) for k, v in S.items()}}


def _r(a):
    return [None if not np.isfinite(x) else float(f"{x:.5g}") for x in np.asarray(a, float).ravel()]


def _scan(path, cfg):
    """Everything plottable in one extra .npz: step series, profiles over a non-step axis, 2-D sweeps, scalars."""
    try:
        Z = np.load(path, allow_pickle=False)
        files = Z.files
    except Exception:
        return None, {}, {}, {}
    num = lambda k: np.issubdtype(Z[k].dtype, np.number)
    try:
        ser = _series(path, cfg["max_points"])
        prof, sw, sc = {}, {}, {}
        for xk in cfg["profile_x"]:
            if xk in files and Z[xk].ndim == 1 and num(xk):
                x = Z[xk]
                ys = {k: _r(Z[k]) for k in files if k != xk and num(k) and Z[k].ndim == 1 and len(Z[k]) == len(x)}
                if ys:
                    prof[xk] = {"x": _r(x), "series": ys}
        if "step" in files and Z["step"].ndim == 1:
            st = np.asarray(Z["step"], float)
            o = np.argsort(st, kind="stable")
            for ak in cfg["sweep_axes"]:
                if ak in files and Z[ak].ndim == 1 and num(ak):
                    m = len(Z[ak])
                    keys = [k for k in files if num(k) and Z[k].ndim == 2 and Z[k].shape == (len(st), m)]
                    if keys:
                        sw[ak] = {
                            "step": _r(st[o]),
                            "k": _r(Z[ak]),
                            "series": {k: [_r(row) for row in np.asarray(Z[k], float)[o]] for k in keys},
                        }
        if cfg["scalars"]:
            for k in files:
                if num(k) and Z[k].ndim == 0 and np.isfinite(float(Z[k])):
                    sc[k] = float(f"{float(Z[k]):.6g}")
    except Exception:
        return None, {}, {}, {}
    return ser, prof, sw, sc


def _event(step, series, spec):
    m = re.match(r"^\s*([^<>=]+?)\s*(>=|<=)\s*([-+0-9.eE]+)\s*$", spec)
    if not m or m.group(1) not in series:
        return "missing"
    y = np.array([np.nan if v is None else v for v in series[m.group(1)]])
    thr = float(m.group(3))
    ok = (y >= thr) if m.group(2) == ">=" else (y <= thr)
    return float(step[int(np.argmax(ok))]) if ok.any() else None


def load_runs(root, cfg):
    runs, skipped = [], 0
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        name = os.path.basename(d)
        if not os.path.isdir(d) or any(fnmatch.fnmatch(name, g) for g in cfg["exclude"]):
            continue
        main = os.path.join(d, cfg["main"])
        if not os.path.exists(os.path.join(d, "config.json")) or not os.path.exists(main):
            skipped += 1
            continue
        try:
            conf = _flat(json.load(open(os.path.join(d, "config.json"))))
        except Exception:
            skipped += 1
            continue
        conf = {
            k: v
            for k, v in conf.items()
            if k not in cfg["hide_fields"] and not (isinstance(v, str) and len(v) > cfg["max_str_len"])
        }
        for rx in cfg["name_fields"]:
            mm = re.match(rx, name)
            if mm:
                conf.update({f"name.{k}": v for k, v in mm.groupdict().items() if v is not None})
                break
        S = _series(main, cfg["max_points"])
        if S is None:
            skipped += 1
            continue
        extra, profiles, sweeps, scal = {}, {}, {}, {}
        files = cfg["extra_npz"]
        names = [os.path.basename(f) for f in glob.glob(os.path.join(d, "*.npz"))] if files == "auto" else list(files)
        for f in names:
            if (
                f == cfg["main"]
                or any(fnmatch.fnmatch(f, g) for g in cfg["exclude_npz"])
                or not os.path.exists(os.path.join(d, f))
            ):
                continue
            E, P, W, C = _scan(os.path.join(d, f), cfg)
            stem = f[:-4]
            if E:
                extra[stem] = E
            for xk, v in P.items():
                profiles[f"{stem}:{xk}"] = v
            for ak, v in W.items():
                sweeps[f"{stem}:{ak}"] = v
            scal.update({f"{stem}/{k}": v for k, v in C.items()})
        ev = {k: _event(S["step"], S["series"], v) for k, v in cfg["events"].items()}
        off = conf.get(cfg["time_offset_field"]) if cfg["time_offset_field"] else None
        out = {}
        for k, v in S["series"].items():
            y = [x for x in v if x is not None]
            if y:
                out[f"final {k}"], out[f"max {k}"], out[f"min {k}"] = y[-1], max(y), min(y)
        for k, v in ev.items():
            if v == "missing":
                continue
            out[k] = v
            if v is not None:
                out[f"{k} since start"] = v - (off if isinstance(off, (int, float)) else 0)
        if isinstance(off, (int, float)):
            for stem in cfg["relative_steps"]:
                if stem in extra:
                    extra[stem]["step"] = [None if v is None else v + off for v in extra[stem]["step"]]
        out.update(scal)
        runs.append(
            dict(
                name=name,
                config=conf,
                main=S,
                extra=extra,
                profiles=profiles,
                sweeps=sweeps,
                outcomes=out,
                offset=off if isinstance(off, (int, float)) else 0,
            )
        )
    return runs, skipped
