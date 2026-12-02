"""Guard: never build one table or figure from laser outputs of different laser.py versions.

    python src/versions.py        # report every run's laser files and versions; exit code 1 if the current ones differ

Multi-run scripts call require_one_laser_version() before reading anything. It stops the script (no output written)
if the laser.npz files of the runs it is about to read do not all carry the same "version". It changes no number.
Runs are taken from RUN_GLOBS (same env override as key_check.py); the default is the 12 runs of rules 1-16.
"""

import glob, os, sys
import numpy as np

DEFAULT_GLOBS = "runs/zp113_f03_* runs/zp97_f03_*"


def run_dirs():
    return [x for g in os.environ.get("RUN_GLOBS", DEFAULT_GLOBS).split() for x in sorted(glob.glob(g))]


def laser_version(path):
    z = np.load(path)
    return int(z["version"]) if "version" in z.files else None  # v5 and older files carry no version key


def require_one_laser_version(dirs=None, fname="laser.npz"):
    seen = {}
    for d in run_dirs() if dirs is None else dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            seen.setdefault(laser_version(p), []).append(os.path.basename(d))
    if len(seen) > 1:
        sys.exit(
            "STOPPED, nothing written: %s files come from different laser.py versions:\n" % fname
            + "\n".join(f"  version {v}: {', '.join(r)}" for v, r in seen.items())
            + "\nRe-run laser.py on the older runs (or archive them) before running this script."
        )
    return next(iter(seen), None)


if __name__ == "__main__":
    for d in run_dirs():
        fs = sorted(f for f in os.listdir(d) if f.startswith("laser") and f.endswith(".npz"))
        print(
            f"{os.path.basename(d):24s}",
            "  ".join(f"{f}: v{laser_version(os.path.join(d, f))}" for f in fs) or "no laser file",
        )
    v = require_one_laser_version()
    print(f"OK: every current laser.npz is version {v}.")
