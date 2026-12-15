"""Per-base random draws for the transfer settings (Dec 5, POST HOC; definition in notes/pipeline.md, Dec 5). Prints
"name | command" lines for run_prand.sh. No torch needed.

    python src/prand_plan.py

For each saved *_rand0 continuation of rules 22 (p = 97), 27 (2 layers), 44 (widths 256, 512) and 49 (n = 111, 115): the
saved config.json rebuilt into a train.py command exactly as scripts/replay_check.py does, with two changes only: the rtok
draw seed in --cut and the name (<run without _rand0>_prand<r>, r = 0, 1, 2). Seed = 1000 j + 100 i + 10 s + r (rule 47a's
scheme plus a setting index j), so no two bases in any setting share a draw.
"""
import glob, json, os

SETTINGS = [(1, "ct22_zp97_f03_"), (2, "ct27_zp113_f03_L2_"), (3, "ct44_zp113_f03_tf_d256_"), (4, "ct44_zp113_f03_tf_d512_"),
            (5, "ct49_zp111_f03_"), (6, "ct49_zp115_f03_")]
SKIP = {"name", "last_step", "grok_step", "wall_s", "device"}
seen = {}
for j, pre in SETTINGS:
    for d in sorted(glob.glob(f"runs/{pre}*_rand0")):
        run = os.path.basename(d)
        c = json.load(open(f"{d}/config.json"))
        assert c["cut"].endswith(":rtok:0"), f"{run}: unexpected cut {c['cut']}"
        i = {1.0: 0, 3.0: 1}[float(c["wd"])]
        for r in range(3):
            seed = 1000 * j + 100 * i + 10 * int(c["seed"]) + r
            base = run.rsplit("_", 2)[0]  # the two triggers (tmem, four) of one base share its draws
            assert seen.setdefault(seed, base) == base, f"seed {seed} shared by {seen[seed]} and {base}"
            cc = dict(c, cut=c["cut"][: -len("0")] + str(seed))
            args = []
            for k, v in cc.items():
                if k in SKIP or v is None or v is False or v == "":
                    continue
                args += [f"--{k}"] if v is True else [f"--{k}", str(v)]
            name = run[: -len("rand0")] + f"prand{r}"
            print(name, "|", "python src/train.py " + " ".join(args) + f" --name {name}")
