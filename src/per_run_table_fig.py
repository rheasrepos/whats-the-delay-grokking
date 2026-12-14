"""Small per-run table for the FINAL RESULTS slide (presentation only). Numbers parsed from notes/v47_rule47a_rand.md.
    python src/per_run_table_fig.py   # -> presentation_figures/s07_per_run_table.png
"""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = []
for line in open("notes/v47_rule47a_rand.md"):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 8 and c[0].startswith("zp113"):
        rows.append([c[0].replace("zp113_f03_", ""), c[1], c[2], c[3], c[5], c[7]])
assert len(rows) == 18, len(rows)
hdr = ["run", "edit at", "own", "wrong", "random", "restart"]
fig, ax = plt.subplots(figsize=(3.2, 4.3))
ax.axis("off")
t = ax.table(cellText=rows, colLabels=hdr, loc="upper center", cellLoc="center", colLoc="center")
t.auto_set_font_size(False); t.set_fontsize(8.5); t.auto_set_column_width(list(range(6))); t.scale(1, 1.18)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#dddddd"); cell.set_linewidth(0.5)
    if r == 0: cell.set_text_props(weight="bold", color="#333333")
    else: cell.set_text_props(color="#333333")
    if r > 0 and rows[r - 1][1] != "0.25" and False: pass
ax.set_title("Steps from the edit to clean acc >= 0.95, each run\n(wrong, random = mean of 3 draws)", fontsize=7.5, color="#333333", loc="left")
fig.savefig("presentation_figures/s07_per_run_table.png", dpi=250, bbox_inches="tight", facecolor="white")
print("ok", rows[0], rows[-1])
