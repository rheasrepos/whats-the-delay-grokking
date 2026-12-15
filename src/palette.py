"""Shared figure palette (Dec 13, Rhea): raddotcom colors (raddotcom src/lib/theme.js, as in the Honors ML project's
src/common.py) with one color per weight matrix and per role. Style only; importing it never changes plotted data.

    from palette import MAT, ROLE, PAL, apply
"""
import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

PAL = dict(primary="#e8711c", secondary="#333333", accent="#1fa89f", research="#1f6fb2", programming="#1c8fb0",
           music="#2e8b2a", comedy="#e0a416", art="#7d3c98", success="#1e9e55", error="#c0392b", warning="#d68910",
           coral="#e04848", muted="#666666")
# one color per weight matrix (Rhea, Dec 13)
MAT = {"w_e": "#e8711c", "w_u": "#1fa89f", "w_out": "#1f6fb2", "w_l": "#2e8b2a", "w_in": "#e0a416",
       "attn": "#666666", "neurons": "#7d3c98"}
# roles
ACC = "#2bc416"        # accuracy (neon green, Rhea); draw a bit thicker
LOSS = "#c0392b"
TRAIN = "#999999"      # training-split curves
INK, INK2, GRID, LIGHT = "#333333", "#666666", "#e6e6e6", "#bbbbbb"
EDIT, WRONG, RANDOM, RESTART = "#e8711c", "#1fa89f", "#1f6fb2", "#333333"   # as in the blog widgets
REST_SHARE = "#7d3c98"  # neuron measure
OVERLAP, CIRCUIT = "#1c8fb0", "#d68910"
WD = {"0.3": "#1c8fb0", "1": "#7d3c98", "3": "#e04848"}   # weight-decay settings; p = 97 uses P97
P97 = "#d68910"
EXPLORE, HOLDOUT = "#1c8fb0", "#e04848"
CYCLE = ["#1c8fb0", "#e8711c", "#2e8b2a", "#1f6fb2", "#7d3c98", "#e0a416", "#e04848", "#666666", "#d68910", "#1fa89f"]
SEQ = LinearSegmentedColormap.from_list("rad_seq", ["#ffffff", "#ffb380", "#e8711c", "#333333"])
DIV = LinearSegmentedColormap.from_list("rad_div", ["#1fa89f", "#d9f4f2", "#ffffff", "#ffd2b3", "#e8711c"])
CAT = ListedColormap(CYCLE, name="rad_cat")
ROLE = dict(acc=ACC, loss=LOSS, train=TRAIN, ink=INK, edit=EDIT, wrong=WRONG, random=RANDOM, restart=RESTART)


def apply():
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=CYCLE), "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "grid.color": GRID,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


apply()
