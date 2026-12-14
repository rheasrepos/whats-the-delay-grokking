"""Shared figure header (Dec 6; figures/README.md style): a left-aligned title "Y vs X" and a smaller grey subtitle that
says what the figure shows and how to read it. Text only; never touches the plotted data.

    from figstyle import header
    header(fig, "clean test accuracy vs training step", "One line per run. Descriptive (rule N).")
"""
import textwrap

import palette  # noqa: F401  Dec 13: raddotcom colors for every figure (style only)


def header(fig, title, subtitle, width=None, top=None):
    """Title (wrapped at ~11 chars per inch) + grey subtitle (~17 chars per inch) above the axes; then tight_layout."""
    w, h = fig.get_size_inches()
    tl = textwrap.wrap(title, int(w * 11))
    sl = textwrap.wrap(subtitle, width or int(w * 17))
    y = 0.995
    for ln in tl:
        fig.text(0.01, y, ln, ha="left", va="top", fontsize=11)
        y -= 0.19 / h
    for ln in sl:
        fig.text(0.01, y, ln, ha="left", va="top", fontsize=8, color="gray")
        y -= 0.145 / h
    fig.tight_layout(rect=(0, 0, 1, (y - 0.04 / h) if top is None else top))
