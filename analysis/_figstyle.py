"""Shared figure font styling.

Several figures were hard to read once scaled onto the page. The visuals are
fine; only the titles, legends, axis labels, and
explanatory text needed to be a step larger. We bump those globally here so every
figure script (and the replot driver, analysis/replot_fonts.py) renders at the
same, larger sizes. Hard-coded small ``fontsize=`` values in individual plot
functions were raised to match, so nothing silently overrides these defaults.
"""
import matplotlib as mpl

FONTS = {
    "axes.titlesize": 15,    # per-panel titles
    "axes.labelsize": 13,    # x / y axis labels
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 12.5,
    "figure.titlesize": 15,  # suptitle
}


def apply():
    """Enlarge title / label / legend / tick fonts for the current session."""
    mpl.rcParams.update(FONTS)
