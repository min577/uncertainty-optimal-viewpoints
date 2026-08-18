"""Shared publication figure style — Times New Roman, larger fonts, restrained academic
palette, framed non-overlapping legends. Import and call apply() at the top of each figure."""
from __future__ import annotations

# ---- Okabe-Ito palette (the colourblind-safe standard used across Nature/PNAS figures) ----
NAVY = "#0072B2"     # blue — primary / "ours"
BRICK = "#D55E00"    # vermilion — accent / threshold lines
GREEN = "#009E73"    # bluish green
OCHRE = "#E69F00"    # orange
GREY = "#7A7A7A"
LGREY = "#B4B4B4"
NORMAL = "#0072B2"   # scatter: normal (blue)
ETIO = "#E69F00"     # scatter: etiolated (orange)

# strategy colours (neutral greys/earth for baselines -> strong blue for the proposed method)
STRAT = {"passive": "#AFAFAF", "random": "#E69F00", "coverage": "#009E73",
         "uncertainty": "#0072B2", "online": "#0072B2"}


def apply(base=15):
    """Set global rcParams to an ORIGIN-style look. `base` = base font size (pt).

    OriginLab's convention, which is what most instrumentation and agronomy journals print:
    a closed black box on all four sides, ticks pointing INWARD and mirrored onto the top and
    right axes, no grid, pure black text and rules, and a thin square-cornered legend box.
    This replaces the earlier open-frame (top/right spines hidden, ticks outward) style.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    times = "Times New Roman" if any(f.name == "Times New Roman"
                                     for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [times], "mathtext.fontset": "stix",
        "font.size": base,
        "axes.titlesize": base + 2, "axes.titleweight": "bold", "axes.titlepad": 9,
        "axes.labelsize": base + 0.5, "axes.labelpad": 4, "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.labelsize": base - 1.5, "ytick.labelsize": base - 1.5,
        "legend.fontsize": base - 2.5,
        # ---- the closed box ----
        "axes.linewidth": 1.4, "axes.edgecolor": "black",
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": False,
        # ---- inward, mirrored ticks with minor ticks on ----
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.size": 3, "ytick.minor.size": 3,
        "xtick.major.width": 1.4, "ytick.major.width": 1.4,
        "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.major.pad": 4, "ytick.major.pad": 4,
        # ---- markers: solid fill with a black edge, as Origin draws them ----
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "lines.markeredgewidth": 0.9, "lines.markeredgecolor": "black",
        "scatter.edgecolors": "black",
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "black",
        "legend.fancybox": False, "legend.borderpad": 0.4, "legend.handlelength": 1.8,
    })


# Origin cycles marker SHAPE as well as colour, so a series stays distinguishable in greyscale.
MARKERS = ["s", "o", "^", "v", "D", "<", ">", "p"]


def legend(ax, **kw):
    """Origin-style legend: opaque white, thin square black border, drawn above the data."""
    lg = ax.legend(**kw)
    if lg is not None:
        fr = lg.get_frame()
        fr.set_facecolor("white"); fr.set_edgecolor("black")
        fr.set_linewidth(0.9); fr.set_boxstyle("square", pad=0.4)
        lg.set_zorder(20)
    return lg


def panel_tag(ax, letter, x=-0.13, y=1.06, size=15):
    """Journal-style bold panel label, e.g. (a), in axes-fraction coords (top-left)."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=size, fontweight="bold",
            va="top", ha="left", color="#1a1a1a")
