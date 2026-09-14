"""Shared style for the paper's results figures.

One place for the sizes, fonts and colours the three figures share, so a panel looks
the same wherever it is drawn and the figures match the journal's column widths without
being rescaled in LaTeX.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

#: Figure widths in inches, measured from the journal's own class:
#:     \documentclass[aps,pre,twocolumn]{revtex4-2}
#: gives \columnwidth = 246 pt and \textwidth = 510 pt, in TeX points of 1/72.27 in.
#: A figure drawn at these widths is included at natural size, so its type stays the
#: size set here.
POINTS_PER_INCH = 72.27
COLUMN_WIDTH = 246.0 / POINTS_PER_INCH    # 3.404 in, a single column
PAGE_WIDTH = 510.0 / POINTS_PER_INCH      # 7.057 in, figure* across both columns

#: The journal's text sizes, from the same class: 10 pt main text, \small 9,
#: \footnotesize 8. Nothing in a figure is set larger than the main text.
MAIN_TEXT_PT = 10
SMALL_PT = 9
FOOTNOTE_PT = 8

#: Colours for the swept quantity, dark to light, readable in grey scale.
SWEEP_COLOURS = ["#1b3a6b", "#2a7fb8", "#7fc3e8"]

#: Particle colours, shared by every rendered snapshot so that a species keeps its
#: colour across figures. Named for the particle types in params/particles.json.
PARTICLE_COLOURS = {
    "centerNC": "#e3c23a",
    "centerC": "#d9d9de",
    "patchA": "#2a6fb8",
    "patchB": "#c2453a",
    "anchor": "#f2f2f4",
    "tether": "#f2f2f4",
    "tpeg": "#5aa469",
    "centertpeg": "#5aa469",
    # The mixture's tetraPEG beads, red as in the tPEG renders of Fig. 10.
    "center": "#d9605c",
    "monomer": "#d9605c",
}
DEFAULT_PARTICLE_COLOUR = "#9aa0a6"

#: Colours of the nanocrystal and tetraPEG illustrations in Fig. 10 (panel A and the
#: panel C insets), sampled from those images. The gels of Figs. 9 and 10 take these, so
#: a snapshot matches the pictures beside it. Types not named fall back to
#: PARTICLE_COLOURS.
NANOCRYSTAL_COLOURS = {
    "centerNC": "#ebeb0a",
    "patchA": "#6262e9",
    "center": "#dcdcdc",
    "monomer": "#e96060",
}


def use_paper_style():
    r"""Set the rcParams the figures are drawn with.

    Sizes are the journal's: axis labels at \small, tick labels and legends at
    \footnotesize, panel letters at the main text size. Draw a figure at COLUMN_WIDTH
    or PAGE_WIDTH and include it without scaling, and the type on the page is this size.
    """
    mpl.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": SMALL_PT,
        "axes.labelsize": SMALL_PT,
        "axes.titlesize": SMALL_PT,
        "xtick.labelsize": FOOTNOTE_PT,
        "ytick.labelsize": FOOTNOTE_PT,
        "legend.fontsize": FOOTNOTE_PT,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
    })


def panel_label(ax, letter, x=-0.18, y=1.02, **kwargs):
    """Put a panel letter on an axes, in the paper's style.

    ax: the axes to label.
    letter: the panel letter, e.g. "A".
    x, y: position in axes coordinates.
    kwargs: passed to `ax.text`.
    """
    options = dict(fontsize=MAIN_TEXT_PT, fontweight="bold", va="bottom", ha="left")
    options.update(kwargs)
    return ax.text(x, y, letter, transform=ax.transAxes, **options)


def particle_colour(name):
    """Return the colour for a particle type. name: the type as params/ spells it."""
    return PARTICLE_COLOURS.get(name, DEFAULT_PARTICLE_COLOUR)


def save(fig, path, also_png=True):
    """Write a figure as PDF, and as PNG for quick viewing.

    fig: the figure to write.
    path: the PDF path; the PNG takes the same stem.
    also_png: write the PNG too.
    """
    fig.savefig(path)
    if also_png:
        fig.savefig(str(path).replace(".pdf", ".png"))
    plt.close(fig)
    return path
