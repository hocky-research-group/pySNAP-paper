"""Write figures/paper_figures.ipynb, the notebook that builds the paper's figures.

Kept as a script so the notebook's source is reviewable and regenerable; run it and
commit the .ipynb it writes.
"""

import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])


def as_source(text):
    """Return notebook `source`: one string per line, each but the last newline-ended.

    text: the cell's text.
    """
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + lines[-1:]


def md(text):
    """Return a markdown cell. text: its source."""
    return {"cell_type": "markdown", "metadata": {}, "source": as_source(text)}


def code(text):
    """Return a code cell. text: its source."""
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": as_source(text)}


cells = [
    md("""
# The paper's results figures

Builds Figs. 9, 10 and 11 from the data in this repository. Run the cells in order; each
figure cell writes a PDF into `figures/output/`.

**Snapshots come from OVITO Pro**, rendered once by `render_snapshots.py` into
`figures/snapshots/`. This notebook only places those images; it needs nothing but
numpy, matplotlib and gsd. If a snapshot is missing the panel is left blank and the
figure still builds, so the data panels can be worked on before the renders exist.

```
ovitos render_snapshots.py     # once, or whenever a view or colouring changes
jupyter nbconvert --execute --inplace paper_figures.ipynb
```
"""),
    code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

import paper_style
from paper_style import COLUMN_WIDTH, PAGE_WIDTH, SWEEP_COLOURS, panel_label, save

paper_style.use_paper_style()

HERE = Path.cwd()
REPO = HERE.parent if HERE.name == "figures" else HERE
FIGURES = REPO / "figures"
SNAPSHOTS = FIGURES / "snapshots"
OUTPUT = FIGURES / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("repository:", REPO.name)
print("snapshots :", sorted(p.name for p in SNAPSHOTS.glob("*.png")) or "none rendered yet")
"""),
    code('''
def place_image(ax, name, label=None, label_kwargs=None):
    """Draw a rendered snapshot on an axes, or leave a note if it is not there.

    ax: the axes to draw on.
    name: the image stem under figures/snapshots/.
    label: a panel letter, or None.
    label_kwargs: passed to panel_label.
    """
    path = SNAPSHOTS / f"{name}.png"
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if path.exists():
        ax.imshow(crop_to_content(plt.imread(path)))
    else:
        ax.text(0.5, 0.5, f"{name}.png\\nnot rendered yet", transform=ax.transAxes,
                ha="center", va="center", fontsize=6, color="#999999")
    if label:
        panel_label(ax, label, **(label_kwargs or {}))
    return ax


def crop_to_content(image, pad=0.03, white=0.98):
    """Return an image cropped to its non-white content, with a small margin.

    OVITO renders on a white background with the subject wherever the camera put it;
    cropping to what was drawn lets a snapshot fill its panel.

    image: an (H, W, C) array, floats in [0, 1] or integers (as TIFFs load).
    pad: margin kept around the content, as a fraction of its larger side.
    white: channel value above which a pixel counts as background.
    """
    if np.issubdtype(image.dtype, np.integer):
        image = image.astype(float) / np.iinfo(image.dtype).max
    rgb = image[..., :3]
    drawn = np.any(rgb < white, axis=-1)
    if image.shape[-1] == 4:
        drawn &= image[..., 3] > 0.02
    rows, cols = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
    if rows.size == 0:
        return image
    margin = int(pad * max(rows[-1] - rows[0], cols[-1] - cols[0]))
    top, bottom = max(rows[0] - margin, 0), min(rows[-1] + margin + 1, image.shape[0])
    left, right = max(cols[0] - margin, 0), min(cols[-1] + margin + 1, image.shape[1])
    return image[top:bottom, left:right]


def trim(image, border=0.02):
    """Return an image with a fraction of each edge removed.

    OVITO leaves white around a zoomed view; cropping it keeps panels tight.

    image: an (H, W, C) array.
    border: fraction of each side to drop.
    """
    height, width = image.shape[:2]
    dy, dx = int(height * border), int(width * border)
    return image[dy:height - dy, dx:width - dx]
'''),
    md("""
## Fig. 9 — the patchy colloid

Panels B and C read `NC/results/data/`, written by `NC/analyze/`. Panel A needs the
dynamic-bond time series from `analyze/extract_traj.py`; its inset is the OVITO gel.
"""),
    code('''
from matplotlib.ticker import MultipleLocator

KON_VALUES = [2.0, 10.0, 50.0]
EPSILON = 8.0
NC = REPO / "NC"


def key(kon, epsilon=EPSILON):
    """Return the suffix the analysis scripts use, e.g. 'eps8_kon10'."""
    return f"eps{epsilon:g}_kon{kon:g}"


def stretched_exponential(t, tau, beta):
    """Return exp(-(t/tau)**beta). t: lag. tau: time constant. beta: exponent."""
    return np.exp(-((t / tau) ** beta))


#: From NC/analyze/spoint_config.py: the production run continues the equilibration
#: step counter, a tau is 1000 steps, and every one of the 2000 colloids has six arms.
EQUIL_STEPS = 500_000
STEPS_PER_TAU = 1000
MAX_DYNAMIC_BONDS = 2000 * 6 // 2


def nc_bond_fraction(ax):
    """Panel A: the fraction of dynamic bonds against time, one curve per rate.

    Reads the caches extract_traj.py writes, which hold the raw step and bond counts.
    """
    drawn = 0
    for colour, kon in zip(SWEEP_COLOURS, KON_VALUES):
        found = sorted((NC / "results" / "cache").glob(f"*kon{kon:g}*.npz"))
        if not found:
            continue
        data = np.load(found[0])
        if "steps" not in data or "n_dynamic" not in data:
            continue
        lag = (data["steps"].astype(float) - EQUIL_STEPS) / STEPS_PER_TAU
        ax.plot(lag, data["n_dynamic"].astype(float) / MAX_DYNAMIC_BONDS, color=colour,
                label=rf"$k_\\mathrm{{on}} = {kon:g}$")
        drawn += 1
    ax.set_xscale("log")
    ax.set_xlabel(r"$t\\ (\\tau)$")
    ax.set_ylabel("dynamic bond fraction")
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    if drawn:
        # Upper left is empty on a log time axis: bonding starts low and rises late.
        ax.legend(loc="upper left")
    else:
        ax.text(0.35, 0.5, "run NC/analyze/extract_traj.py", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.5, color="#999999")
    panel_label(ax, "A")


def nc_bond_correlation(ax):
    """Panel B: the bond correlation C(t), the continuous C_c(t) and exp(-k_off t).

    C(t) counts a bond present after t even if it broke and re-formed in between;
    C_c(t), from every formation and break in the production event logs
    (NC/analyze/bondcorr_events_kon.py), counts only bonds that never broke.
    """
    from matplotlib.lines import Line2D

    data = np.load(NC / "results" / "data" / "bondcorr_kon.npz")
    events = np.load(NC / "results" / "bondcorr_events" / "bondcorr_events_kon.npz")
    for colour, kon in zip(SWEEP_COLOURS, KON_VALUES):
        k = key(kon)
        t_frames = data[f"t_tau_{k}"]
        ax.plot(t_frames, data[f"C_{k}"], color=colour,
                label=rf"$k_\\mathrm{{on}} = {kon:g}$")
        # Event lags reach down to one sweep; from 1 tau they show all of C_c's decay.
        t = events[f"{k}_t"]
        shown = (t >= 1.0) & (t <= t_frames.max())
        ax.plot(t[shown], events[f"{k}_Cc_patch"][shown], "--", color=colour)
        # exp(-k_off t) as sparse markers: drawn as a line it would hide C_c beneath it.
        k_off = float(events[f"{k}_koff"])
        marks = np.geomspace(0.05 / k_off, 3.0 / k_off, 7)
        ax.plot(marks, np.exp(-k_off * marks), "o", ms=2.5, mfc="none", mew=0.6,
                color=colour)
    ax.set_xscale("log")
    ax.set_xlim(1.0, t_frames.max() * 1.2)
    ax.set_xlabel(r"$t\\ (\\tau)$")
    ax.set_ylabel("bond correlation")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.add_artist(ax.legend(loc="lower left"))
    styles = [Line2D([], [], color="0.3", ls="-", label=r"$C(t)$"),
              Line2D([], [], color="0.3", ls="--", label=r"$C_\\mathrm{c}(t)$"),
              Line2D([], [], color="0.3", ls="none", marker="o", ms=2.5, mfc="none",
                     mew=0.6, label=r"$e^{-k_\\mathrm{off} t}$")]
    # Tight spacing keeps it above the k_on = 2 curve in the upper right.
    ax.legend(handles=styles, loc="upper right", labelspacing=0.2, borderaxespad=0.2)
    panel_label(ax, "B")


def nc_scattering(ax):
    """Panel C: F_s(k*, t) with fits, and S(k) inset. Returns the fitted exponents."""
    fskt = np.load(NC / "results" / "data" / "fskt_kon_kstar.npz")
    exponents = []
    for colour, kon in zip(SWEEP_COLOURS, KON_VALUES):
        k = key(kon)
        lag = fskt[f"t_tau_{k}"]
        ax.plot(lag, fskt[f"fskt_{k}"], color=colour,
                label=rf"$k_\\mathrm{{on}} = {kon:g}$")
        beta, tau = float(fskt[f"beta_{k}"]), float(fskt[f"tau_s_{k}"])
        exponents.append(beta)
        fine = np.logspace(np.log10(lag[lag > 0].min()), np.log10(lag.max()), 200)
        ax.plot(fine, stretched_exponential(fine, tau, beta), "--", color=colour, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$t\\ (\\tau)$")
    ax.set_ylabel(r"$F_s(k^*, t)$")
    # The first lag has already decayed to about 0.6, so 0.8 is headroom enough.
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    # Right of centre, below the S(k) inset: the curves have decayed to zero there.
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.2))
    panel_label(ax, "C")

    inset = ax.inset_axes([0.55, 0.55, 0.43, 0.42])
    structure = np.load(NC / "results" / "data" / "sk_kon.npz")
    for colour, kon in zip(SWEEP_COLOURS, KON_VALUES):
        k = key(kon)
        inset.plot(structure[f"k_{k}"], structure[f"S_{k}"], color=colour, lw=0.8)
    inset.set_xscale("log")
    inset.set_yscale("log")
    inset.set_xlabel(r"$k\\ (\\sigma^{-1})$", fontsize=6, labelpad=1)
    inset.set_ylabel(r"$S(k)$", fontsize=6, labelpad=1)
    inset.tick_params(labelsize=5.5, pad=1)
    return exponents
'''),
    code("""
fig, axes = plt.subplots(3, 1, figsize=(COLUMN_WIDTH, 6.4))
nc_bond_fraction(axes[0])
# The gel fills the empty lower right, under the plateau, pinned to that corner.
place_image(axes[0].inset_axes([0.5, 0.025, 0.485, 0.72]), "nc_gel_kon50").set_anchor("SE")
nc_bond_correlation(axes[1])
exponents = nc_scattering(axes[2])
fig.subplots_adjust(hspace=0.38)
save(fig, OUTPUT / "NCsim.pdf")
display(Image(filename=str(OUTPUT / "NCsim.png")))
print("stretched-exponential exponents:", ", ".join(f"{b:.2f}" for b in exponents))
"""),
    md("""
## Fig. 10 — the tetraPEG and colloid mixture

Panel A is the tPEG and nanocrystal illustration of the original figure, cropped from it
into `mixture/results/panel_a_tpeg_nanocrystal.png`; panel B the OVITO boxes rendered from
the last frame of each composition; panel C the multiply bonded pairs from
`mixture/analyze/calculate_multibond_batch.py`, computed as its `plot_scaled_comparison`
does, with the original triple-bonded tPEG and double-bonded NC pictures as insets.
"""),
    code('''
from matplotlib.lines import Line2D

MIXTURE = REPO / "mixture"
NC_PANELS = [400, 800, 1200, 1600, 1800, 2000]
#: Colours and markers of mixture/analyze/plot_multibond_batch.py.
PAIR_STYLE = {
    "tpeg_tpeg": ("#2e7d32", "o", "tPEG–tPEG"),
    "tpeg_nc": ("#1565c0", "s", "tPEG–NC"),
    "nc_nc": ("#c62828", "^", "NC–NC"),
}


def load_multibond(nc, epsilon=10, eta=0.05):
    """Return one composition's time-averaged pair counts as a dict of arrays.

    nc: nanocrystals in the system.
    epsilon: bond energy, as in the file name.
    eta: packing fraction, as in the file name.
    """
    path = MIXTURE / "results" / "data" / f"multibond_nc{nc}_eps{epsilon:g}_eta{eta:g}.npz"
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def per_molecule(record, pair, molecules, bonds):
    """Return (mean, std) of pairs per molecule at each bond multiplicity.

    record: a load_multibond result.
    pair: "tpeg_tpeg", "tpeg_nc" or "nc_nc".
    molecules: the count divided by, the system's tPEGs or NCs.
    bonds: the multiplicities to report; one not observed counts zero.
    """
    k = [int(x) for x in np.atleast_1d(record["k_list"])]
    mean = dict(zip(k, np.atleast_1d(record[f"counts_{pair}_mean"]).astype(float)))
    std = dict(zip(k, np.atleast_1d(record[f"counts_{pair}_std"]).astype(float)))
    return (np.array([mean.get(b, 0.0) for b in bonds]) / molecules,
            np.array([std.get(b, 0.0) for b in bonds]) / molecules)


def mixture_multiplicity(ax_tpeg, ax_nc, compositions=(400, 1600)):
    """Panel C: pairs joined by one to four bonds, per tPEG and per NC.

    Returns the legend handles. Solid lines for the first composition, dashed for the
    second; error bars are the standard deviation over the averaged frames.

    ax_tpeg: axes for pairs per tPEG (tPEG-tPEG and tPEG-NC).
    ax_nc: axes for pairs per NC (tPEG-NC and NC-NC).
    compositions: the two NC counts compared.
    """
    records = {nc: load_multibond(nc) for nc in compositions}
    bonds = sorted({int(k) for record in records.values()
                    for k in np.atleast_1d(record["k_list"])})
    for nc, line in zip(compositions, ("-", "--")):
        record = records[nc]
        for ax, molecules, pairs in ((ax_tpeg, int(record["Nt"]), ("tpeg_tpeg", "tpeg_nc")),
                                     (ax_nc, int(record["Nc"]), ("tpeg_nc", "nc_nc"))):
            if molecules <= 0:
                continue
            for pair in pairs:
                colour, marker, _ = PAIR_STYLE[pair]
                mean, std = per_molecule(record, pair, molecules, bonds)
                ax.errorbar(bonds, mean, yerr=std, fmt=marker + line, color=colour,
                            lw=1.0, ms=3, capsize=1.5)
    for ax, label in ((ax_tpeg, "pairs per tPEG"), (ax_nc, "pairs per NC")):
        ax.set_xticks(bonds)
        ax.set_xlabel("bonds per pair")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    ax_nc.tick_params(labelleft=False)
    handles = [Line2D([], [], color=c, marker=m, ls="-", lw=1.0, ms=3, label=name)
               for c, m, name in PAIR_STYLE.values()]
    handles += [Line2D([], [], color="black", ls=line, lw=1.0, label=f"{nc} NCs")
                for nc, line in zip(compositions, ("-", "--"))]
    return handles


def image_axes(ax, path):
    """Draw an image file on an axes with no frame, cropped to its content.

    ax: the axes to draw on.
    path: the image file.
    """
    ax.imshow(crop_to_content(plt.imread(path)))
    ax.axis("off")
    return ax
'''),
    code("""
#: Layout in inches. Two columns of about equal width share a top and a bottom edge: the
#: snapshots set the height of B, and A with C beneath it fills the same height on the left.
LEFT_W, RIGHT_X = 3.36, 3.60
RIGHT_W = PAGE_WIDTH - RIGHT_X
GAP, TITLE = 0.04, 0.16
A_WIDTH, A_GAP = 2.7, 0.14
C_LEFT, C_BETWEEN, C_BELOW = 0.42, 0.40, 0.58
PANEL_A = MIXTURE / "results" / "panel_a_tpeg_nanocrystal.png"

box_w = (RIGHT_W - 2 * GAP) / 3
shapes = [crop_to_content(plt.imread(SNAPSHOTS / f"mixture_nc{nc}.png")).shape
          for nc in NC_PANELS]
box_h = box_w * max(rows / cols for rows, cols, _ in shapes)
height = 2 * (TITLE + box_h) + GAP
image_a = crop_to_content(plt.imread(PANEL_A))
a_h = A_WIDTH * image_a.shape[0] / image_a.shape[1]
fig = plt.figure(figsize=(PAGE_WIDTH, height))


def axes_at(x, y, w, h, **kwargs):
    '''Add axes placed in inches from the figure's lower left corner.'''
    return fig.add_axes([x / PAGE_WIDTH, y / height, w / PAGE_WIDTH, h / height], **kwargs)


def letter(x, y, text):
    '''Put a panel letter with its top left corner at (x, y) inches.'''
    fig.text(x / PAGE_WIDTH, y / height, text, fontsize=paper_style.MAIN_TEXT_PT,
             fontweight="bold", ha="left", va="top")


ax_a = image_axes(axes_at((LEFT_W - A_WIDTH) / 2 + 0.1, height - a_h, A_WIDTH, a_h), PANEL_A)
letter(0.0, height, "A")

c_top = height - a_h - A_GAP
c_w = (LEFT_W - C_LEFT - C_BETWEEN) / 2
ax_tpeg = axes_at(C_LEFT, C_BELOW, c_w, c_top - C_BELOW)
ax_nc = axes_at(C_LEFT + c_w + C_BETWEEN, C_BELOW, c_w, c_top - C_BELOW, sharey=ax_tpeg)
handles = mixture_multiplicity(ax_tpeg, ax_nc)
image_axes(ax_tpeg.inset_axes([0.36, 0.34, 0.62, 0.62]), MIXTURE / "results" / "triplebond.tiff")
image_axes(ax_nc.inset_axes([0.34, 0.44, 0.64, 0.52]), MIXTURE / "results" / "NC_doublebond.tiff")
letter(0.0, c_top + 0.08, "C")
# A legend fills column by column: interleave so the pair types read across the first
# row and the compositions across the second.
pairs, compositions = handles[:3], handles[3:]
handles = [pairs[0], compositions[0], pairs[1], compositions[1], pairs[2]]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((LEFT_W / 2 + 0.1) / PAGE_WIDTH, 0.0),
           ncol=3, frameon=False, fontsize=paper_style.FOOTNOTE_PT - 1, handlelength=1.8,
           columnspacing=1.2, borderaxespad=0.0, borderpad=0.0, labelspacing=0.25)

for index, nc in enumerate(NC_PANELS):
    row, column = divmod(index, 3)
    y = height - (row + 1) * (TITLE + box_h) - row * GAP
    ax = place_image(axes_at(RIGHT_X + column * (box_w + GAP), y, box_w, box_h), f"mixture_nc{nc}")
    tpegs = int(load_multibond(nc)["Nt"])
    ax.set_title(f"{nc} NCs, {tpegs} tPEGs", fontsize=paper_style.FOOTNOTE_PT - 1, pad=2)
letter(RIGHT_X - 0.16, height, "B")
save(fig, OUTPUT / "composite.pdf")
display(Image(filename=str(OUTPUT / "composite.png")))
"""),
    md("""
## Fig. 11 — the DNA-coated emulsion droplets

Panel A is the OVITO droplet pair, B the adhesion patch projected across the droplet
axis, and C the geometry with the outer radius against the square root of the diameter.
All three come from the rigid-core droplets (`emulsion_rigid_core/`), run for 20000 tau
at each diameter; panel C reads `emulsion_rigid_core/analyze/outer_radius_vs_D.py`'s output.
"""),
    code('''
RIGID_CORE = REPO / "emulsion_rigid_core"
FRAMES = FIGURES / "frames"


def read_outer_vs_diameter(path):
    """Return (diameters, radii, errors, fitted c) from an rpatch_outer_*_vs_D.dat file."""
    diameters, radii, errors, coefficient = [], [], [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            if "c = " in line:
                coefficient = float(line.split("c = ")[1].split()[0])
            continue
        if not line.strip():
            continue
        f = line.split()
        diameters.append(float(f[0]))
        radii.append(float(f[6]))
        errors.append(float(f[7]))
    return np.array(diameters), np.array(radii), np.array(errors), coefficient


def droplet_frame(diameter=100):
    """Return the last production frame for one geometry, or None.

    Reads the single-frame file extracted from the production trajectory into
    figures/frames/, rigid_D{diameter}_last.gsd.

    diameter: the droplet diameter.
    """
    import gsd.hoomd
    path = FRAMES / f"rigid_D{diameter}_last.gsd"
    if not path.exists():
        return None
    with gsd.hoomd.open(str(path)) as traj:
        return traj[-1]


def emulsion_projection(ax, frame):
    """Panel B: the adhesion patch projected onto the plane across the droplet axis."""
    if frame is None:
        ax.text(0.5, 0.5, "no production trajectory yet", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.5, color="#999999")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    names = np.array(frame.particles.types)[frame.particles.typeid]
    positions = np.asarray(frame.particles.position, dtype=float)
    box = np.asarray(frame.configuration.box[:3], dtype=float)
    centres = positions[names == "centerC"]
    separation = centres[1] - centres[0]
    separation -= box * np.round(separation / box)
    axis = separation / np.linalg.norm(separation)

    relative = positions - (centres[0] + 0.5 * separation)
    relative -= box * np.round(relative / box)
    first = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(first) < 1e-8:
        first = np.cross(axis, [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)

    for species in ("patchA", "patchB"):
        chosen = relative[names == species]
        ax.plot(chosen @ first, chosen @ second, "o", ms=1.2, markeredgewidth=0,
                color=paper_style.PARTICLE_COLOURS[species])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x\\ (\\sigma)$")
    ax.set_ylabel(r"$y\\ (\\sigma)$")


def emulsion_outer_radius(ax):
    """Panel C: the patch outer radius against the square root of the diameter."""
    path = RIGID_CORE / "results" / "data" / "rpatch_outer_topn5_vs_D.dat"
    diameters, radii, errors, coefficient = read_outer_vs_diameter(path)
    root = np.sqrt(diameters)
    ax.errorbar(root, radii, yerr=errors, fmt="o", color=SWEEP_COLOURS[0], capsize=2,
                markeredgewidth=0, label="simulation")
    if coefficient is not None:
        line = np.linspace(0, root.max() * 1.05, 50)
        ax.plot(line, coefficient * line, "--", color="#c2453a", lw=1.0,
                label=rf"$c\\sqrt{{D}},\\ c = {coefficient:.3g}$")
    ax.set_xlabel(r"$\\sqrt{D}\\ (\\sigma^{1/2})$")
    ax.set_ylabel(r"$r_\\mathrm{outer}\\ (\\sigma)$")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")


def ring_geometry(ax):
    """Panel C, upper: the construction relating the patch outer radius to the droplet radius.

    Two droplets with surface-to-surface gap 2*delta, their binding-site shells at R + 1.5,
    and the right triangle O-F-P with OP = R + 1.5, OF = R + delta - l and FP = r, the
    reaction bond P-P' of length 2l across the mid-plane. Drawn to illustrate, not to scale.

    ax: the axes to draw on.
    """
    radius, shell, delta, ell = 4.0, 5.4, 0.5, 1.3
    red, dark, grey, green = "#c2453a", "#404040", "#6b6b70", "#2b7a2b"
    small = paper_style.FOOTNOTE_PT
    left, right = np.array([0.0, 0.0]), np.array([2 * (radius + delta), 0.0])
    middle = radius + delta
    x_p = middle - ell
    r = np.sqrt(shell ** 2 - x_p ** 2)
    p, f, p_other = np.array([x_p, r]), np.array([x_p, 0.0]), np.array([middle + ell, r])

    for centre, face in ((left, "#e9edf3"), (right, "#f1f1f3")):
        ax.add_patch(plt.Circle(centre, radius, fc=face, ec=grey, lw=0.8, zorder=2))
        ax.add_patch(plt.Circle(centre, shell, fill=False, ec=grey, lw=0.6,
                                ls=(0, (4, 3)), zorder=1))
    ax.add_patch(plt.Polygon([left, f, p], closed=True, fill=False, ec=red, lw=1.2, zorder=4))
    corner = 0.34
    ax.plot([f[0], f[0] - corner, f[0] - corner, f[0]], [0, 0, corner, corner],
            color=red, lw=0.7, zorder=5)
    ax.plot([p[0], p_other[0]], [p[1], p_other[1]], color=dark, lw=1.2, zorder=5)
    ax.plot(*p, "o", ms=4, color=paper_style.PARTICLE_COLOURS["patchA"], zorder=7)
    ax.plot(*p_other, "o", ms=4, color=paper_style.PARTICLE_COLOURS["patchB"], zorder=7)
    ax.plot(*left, "o", ms=2.5, color=grey, zorder=7)
    ax.plot(*f, "o", ms=2.5, color=red, zorder=7)

    label = dict(fontsize=small, zorder=8, clip_on=False)
    ax.annotate("$P$", p, textcoords="offset points", xytext=(-3, 5), ha="center",
                color=red, **label)
    ax.annotate("$P'$", p_other, textcoords="offset points", xytext=(4, 4), color=dark,
                **label)
    ax.annotate("$O$", left, textcoords="offset points", xytext=(-6, -7), ha="center",
                color=grey, **label)
    ax.annotate("$F$", f, textcoords="offset points", xytext=(2, -3), ha="left", va="top",
                color=red, **label)
    # R + 1.5 set just outside the hypotenuse, parallel to it, towards P and clear of O.
    angle = np.arctan2(r, x_p)
    normal = np.array([-np.sin(angle), np.cos(angle)])
    anchor = left + 0.45 * (p - left) + 0.3 * normal
    ax.text(*anchor, r"$R+1.5$", rotation=np.degrees(angle), rotation_mode="anchor",
            ha="center", va="bottom", color=red, **label)
    # Everything named along the axis hangs just under it, spaced far enough apart
    # along it that the labels do not collide.
    ax.text(0.5 * (left[0] + f[0]), -0.25, r"$R+\\delta-\\ell$", ha="center", va="top",
            color=red, **label)
    ax.text(f[0] + 0.22, 0.5 * r, r"$r$", ha="left", va="center", color=red, **label)
    ax.text(0.5 * (p[0] + p_other[0]), r + 0.2, r"$2\\ell$", ha="center", va="bottom",
            color=dark, **label)
    ax.annotate("", xy=(radius, 0), xytext=(right[0] - radius, 0),
                arrowprops=dict(arrowstyle="<->", color=green, lw=0.8, shrinkA=0, shrinkB=0),
                zorder=6)
    ax.text(right[0] - radius + 0.2, -0.35, r"$2\\delta$", ha="left", va="top", color=green,
            **label)

    # Framed on the triangle and the gap; the far sides of the droplets are left out.
    ax.set_xlim(left[0] - 2.0, right[0] + 2.0)
    ax.set_ylim(-2.4, r + 1.3)
    # Keep circles round by sizing the axes box to the drawing, so the whole construction
    # scales with the width it is given.
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
'''),
    code("""
from matplotlib.patches import ConnectionPatch, Rectangle

#: Layout in inches, as for Fig. 10 (whose axes_at and letter place into the current fig
#: and height): A the droplet pair over a close-up of its adhesion ring, B the ring
#: projected for the smallest and largest droplets, C the construction over the fit. The
#: three columns share the figure's top and bottom edges.
height = 2.9
fig = plt.figure(figsize=(PAGE_WIDTH, height))
BOTTOM = 0.42
RING_DIAMETERS = (50, 200)
#: Width across the close-up at the ring, from render_snapshots.py's droplet_ring_D100.
RING_VIEW_WIDTH, PAIR_SPAN = 36.0, 2 * 100.0 + 1.0

# A: the pair, and the close-up joined to the neck it magnifies.
pair_image = crop_to_content(plt.imread(SNAPSHOTS / "droplet_pair_D100.png"))
pair_w = 2.9
pair_h = pair_w * pair_image.shape[0] / pair_image.shape[1]
ax_pair = place_image(axes_at(0.0, height - pair_h, pair_w, pair_h), "droplet_pair_D100")
letter(0.0, height, "A")

drawn = np.any(pair_image[..., :3] < 0.98, axis=-1)
columns = drawn.sum(axis=0)
middle = slice(int(0.3 * columns.size), int(0.7 * columns.size))
neck_col = middle.start + int(np.argmin(columns[middle]))
neck_row = float(np.flatnonzero(drawn[:, neck_col]).mean())
half = 0.5 * RING_VIEW_WIDTH / PAIR_SPAN * np.ptp(np.flatnonzero(columns))
ax_pair.add_patch(Rectangle((neck_col - half, neck_row - half), 2 * half, 2 * half,
                            fill=False, ec="#404040", lw=0.6))

ring_size = height - pair_h - 0.1
ax_ring = axes_at(0.5 * (pair_w - ring_size), 0.0, ring_size, ring_size)
ax_ring.imshow(plt.imread(SNAPSHOTS / "droplet_ring_D100.png"))
ax_ring.set_xticks([])
ax_ring.set_yticks([])
for side in ax_ring.spines.values():
    side.set_color("#404040")
    side.set_linewidth(0.6)
for corner_x, ring_x in ((neck_col - half, 0.0), (neck_col + half, 1.0)):
    fig.add_artist(ConnectionPatch(xyA=(corner_x, neck_row + half), coordsA=ax_pair.transData,
                                   xyB=(ring_x, 1.0), coordsB=ax_ring.transAxes,
                                   color="#404040", lw=0.5))

# B: the smallest and the largest droplets, one above the other.
# Titles name the diameter; the lower plot's x label serves both.
b_x, b_size = 3.36, 0.92
for row, diameter in enumerate(RING_DIAMETERS):
    y = height - 0.17 - b_size if row == 0 else BOTTOM
    ax = axes_at(b_x, y, b_size, b_size)
    emulsion_projection(ax, droplet_frame(diameter))
    ax.set_title(rf"$D = {diameter}\\sigma$", fontsize=paper_style.FOOTNOTE_PT, pad=2)
    if row == 0:
        ax.set_xlabel("")
letter(b_x - 0.44, height, "B")

# C: the construction above a fit plot about a fifth shorter than before.
c_x, plot_h, c_gap = 4.82, 1.0, 0.1
c_w = PAGE_WIDTH - c_x - 0.02
ax_fit = axes_at(c_x, BOTTOM, c_w, plot_h)
emulsion_outer_radius(ax_fit)
# The construction as wide as the plot beneath it, its height set by its own proportions.
ax_geometry = axes_at(c_x, BOTTOM + plot_h + c_gap, c_w, height - BOTTOM - plot_h - c_gap)
ring_geometry(ax_geometry)
ax_geometry.set_anchor("S")
letter(c_x - 0.46, height, "C")
# The close-up ends level with the lowest x-axis label of B and C, and shrinks to fit
# beneath the pair; its connectors follow, being drawn in its axes coordinates.
fig.canvas.draw()
label_bottom = min(a.xaxis.label.get_window_extent().y0 for a in (ax, ax_fit)) / fig.dpi
ring_size = height - pair_h - 0.1 - label_bottom
ax_ring.set_position([0.5 * (pair_w - ring_size) / PAGE_WIDTH, label_bottom / height,
                      ring_size / PAGE_WIDTH, ring_size / height])
save(fig, OUTPUT / "droplet.pdf")
display(Image(filename=str(OUTPUT / "droplet.png")))
"""),
    md("""
## Fig. S2 — throughput of the rigid-core droplets

Time steps per second against the number of tether beads per droplet, for two droplets
of diameter 100 with 800 binding sites each, on one L40S. Reads
`emulsion_rigid_core/results/data/core_bead_benchmark_L40S.dat`.
"""),
    code('''
def read_benchmark(path):
    """Return (beads, anchors per bead, time steps per second) from the benchmark file.

    path: the whitespace-separated table, comment lines starting with '#'.
    """
    table = np.loadtxt(path, comments="#")
    return table[:, 0], table[:, 1], table[:, 2]


def core_bead_benchmark(ax, patches=800):
    """Draw throughput against the number of tether beads, with anchors per bead on top.

    ax: the axes to draw on.
    patches: binding sites per droplet, P, for the upper axis.
    """
    beads, _, tps = read_benchmark(RIGID_CORE / "results" / "data"
                                   / "core_bead_benchmark_L40S.dat")
    dark, light = SWEEP_COLOURS[0], SWEEP_COLOURS[2]
    best = int(np.argmax(tps))

    ax.fill_between(beads, 0, tps / 1000, color=light, alpha=0.35, lw=0)
    ax.plot(beads, tps / 1000, "-", color=dark, lw=1.2, zorder=2)
    ax.plot(beads, tps / 1000, "o", ms=4.2, mfc="white", mec=dark, mew=1.0, zorder=3)
    ax.plot(beads[best], tps[best] / 1000, "o", ms=5.2, color="#c2453a", zorder=4)
    ax.axhline(tps[0] / 1000, color="#8f8f93", lw=0.6, ls=(0, (3, 2)), zorder=1)

    ax.annotate(rf"$\\times${tps[best] / tps[0]:.1f}",
                xy=(beads[best], tps[best] / 1000), xytext=(beads[best] * 0.22, tps[best] / 1000 * 1.06),
                fontsize=paper_style.SMALL_PT, color="#c2453a", ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color="#c2453a", lw=0.6))
    ax.text(beads[-1], tps[0] / 1000 + 0.1, "all tethers on one bead",
            fontsize=paper_style.FOOTNOTE_PT - 1, color="#6b6b70", ha="right", va="bottom")

    ax.set_xscale("log")
    ax.set_xlim(0.8, 1000)
    ax.set_ylim(0, tps.max() / 1000 * 1.18)
    ax.set_xlabel(r"tether beads per droplet, $n$")
    ax.set_ylabel(r"throughput ($10^3$ steps s$^{-1}$)")
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1000"])

    def per_bead(values):
        """Map between beads and anchors per bead, P/x, both ways; x > 0 on a log axis."""
        return patches / np.maximum(values, 1e-12)

    top = ax.secondary_xaxis("top", functions=(per_bead, per_bead))
    top.set_xticks([800, 200, 40, 10, 1])
    top.set_xticklabels(["800", "200", "40", "10", "1"])
    top.set_xlabel(r"anchors per bead, $P/n$", labelpad=4)
    ax.tick_params(axis="x", which="both", top=False)
'''),
    code("""
fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.3))
core_bead_benchmark(ax)
save(fig, OUTPUT / "rigid_core_benchmark.pdf")
display(Image(filename=str(OUTPUT / "rigid_core_benchmark.png")))
"""),
    md("""
## What was written

The PDFs go into `figures/output/`, named as the manuscript includes them:
`NCsim.pdf`, `composite.pdf`, `droplet.pdf`, and `rigid_core_benchmark.pdf` (Fig. S2 of the Supplemental Material).
"""),
    code("""
for pdf in sorted(OUTPUT.glob("*.pdf")):
    print(f"{pdf.name:16s} {pdf.stat().st_size / 1024:6.0f} kB")
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"wrote {OUT} with {len(cells)} cells")
