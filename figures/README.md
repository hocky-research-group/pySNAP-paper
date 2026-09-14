# The paper's results figures

Builds Figs. 9, 10 and 11 from the data in this repository, in two steps.

```bash
ovitos render_snapshots.py                                  # snapshots, once
jupyter nbconvert --execute --inplace paper_figures.ipynb    # the figures
```

`render_snapshots.py` renders every snapshot the figures need into `snapshots/`, with
OVITO Pro. `paper_figures.ipynb` does everything else — reads the processed data, draws
the plots, places those images, and writes `output/NCsim.pdf`, `output/composite.pdf`
and `output/droplet.pdf`, named as the manuscript includes them.

Keeping the two apart means the figures rebuild from plain Python: the notebook needs
only numpy, matplotlib and gsd, and a snapshot has to be re-rendered only when its view
or colouring changes. A missing snapshot leaves its panel blank and the figure still
builds, so the data panels can be worked on before the renders exist.

## Sized for the journal

`paper_style.py` holds the widths and type sizes, measured from the journal's own class
(`\documentclass[aps,pre,twocolumn]{revtex4-2}`):

| | |
| --- | --- |
| `COLUMN_WIDTH` | 246 pt = 3.404 in, one column |
| `PAGE_WIDTH` | 510 pt = 7.057 in, a `figure*` across both |
| main text | 10 pt — panel letters |
| `\small` | 9 pt — axis labels |
| `\footnotesize` | 8 pt — tick labels, legends |

Draw at those widths and include without scaling — `\includegraphics{...}`, no `width=`
— and the type on the page is the size set here. Nothing in a figure is larger than the
journal's main text.

## What each figure needs

| Figure | Panels from data | Panels from OVITO |
| --- | --- | --- |
| `NCsim.pdf` (Fig. 9) | B bond correlation, C F<sub>s</sub>(k\*,t) and S(k) | A inset: gel at k<sub>on</sub> = 50 |
| `composite.pdf` (Fig. 10) | A schematic (drawn), C bond multiplicity | B six boxes across the sweep |
| `droplet.pdf` (Fig. 11) | B patch projection, C outer radius vs √D | A droplet pair |

The data panels read `<example>/results/data/`, written by the analysis scripts in
`<example>/analyze/`. Two are not yet wired, and say so when the notebook runs:

- **Fig. 9A**, the dynamic-bond time series, needs `NC/analyze/extract_traj.py` run over
  the production trajectories, which writes into `NC/results/cache/`.
- **Fig. 10C**, the bond multiplicities, needs
  `mixture/analyze/calculate_multibond_batch.py`; `mixture/results/data/` ships empty.

## Editing the notebook

The notebook is generated, so that its source can be reviewed as a diff. Change it in
place as a notebook, or regenerate it from the builder kept alongside the analysis
scripts if the structure needs to change wholesale.
