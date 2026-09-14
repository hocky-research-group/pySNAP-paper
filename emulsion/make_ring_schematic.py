#!/usr/bin/env python
"""Schematic for the outer bonded-patch ring radius (two-shell intersection).

Draws the right triangle O-F-P used in the geometric model
    r_outer^2 = (R + 1.5)^2 - (R + delta - l)^2 ,
two colloids in contact (surface-to-surface gap 2*delta), their dashed patch
shells, and the reaction bond P-P'. All lengths are drawing units and NOT to
scale -- this is a schematic.

Usage:  python make_ring_schematic.py
Writes: ring_radius_schematic.png / .pdf next to this script.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- drawing parameters (schematic, not to scale) ----
R = 4.0        # colloid core radius
shell = 5.4    # patch-shell radius (= R + patch height)
delta = 0.5    # half the surface-to-surface gap
ell = 1.3      # outer-patch axial offset inside the mid-plane (sets F's x)
OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({"font.size": 14, "mathtext.fontset": "cm", "font.family": "serif"})
fig, ax = plt.subplots(figsize=(8.5, 5.4))

OA = np.array([0.0, 0.0])
OB = np.array([2 * (R + delta), 0.0])
mid = R + delta
xP = mid - ell
r = np.sqrt(shell**2 - xP**2)
P = np.array([xP, r]); F = np.array([xP, 0.0]); PB = np.array([mid + ell, r])

# solid cores
ax.add_patch(plt.Circle(OA, R, fill=True, fc="#e8eef7", ec="#2b4c7e", lw=1.6, zorder=2))
ax.add_patch(plt.Circle(OB, R, fill=True, fc="#f0f0f0", ec="#7a7a7a", lw=1.6, zorder=2))
# dashed patch shells
ax.add_patch(plt.Circle(OA, shell, fill=False, ec="#2b4c7e", lw=1.0, ls=(0, (5, 4)), zorder=1))
ax.add_patch(plt.Circle(OB, shell, fill=False, ec="#8a8a8a", lw=1.0, ls=(0, (5, 4)), zorder=1))

# right triangle O - F - P
ax.add_patch(plt.Polygon([OA, F, P], closed=True, fill=False, ec="#b02020", lw=2.4, zorder=4))
s = 0.34
ax.plot([F[0], F[0] - s, F[0] - s, F[0]], [F[1], F[1], F[1] + s, F[1] + s],
        color="#b02020", lw=1.3, zorder=5)

# patches + reaction bond
ax.plot([P[0], PB[0]], [P[1], PB[1]], color="#404040", lw=2.2, zorder=5)
ax.plot(*P, "o", ms=10, color="#b02020", zorder=7)
ax.plot(*PB, "o", ms=10, color="#404040", zorder=7)
ax.plot(*OA, "o", ms=6, color="#2b4c7e", zorder=7)
ax.plot(*F, "o", ms=5, color="#b02020", zorder=7)

# vertex labels (P straight above, clear of bond/hypotenuse)
ax.annotate("$P$", P, textcoords="offset points", xytext=(-3, 12), ha="center", fontsize=15, color="#b02020", zorder=8)
ax.annotate("$P'$", PB, textcoords="offset points", xytext=(7, 9), fontsize=15, color="#404040", zorder=8)
ax.annotate("$O$", OA, textcoords="offset points", xytext=(-13, -4), ha="center", fontsize=15, color="#2b4c7e", zorder=8)
ax.annotate("$F$", F, textcoords="offset points", xytext=(2, -18), fontsize=15, color="#b02020", zorder=8)

# side labels (plain text)
ax.text((OA[0] + P[0]) / 2 - 0.2, (OA[1] + P[1]) / 2 + 0.25, r"$R+1.5$",
        rotation=np.degrees(np.arctan2(r, xP)), rotation_mode="anchor",
        ha="center", va="bottom", color="#b02020", fontsize=14)
ax.text((OA[0] + F[0]) / 2, -0.32, r"$R+\delta-\ell$", ha="center", va="top", color="#b02020", fontsize=14)
ax.text(F[0] + 0.18, r / 2, r"$r$", ha="left", va="center", color="#b02020", fontsize=16)
ax.text((P[0] + PB[0]) / 2, r + 0.16, r"$2\ell$", ha="center", va="bottom", color="#404040", fontsize=12)

# 2*delta: arrow across the gap; shrink=0 so the tips touch the two circles
ax.annotate("", xy=(R, 0), xytext=(OB[0] - R, 0),
            arrowprops=dict(arrowstyle="<->", color="#2b7a2b", lw=1.5, shrinkA=0, shrinkB=0), zorder=6)
ax.text(mid, -0.30, r"$2\delta$", ha="center", va="top", color="#2b7a2b", fontsize=14)

ax.set_xlim(OA[0] - shell - 0.6, OB[0] + shell + 0.6)
ax.set_ylim(-1.1, r + 1.1)
ax.set_aspect("equal"); ax.axis("off")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"ring_radius_schematic.{ext}"),
                dpi=300, bbox_inches="tight")
print("wrote ring_radius_schematic.png / .pdf in", OUT)
