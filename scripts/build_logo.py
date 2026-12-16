# -*- coding: utf-8 -*-
"""生成 Web 图标：白色圆角方徽章 + 天平（法律）+ 地球子午线（WTO），暖色陶土。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, Polygon, FancyBboxPatch
from matplotlib.lines import Line2D

TERRA = "#8B5E3C"; AMBER = "#B45309"
OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "logo"
OUT.mkdir(parents=True, exist_ok=True)

fig = plt.figure(figsize=(2.6, 2.6), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
ax.set_aspect("equal"); ax.axis("off")

# 白色圆角方徽章
ax.add_patch(FancyBboxPatch((-0.92, -0.92), 1.84, 1.84,
                            boxstyle="round,pad=0.0,rounding_size=0.36",
                            fc="#FFFFFF", ec="#E7DCCB", lw=2.6, zorder=1))

# 地球（浅）
ax.add_patch(Circle((0, 0.06), 0.66, fill=False, ec=TERRA, lw=2.0, alpha=0.30, zorder=2))
ax.add_patch(Arc((0, 0.06), 1.32, 0.54, theta1=0, theta2=180, ec=TERRA, lw=1.6, alpha=0.28, zorder=2))
ax.add_patch(Arc((0, 0.06), 1.32, 0.54, theta1=180, theta2=360, ec=TERRA, lw=1.6, alpha=0.28, zorder=2))
ax.add_patch(Arc((0, 0.06), 0.54, 1.32, theta1=90, theta2=270, ec=TERRA, lw=1.6, alpha=0.28, zorder=2))
ax.add_patch(Arc((0, 0.06), 0.54, 1.32, theta1=270, theta2=450, ec=TERRA, lw=1.6, alpha=0.28, zorder=2))

# 天平（粗）
ax.add_line(Line2D([0, 0], [-0.50, 0.42], color=TERRA, lw=7.5, solid_capstyle="round", zorder=3))
ax.add_line(Line2D([-0.58, 0.58], [0.42, 0.42], color=TERRA, lw=7.5, solid_capstyle="round", zorder=3))
for x in (-0.58, 0.58):
    ax.add_line(Line2D([x - 0.14, x], [0.15, 0.42], color=TERRA, lw=2.8, zorder=3))
    ax.add_line(Line2D([x + 0.14, x], [0.15, 0.42], color=TERRA, lw=2.8, zorder=3))
    ax.add_line(Line2D([x - 0.19, x + 0.19], [0.15, 0.15], color=AMBER, lw=5, solid_capstyle="round", zorder=3))
ax.add_patch(Polygon([[-0.27, -0.50], [0.27, -0.50], [0.14, -0.63], [-0.14, -0.63]], closed=True, fc=TERRA, ec="none", zorder=3))
ax.add_patch(Circle((0, 0.42), 0.078, fc=AMBER, ec="none", zorder=4))

fig.savefig(OUT / "logo.svg", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "logo.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
print("saved", OUT)
