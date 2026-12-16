# -*- coding: utf-8 -*-
"""动态可视化：被引案件累积引用 Top 8 的 bar race（GIF）。"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "gif"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "anchors" / "anchors_v2.csv", dtype={"para_id": str})
df = df.dropna(subset=["report_year", "cited_case_short"])
df["report_year"] = df["report_year"].astype(int)
years = list(range(int(df["report_year"].min()), int(df["report_year"].max()) + 1))
top = df["cited_case_short"].value_counts().head(8).index.tolist()

frames = []
for y in years:
    sub = df[df["report_year"] <= y]
    counts = sub["cited_case_short"].value_counts().reindex(top).fillna(0).astype(int)
    frames.append((y, counts))

fig, ax = plt.subplots(figsize=(8.4, 4.6))

def draw(i):
    ax.clear()
    y, counts = frames[i]
    order = counts.sort_values(ascending=False)
    names = order.index.tolist()[::-1]
    vals = order.values.tolist()[::-1]
    ax.barh(names, vals, color="#A65E2E", height=0.62)
    for j, v in enumerate(vals):
        ax.text(v + 0.8, j, str(v), va="center", fontsize=9, color="#2B2118")
    ax.set_xlim(0, max(1, int(frames[-1][1].max())) * 1.15)
    ax.set_title(f"被引案件累积引用 Top 8 · {y}", fontsize=13, color="#2B2118", loc="left")
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return []

ani = FuncAnimation(fig, draw, frames=len(frames), interval=420, repeat=False)
ani.save(OUT / "anim04_citation_race.gif", writer=PillowWriter(fps=2.5))
plt.close(fig)
print("saved", OUT / "anim04_citation_race.gif")
