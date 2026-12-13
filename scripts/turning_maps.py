"""Supplement maps: how much the feeling changes when you turn on the spot (2026-12-05, asked for by the authors).

    python scripts/turning_maps.py
        -> output/results/rq1_maps_direction/turning_maps_2026-12-05/<PA|NA>/<area>.png
           output/results/rq1_maps_direction/turning_maps_2026-12-05/turning_per_spot.csv

Input: direction_per_point.csv (scripts/direction_effect.py; single photos, 4 level views 90 degrees apart, 3-run means).
Per spot and score:
- gap  = median over the 8 models of (highest level view - lowest level view), in PANAS points (10 to 50 scale);
- clear = how many of the 8 models find the views differ by more than run noise (p < .05); filled dot if 5 or more.
No compass direction and no view names: the map shows only how much turning matters, not which way is better.
Dots only, no colour between spots (turning was never checked for spreading between spots).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emotion_maps as em  # noqa: E402
import map_check as mc  # noqa: E402

OUT = em.RQ1 / "turning_maps_2026-12-05"
TEAL = LinearSegmentedColormap.from_list("turn", ["#eef7f5", "#7cc2b6", "#2b8a7e", "#0c4f48"])
VMAX = {"PA": 10.0, "NA": 5.0}  # about the 95th percentile of the spot values; higher spots get the end colour
MIN_CLEAR = 5
WORD = {"PA": "PA", "NA": "NA"}


def per_spot():
    d = pd.read_csv(em.RQ1 / "direction_per_point.csv", dtype={"point": str}, keep_default_na=False)
    g = (d.groupby(["score", "point"])
         .agg(gap=("spread", "median"), clear=("p", lambda p: int((p < .05).sum())), models=("model", "size"))
         .reset_index())
    assert (g.models == 8).all()
    return g


def dot(ax, x, y, v, clear, vmax, R, lw=0.45):
    col = TEAL(min(v / vmax, 1.0))
    if clear:
        ax.add_patch(Circle((x, y), R, facecolor=col, edgecolor="#1f2a2e", lw=lw, zorder=6))
    else:  # hollow: fewer than 5 of 8 models find a gap beyond run noise
        ax.add_patch(Circle((x, y), R * 0.92, facecolor="white", edgecolor=col, lw=lw * 3.2, zorder=6))
        ax.add_patch(Circle((x, y), R, facecolor="none", edgecolor="#1f2a2e", lw=lw * 0.6, zorder=6))


def draw_plan(ax, G, d, s, area=None):
    x0, x1, y0, y1 = G["box"]
    g = G["g"]
    ax.add_collection(LineCollection(g["other"], colors="#b9bec4", linewidths=0.25, zorder=2))
    if "tree" in g and len(g["tree"]):
        ax.add_collection(LineCollection(g["tree"], colors="#9cc79c", linewidths=0.25, zorder=2))
    if len(g["glass"]):
        ax.add_collection(LineCollection(g["glass"], colors=em.GLASS, linewidths=0.7, zorder=3))
    ax.add_collection(LineCollection(g["wall"], colors=em.WALL, linewidths=0.55, zorder=3))
    xy = d[["x", "y"]].to_numpy()
    nn = np.sort(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)), 1)[:, 1]
    R = min(0.34 * float(np.median(nn)), 0.022 * G["span"])
    show = em.spread(xy, R)
    for r, (sx, sy) in zip(d.itertuples(), show):
        if np.hypot(sx - r.x, sy - r.y) > 0.15 * R:
            ax.plot([r.x, sx], [r.y, sy], color="#6b6f75", lw=0.35, zorder=4)
            ax.scatter([r.x], [r.y], s=1.5, c="#6b6f75", zorder=4, linewidths=0)
        dot(ax, sx, sy, r.gap, r.clear >= MIN_CLEAR, VMAX[s], R)
    em.scale_bar(ax, G["box"], area)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_axis_off()


def legend(fig, H, bot_in, s, note):
    lg = fig.add_axes([0, 0, 1, bot_in / H])
    lg.set_xlim(0, em.FIG_W)
    lg.set_ylim(0, bot_in)
    lg.set_aspect("equal")
    lg.set_axis_off()
    y = bot_in - 0.06
    lg.plot([0.08, em.FIG_W - 0.08], [y, y], color="#cccccc", lw=0.5)
    y -= em.ROW * 0.85
    grad = np.linspace(0, 1, 256)[None, :]
    lg.imshow(TEAL(grad), extent=[0.1, 0.85, y - 0.035, y + 0.035], aspect="auto", zorder=1)
    vm = VMAX[s]
    for x, lab, ha in ((0.1, "0", "left"), (0.475, f"{vm / 2:g}", "center"), (0.85, f"{vm:g}+", "right")):
        lg.text(x, y - 0.09, lab, fontsize=em.FS_SMALL, color=em.MUTED, ha=ha, va="center")
    lg.text(0.97, y, f"{WORD[s]} gap between the highest and lowest of the 4 views (points)", fontsize=em.FS,
            color=em.INK, va="center")
    y -= em.ROW * 1.15
    dot(lg, 0.24, y, vm * 0.7, True, vm, 0.065)
    dot(lg, 0.6, y, vm * 0.7, False, vm, 0.065)
    lg.text(0.97, y, f"filled = {MIN_CLEAR}+ of 8 models find a gap beyond run noise; hollow = fewer",
            fontsize=em.FS, color=em.INK, va="center")
    y -= em.ROW
    lg.plot([0.1, 0.4], [y, y], color=em.WALL, lw=1.2)
    lg.text(0.46, y, "wall", fontsize=em.FS, color=em.INK, va="center")
    lg.plot([0.85, 1.15], [y, y], color=em.GLASS, lw=1.2)
    lg.text(1.21, y, "glass", fontsize=em.FS, color=em.INK, va="center")
    for k, line in enumerate(note):
        lg.text(0.1, y - 0.2 - 0.14 * k, line, fontsize=em.FS_SMALL, color=em.INK, va="center")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    g = per_spot()
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    OUT.mkdir(parents=True, exist_ok=True)
    wide = g.pivot(index="point", columns="score", values=["gap", "clear"])
    wide.columns = [f"{s}_{v}" for v, s in wide.columns]
    wide.reset_index().rename(columns={"point": "code"}).merge(mp[["code", "area", "x", "y"]], on="code") \
        .round(3).to_csv(OUT / "turning_per_spot.csv", index=False)
    for s in ("PA", "NA"):
        gs = g[g.score == s].rename(columns={"point": "code"})
        top = int((gs.gap > VMAX[s]).sum())
        print(f"{s}: median gap {gs.gap.median():.2f}, clear at {(gs.clear >= MIN_CLEAR).mean():.0%} of spots, "
              f"{top} spots above {VMAX[s]:g}", flush=True)
        for area in em.PLANS:
            # same spots and frame as the emotion maps (single photos)
            d0 = mp[(mp.area == area) & (mp["PA_v2_n"] > 0)].reset_index(drop=True)
            G = mc.area_grid(area, d0[["x", "y"]].to_numpy(), em.EXTRA_BOTTOM.get(area, 0.0))
            d = d0.merge(gs[["code", "gap", "clear"]], on="code", how="inner")
            note = ["Each spot: the 4 level single photos, a quarter turn apart. Gap = highest minus lowest view,",
                    "on the 10 to 50 scale, median of the 8 models. It says how much turning matters,",
                    "not which way is better. Dots only: no colour between spots.",
                    f"Spots above {VMAX[s]:g} are drawn at the end colour."]
            x0, x1, y0, y1 = G["box"]
            top_in = 0.42
            bot_in = 0.12 + em.ROW * 3 + 0.14 * len(note) + 0.12
            plot_w = em.FIG_W - 0.04
            plot_h = plot_w * (y1 - y0) / (x1 - x0)
            if plot_h > em.MAX_PLOT_H:
                plot_h = em.MAX_PLOT_H
                plot_w = plot_h * (x1 - x0) / (y1 - y0)
            H = plot_h + top_in + bot_in
            fig = plt.figure(figsize=(em.FIG_W, H), dpi=em.DPI)
            ax = fig.add_axes([(em.FIG_W - plot_w) / 2 / em.FIG_W, bot_in / H, plot_w / em.FIG_W, plot_h / H])
            draw_plan(ax, G, d, s, area)
            fig.text(0.1 / em.FIG_W, 1 - 0.06 / H, area, fontsize=10, fontweight="bold", color=em.INK, va="top")
            fig.text(0.1 / em.FIG_W, 1 - 0.24 / H,
                     f"Supplement · how much {s} changes when you turn · single photos · 8 models",
                     fontsize=em.FS_SMALL, color=em.MUTED, va="top")
            legend(fig, H, bot_in, s, note)
            folder = OUT / s
            folder.mkdir(parents=True, exist_ok=True)
            p = folder / f"{area.split(',')[0].replace(' ', '_')}.png"
            fig.savefig(p, facecolor="white")
            plt.close(fig)
            print(p.relative_to(em.ROOT), len(d), "spots", flush=True)
    print("done")


if __name__ == "__main__":
    main()
