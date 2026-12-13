"""Fig. 1 of the chapter: the five areas and their rated points on the plans (no ratings shown).
Plans, points, and frames come from map_check / emotion_maps, so they match Figs. 2 to 6.
Usage: python scripts/fig1_areas.py --dpi 1200 --out output/chapter/figures_hires
       -> <out>/Fig1_areas.png (and .pdf)"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import emotion_maps as em  # noqa: E402  (also sets the Agg backend)
import map_check as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

GAP, TITLE_H, ROW_GAP = 0.1, 0.3, 0.08   # inches
DOT = "#1f3a5f"
KEY_H = 0.22


def scale(ax, box):
    """5 or 10 m bar in the lower left corner, label above it, inside the panel."""
    x0, x1, y0, y1 = box
    L = 1000 if (x1 - x0) > 15000 else 500
    bx, by = x0 + 0.04 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([bx, bx + L], [by, by], color=em.INK, lw=1.0, solid_capstyle="butt", zorder=10)
    ax.text(bx, by + 0.02 * (y1 - y0), f"{L // 100} m", ha="left", va="bottom", fontsize=em.FS_SMALL,
            color=em.INK, zorder=10, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))


def panel(ax, area, d, k=0):
    """k: quarter turns anticlockwise, drawing only (em.TURN_LAND), so the plans face as in Figs. 3 to 5."""
    xy = d[["x", "y"]].to_numpy()
    G = mc.area_grid(area, xy, em.EXTRA_BOTTOM.get(area, 0.0))
    g = G["g"]
    box = em.turn_box(G["box"], k)
    x0, x1, y0, y1 = box
    ax.add_collection(LineCollection(em.turn_xy(g["other"], k), colors="#b9bec4", linewidths=0.2, zorder=2))
    if "tree" in g and len(g["tree"]):
        ax.add_collection(LineCollection(em.turn_xy(g["tree"], k), colors="#9cc79c", linewidths=0.2, zorder=2))
    if len(g["glass"]):
        ax.add_collection(LineCollection(em.turn_xy(g["glass"], k), colors=em.GLASS, linewidths=0.55, zorder=3))
    ax.add_collection(LineCollection(em.turn_xy(g["wall"], k), colors=em.WALL, linewidths=0.45, zorder=3))
    p = em.turn_xy(xy, k)
    ax.scatter(p[:, 0], p[:, 1], s=7, c=DOT, edgecolors="white", linewidths=0.4, zorder=5)
    scale(ax, box)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_axis_off()
    return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=em.DPI)
    ap.add_argument("--out", required=True)
    ap.add_argument("--landscape", action="store_true", help="wide, shorter layout with smaller type (authors' request 2026-12-06)")
    a = ap.parse_args()
    if a.landscape:
        em.FS, em.FS_SMALL = 6.5, 6.0
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    data = {ar: mp[(mp.area == ar) & (mp["PA_pano_n"] > 0)].reset_index(drop=True) for ar in em.PLANS}
    assert sum(len(v) for v in data.values()) == 223, {k: len(v) for k, v in data.items()}
    K = {ar: (em.TURN_LAND.get(ar, 0) if a.landscape else 0) for ar in data}  # landscape: plans turned as in Figs. 3 to 5
    boxes = {}
    for ar, d in data.items():
        G = mc.area_grid(ar, d[["x", "y"]].to_numpy(), em.EXTRA_BOTTOM.get(ar, 0.0))
        x0, x1, y0, y1 = em.turn_box(G["box"], K[ar])
        boxes[ar] = (y1 - y0) / (x1 - x0)
    W = em.FIG_W
    if a.landscape:
        return landscape(a, data, boxes, W, K)
    big_w = (W - GAP) * 2 / 3
    small_w = (W - 2 * GAP) / 3
    row1 = big_w * boxes["Yaakov garden"]
    row2_names = ["Louis hall, ground floor", "Second floor", "Louis balcony"]
    row2 = max(small_w * boxes[n] for n in row2_names)
    H = TITLE_H + row1 + ROW_GAP + TITLE_H + row2 + KEY_H
    fig = plt.figure(figsize=(W, H), dpi=a.dpi)

    def place(ar, left, top, w):
        h = w * boxes[ar]
        ax = fig.add_axes([left / W, (top - TITLE_H - h) / H, w / W, h / H])
        n = panel(ax, ar, data[ar])
        fig.text(left / W, (top - 0.03) / H, ar, fontsize=8, fontweight="bold", color=em.INK, va="top")
        fig.text(left / W, (top - 0.17) / H, f"{n} points", fontsize=em.FS_SMALL, color=em.MUTED, va="top")
        return h

    place("Yaakov garden", 0, H, big_w)
    sela_h = place("Sela hall", big_w + GAP, H, small_w)
    for k, n in enumerate(row2_names):
        place(n, k * (small_w + GAP), H - TITLE_H - row1 - ROW_GAP, small_w)
    # key: one line along the bottom
    lg = fig.add_axes([0, 0, 1, KEY_H / H])
    lg.set_axis_off(); lg.set_xlim(0, W); lg.set_ylim(0, KEY_H)
    y = KEY_H / 2
    lg.scatter([0.07], [y], s=7, c=DOT, edgecolors="white", linewidths=0.4)
    lg.text(0.15, y, "rated point", fontsize=em.FS, color=em.INK, va="center")
    lg.plot([1.0, 1.25], [y, y], color=em.WALL, lw=1.0)
    lg.text(1.31, y, "wall", fontsize=em.FS, color=em.INK, va="center")
    lg.plot([1.75, 2.0], [y, y], color=em.GLASS, lw=1.0)
    lg.text(2.06, y, "glass", fontsize=em.FS, color=em.INK, va="center")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    p = out / "Fig1_areas.png"
    fig.savefig(p, facecolor="white", dpi=a.dpi)
    fig.savefig(p.with_suffix(".pdf"), facecolor="white", dpi=a.dpi)
    print(p, f"{W:.2f} x {H:.2f} in")


def landscape(a, data, boxes, W, K):
    """Row 1: garden and Louis hall at one height; row 2: Second floor, Louis balcony, Sela hall, then the key."""
    T = 0.26  # title block, inches
    h1 = 1.85
    w_g, w_l = h1 / boxes["Yaakov garden"], h1 / boxes["Louis hall, ground floor"]
    gap1 = W - w_g - w_l
    assert gap1 >= 0.1, gap1
    h2 = 1.2
    row2 = ["Second floor", "Louis balcony", "Sela hall"]
    H = T + h1 + 0.1 + T + h2 + 0.06
    fig = plt.figure(figsize=(W, H), dpi=a.dpi)

    def place(ar, left, top, h):
        w = h / boxes[ar]
        ax = fig.add_axes([left / W, (top - T - h) / H, w / W, h / H])
        n = panel(ax, ar, data[ar], K[ar])
        fig.text(left / W, (top - 0.02) / H, ar, fontsize=7, fontweight="bold", color=em.INK, va="top")
        fig.text(left / W, (top - 0.14) / H, f"{n} points", fontsize=em.FS_SMALL, color=em.MUTED, va="top")
        return w

    place("Yaakov garden", 0, H, h1)
    place("Louis hall, ground floor", W - w_l, H, h1)
    top2, x = H - T - h1 - 0.1, 0.0
    for ar in row2:
        x += place(ar, x, top2, h2) + 0.12
    # key: a short column to the right of row 2
    kx = x + 0.05
    assert kx < W - 0.6, kx
    lg = fig.add_axes([kx / W, 0, (W - kx) / W, (top2 - T) / H])
    lg.set_axis_off(); lg.set_xlim(0, W - kx); lg.set_ylim(0, top2 - T)
    y = top2 - T - 0.15
    lg.scatter([0.07], [y], s=7, c=DOT, edgecolors="white", linewidths=0.4)
    lg.text(0.17, y, "rated point", fontsize=em.FS, color=em.INK, va="center")
    for col, lab in ((em.WALL, "wall"), (em.GLASS, "glass")):
        y -= 0.16
        lg.plot([0.0, 0.14], [y, y], color=col, lw=1.0)
        lg.text(0.17, y, lab, fontsize=em.FS, color=em.INK, va="center")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    p = out / "Fig1_areas.png"
    fig.savefig(p, facecolor="white", dpi=a.dpi)
    fig.savefig(p.with_suffix(".pdf"), facecolor="white", dpi=a.dpi)
    print(p, f"{W:.2f} x {H:.2f} in")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
