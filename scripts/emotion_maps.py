"""PA / NA emotion maps on the architect's plans (glow style, approved by the authors on 2026-12-05).

    python scripts/emotion_maps.py [--area ...] [--fmt pano spot8 v2]
        -> output/results/rq1_maps_direction/emotion_maps_glow_2026-12-05/<format>/<area>.png

Drawing change of 2026-12-05 (map_check/DRAWING_NOTE_2026-12-05.md): the shading is a soft glow round each dot instead
of flat colour with a crisp edge; it stops at plan boundaries and leaves trees clear; no PA lines (review B1). The
tested colour, the reach, and the check are unchanged. The constant-strength maps stay in emotion_maps_2026-12-05/.

Rules: output/results/rq1_maps_direction/map_check/RULES.md and RULES_AMENDMENT_1.md (fixed before any result).
The maps of 2026-12-01 (glow and triangles) stay in emotion_maps/ for before-and-after; their script is in
output/archive/emotion_maps_script_2026-12-01_style.py.

Style
- Each rated spot is a dot: gold fill = PA, purple ring = NA (thin and pale = less, thick and dark = more). Both show
  the consensus z of the 8 AIs (map_points.csv), so a dot shows how its spot compares with the rest of the complex.
  One range, z -1.5 to +1.5 (clipped), for every area and format.
- How much the 8 AIs disagree about that comparison (SD of their z; cut-offs 0.5 and 1.0): marked for NA only, as
  no / one / two dashed circles around the dot (PA marks did not repeat between runs; review B1).
- Glow (panorama only): drawn only in an area where the hide-one-dot check passed (map_check/decision.json). Colour =
  weighted mean (1/d^2) of the dots by distance around walls and glass; strength fades to nothing within the usual
  spacing (DRAWING_NOTE_2026-12-05.md). PA glows on the main map; NA, if it passes, in a separate supplement panel.
- Legend (2026-12-05, review finding 3): colour bars carry the z values, clipped spots are noted, and the panorama
  maps say that NA is low everywhere in absolute terms. Figures say "models", not "AIs".
- Caption (2026-12-05, authors' request): every caption opens with the spot spacing, the median distance from each
  spot to its nearest spot on the plan (map_check.usual_spacing, the glow's own fade distance).
- No triangles, no slices, no compass direction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.graph import MCP_Geometric

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Wedge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "scripts/heading", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import map_check as mc  # noqa: E402  (the tested grid and distances)

RQ1 = ROOT / "output/results/rq1_maps_direction"
OUT = RQ1 / "emotion_maps_glow_2026-12-05"
RULES = mc.RULES
FORMATS = {"pano": "panorama", "spot8": "8 views in one request", "v2": "single photos (mean of 8 views)"}
PLANS = mc.PLANS  # kept under this name: scripts/glass_pairs.py imports emotion_maps.PLANS and geometry()
GOLD = LinearSegmentedColormap.from_list("pa", RULES["gold"])
PURPLE = LinearSegmentedColormap.from_list("na", RULES["purple"])
ZMAX = RULES["zmax"]
EXTRA_BOTTOM = {"Louis balcony": 0.22}  # extra frame below the points so the plan edge isn't cut mid-stair
SHADE_ALPHA = 0.88  # old flat shading, kept for reference
# glow (drawing only; see DRAWING_NOTE_2026-12-05.md)
GLOW_ALPHA = 0.5      # strength at the dot's edge
GLOW_POWER = 0.8      # fade (1 - u)^power, u from the dot's edge (0) to one usual spacing (1)
GLOW_Q = 3.0          # nearby glows join as a soft maximum (power mean), so there are no seams
GLOW_SOFT_CM = 40.0   # the glow fades out over this distance before a boundary or tree
GLOW_FINE = 2         # drawing grid is this many times finer than the check grid
GARDEN_BOUNDARY = ("0", "tema-pavements", "tema-even-safa", "tema-even-gan", "tema-vegitation-border",
                   "tema-railing", "tema-maake")  # garden plan layers the glow does not cross (besides walls, glass)
MIN_CHAIN_CM = 500.0
NO_GLOW = {"ג2": "†", "L9": "‡"}  # dot only, marked, no glow (fit review §7)
MARK_NO_GLOW = True  # --landscape (doc figures) leaves the marks off: the captions carry no per-dot notes (authors, 2026-12-06)
TURN_LAND = {"Louis hall, ground floor": -1, "Second floor": -1, "Louis balcony": -1}  # --landscape only: quarter
# turns anticlockwise (-1 = clockwise), applied when drawing, so these plans lie wide and face as on the garden plan
SCALE_AT = {"Sela hall": (0.31, 0.25)}  # scale bar position (fractions of the frame) where the default sits on walls  # of those, only connected lines at least this long (short hatch strokes don't count)
HATCH = "#3d3d3d"
WALL = "#2a2e33"
GLASS = "#4f8fcc"
INK = "#222222"
MUTED = "#555555"
# print size (review B2): drawn at the book's text width, so sizes below are final
FIG_W = 4.8           # inches = 12.2 cm (Springer text width)
MAX_PLOT_H = 4.9      # inches; with title and key the figure stays within the 19.3 cm text height
DPI = 600
FS = 7.5              # key text, pt
FS_SMALL = 7.0
plt.rcParams.update({"hatch.color": HATCH, "hatch.linewidth": 0.8, "font.family": "DejaVu Sans"})


def geometry(area):
    return mc.geometry(area)


def t01(z):
    return np.clip((np.asarray(z, float) + ZMAX) / (2 * ZMAX), 0, 1)


def turn_xy(xy, k):
    """Points (last axis x, y) turned k quarter turns anticlockwise about the origin (drawing only)."""
    xy = np.asarray(xy, float)
    for _ in range(k % 4):
        xy = np.stack([-xy[..., 1], xy[..., 0]], axis=-1)
    return xy


def turn_box(box, k):
    """(x0, x1, y0, y1) of a rectangle after k quarter turns anticlockwise."""
    x0, x1, y0, y1 = box
    c = turn_xy(np.array([[x0, y0], [x1, y1]]), k)
    return (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max())


def spread(xy, R, gap=2.6, steps=80):
    """Display positions: push dots that would touch apart until centres are gap*R apart."""
    p = xy.astype(float).copy()
    for _ in range(steps):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                v = p[j] - p[i]
                dist = np.hypot(*v)
                if dist >= gap * R:
                    continue
                u = v / dist if dist > 1e-9 else np.array([np.cos(i), np.sin(i)])
                push = (gap * R - dist) / 2 * 1.02
                p[i] -= u * push
                p[j] += u * push
                moved = True
        if not moved:
            break
    return p


def dashed(ax, x, y, rad, lw):
    ax.add_patch(Circle((x, y), rad, facecolor="none", edgecolor=HATCH, linewidth=lw,
                        linestyle=(0, (2.4, 1.6)), zorder=9))


def draw_dot(ax, x, y, pa, na, lpa, lna, R, lw=0.55):
    """Gold fill (PA); purple ring (NA); 0 / 1 / 2 dashed circles for NA disagreement. No PA lines (review B1:
    PA disagreement did not repeat between runs); lpa is kept in the signature but not drawn."""
    n = float(t01(na))
    band = R * (0.26 + 0.16 * n)  # ring never thinner than 26% of the radius, so pale purple stays visible
    ax.add_patch(Circle((x, y), R, facecolor="white", edgecolor="none", zorder=5))
    ax.add_patch(Circle((x, y), R - band + R * 0.02, facecolor=GOLD(float(t01(pa))), edgecolor="none", zorder=6))
    ax.add_patch(Wedge((x, y), R, 0, 360, width=band, facecolor=PURPLE(0.12 + 0.88 * n), edgecolor="none", zorder=8))
    if lna == 1:
        dashed(ax, x, y, R * 1.24, lw)
    elif lna >= 2:
        dashed(ax, x, y, R * 1.16, lw)
        dashed(ax, x, y, R * 1.42, lw)


OCTILE = float(np.sqrt(4 - 2 * np.sqrt(2)))  # 1.0824: the most the grid's 8-direction distance overstates a straight line


def shading(G, d, s, fmt):
    """Weighted mean (1/d^2) by walking distance (walls and glass block) of the spots' consensus z, the nearest
    spot's disagreement level, and the crisp edge. Edge (amendment 1 point 6): a cell is shaded if some rated spot is
    within one usual spacing of it in a straight line AND by walking. The grid's walking distance is exact along its 8 directions and runs up to 8.2% long halfway between them
    (22.5 degrees), which drew octagons, so the walking test allows that 8.2%; in open space the edge is then a
    circle, and walls still cut it."""
    xy = d[["x", "y"]].to_numpy()
    v = d[f"{s}_{fmt}_z"].to_numpy(float)
    lv = d[f"{s}_{fmt}_level"].to_numpy(float)
    bar = G["bar"][mc.DRAWN]
    num = np.zeros(G["shape"])
    den = np.zeros(G["shape"])
    dmin = np.full(G["shape"], np.inf)
    near = np.zeros(G["shape"], int)
    edge = mc.usual_spacing(xy)
    inside = np.zeros(G["shape"], bool)
    rr, cc = np.indices(G["shape"])
    X = G["box"][0] + (cc + 0.5) * G["res"]
    Y = G["box"][2] + (rr + 0.5) * G["res"]
    del rr, cc
    for i, st in enumerate(G["starts"]):
        f = mc.field(bar, st, G["res"])
        w = np.where(np.isfinite(f), 1.0 / np.maximum(f, RULES["min_distance_cm"]) ** RULES["idw_power"], 0.0)
        num += w * v[i]
        den += w
        closer = f < dmin
        near[closer] = i
        dmin = np.minimum(dmin, f)
        inside |= (f <= OCTILE * edge) & (np.hypot(X - xy[i, 0], Y - xy[i, 1]) <= edge)
    ok = inside & ~bar & (den > 0)
    val = np.where(ok, num / np.maximum(den, 1e-300), np.nan)
    lev = np.where(ok, lv[near], np.nan)
    return val, lev, ok, edge


def chains_at_least(segs, min_len):
    """Segments whose connected chain (shared end points, to 1 cm) is at least min_len long."""
    if not len(segs):
        return segs
    ends = np.round(segs.reshape(-1, 2)).astype(np.int64)
    keys = {}
    ids = np.array([keys.setdefault((x, y), len(keys)) for x, y in ends]).reshape(-1, 2)
    parent = list(range(len(keys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in ids:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comp = np.array([find(a) for a in ids[:, 0]])
    length = np.hypot(*(segs[:, 1] - segs[:, 0]).T)
    tot = pd.Series(length).groupby(comp).sum()
    return segs[tot.reindex(comp).to_numpy() >= min_len]


def garden_boundaries(box):
    """Garden plan lines (layers GARDEN_BOUNDARY, outside the building blocks) inside the map frame."""
    import ezdxf
    import make_check_assets as mca
    X0, X1, Y0, Y1 = box
    by = {k: [] for k in GARDEN_BOUNDARY}

    def visit(e, parent=None, depth=0, inb=False):
        layer = e.dxf.layer
        if layer == "0" and parent:
            layer = parent
        t = e.dxftype()
        if t == "INSERT":
            if depth > 5:
                return
            try:
                for v in e.virtual_entities():
                    visit(v, layer, depth + 1, inb or e.dxf.name.startswith("היכל"))
            except Exception:
                pass
            return
        if inb or t in ("POINT", "MTEXT", "TEXT") or layer not in by:
            return
        for (ax_, ay), (bx, by_) in mca.segs_of(e):
            if (X0 <= ax_ <= X1 and Y0 <= ay <= Y1) or (X0 <= bx <= X1 and Y0 <= by_ <= Y1):
                by[layer].append(((ax_, ay), (bx, by_)))
    for e in ezdxf.readfile(mca.GARDEN).modelspace():
        visit(e)
    out = [chains_at_least(np.array(v, float).reshape(-1, 2, 2), MIN_CHAIN_CM) for v in by.values() if v]
    return np.concatenate(out) if out else np.zeros((0, 2, 2))


def glow(G, d, s, fmt, area):
    """Drawing only. Colour = the tested weighted mean (shading()); strength = a soft glow from each spot, GLOW_ALPHA
    at the dot's edge fading to 0 at one usual spacing, by the larger of the straight distance and the walking
    distance / OCTILE (round in the open, longer around lines), on a grid GLOW_FINE times finer. The glow goes around
    walls, glass and (garden) the plan boundaries, leaves trees clear, and never leaves the tested reach."""
    val, lev, ok, edge = shading(G, d, s, fmt)
    x0, y0 = G["box"][0], G["box"][2]
    idx = ndimage.distance_transform_edt(~np.isfinite(val), return_distances=False, return_indices=True)
    f = GLOW_FINE
    res = G["res"] / f
    shape = (G["shape"][0] * f, G["shape"][1] * f)
    val_d = ndimage.zoom(val[idx[0], idx[1]], f, order=1)[:shape[0], :shape[1]]
    reach_d = np.repeat(np.repeat(ok, f, 0), f, 1)[:shape[0], :shape[1]]
    g = G["g"]
    segs = [g["wall"]] + ([g["glass"]] if len(g["glass"]) else [])
    if PLANS[area] is None:  # the garden
        if "boundary" not in G:
            G["boundary"] = garden_boundaries(G["box"])
        segs.append(G["boundary"])
    bar = mc.rasterise(np.concatenate([x for x in segs if len(x)]), x0, y0, res, shape, 1)
    canopy = np.zeros(shape, bool)
    if "tree" in g and len(g["tree"]):
        canopy = ndimage.binary_fill_holes(ndimage.binary_dilation(mc.rasterise(g["tree"], x0, y0, res, shape, 0),
                                                                   iterations=1))
    xy = d[["x", "y"]].to_numpy()
    nn = np.sort(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)), 1)[:, 1]
    R = min(0.34 * float(np.median(nn)), 0.022 * G["span"])  # dot radius, as draw_area
    r0 = R / edge
    W = int(np.ceil(edge / res)) + 3  # window just larger than the reach: exact up to the reach
    cost = np.where(bar, np.inf, 1.0)
    acc = np.zeros(shape)
    for (x, y), code in zip(xy, d["code"].astype(str)):
        if code in NO_GLOW:
            continue
        r, c = mc.free_cell(bar, int((y - y0) / res), int((x - x0) / res), win=8)
        ra, rb, ca, cb = max(0, r - W), min(shape[0], r + W + 1), max(0, c - W), min(shape[1], c + W + 1)
        walk, _ = MCP_Geometric(cost[ra:rb, ca:cb], fully_connected=True).find_costs([(r - ra, c - ca)])
        rr, cc = np.ogrid[ra:rb, ca:cb]
        dd = np.maximum(np.hypot(rr - r, cc - c), walk / OCTILE) * res / edge
        u = np.clip((np.where(np.isfinite(walk), dd, 1.0) - r0) / (1 - r0), 0, 1)
        acc[ra:rb, ca:cb] += ((1 - u) ** GLOW_POWER) ** GLOW_Q
    strength = np.minimum(acc ** (1 / GLOW_Q), 1.0)
    u = np.clip(ndimage.distance_transform_edt(~(bar | canopy)) * res / GLOW_SOFT_CM, 0, 1)
    soft = u * u * (3 - 2 * u)
    alpha = np.where(~bar & ~canopy & reach_d, GLOW_ALPHA * strength * soft, 0.0)
    return val_d, alpha, res, edge


def scale_bar(ax, box, area=None):
    x0, x1, y0, y1 = box
    L = 1000 if (x1 - x0) > 15000 else 500  # cm
    fx, fy = SCALE_AT.get(area, (0.03, 0.035))
    bx, by = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((bx - 0.012 * (x1 - x0), by - 0.02 * (y1 - y0)), L + 0.024 * (x1 - x0), 0.065 * (y1 - y0),
                                boxstyle="round,pad=0", facecolor="white", edgecolor="none", alpha=0.92, zorder=9.5))
    ax.plot([bx, bx + L], [by, by], color=INK, lw=1.2, solid_capstyle="butt", zorder=10)
    for xx in (bx, bx + L):
        ax.plot([xx, xx], [by - 0.006 * (y1 - y0), by + 0.006 * (y1 - y0)], color=INK, lw=0.6, zorder=10)
    ax.text(bx + L / 2, by + 0.012 * (y1 - y0), f"{L // 100} m", ha="center", va="bottom", fontsize=FS_SMALL,
            color=INK, zorder=10)


def draw_area(ax, area, d, fmt, G, shade=None, k=0):
    """k: quarter turns anticlockwise for the drawing only; every value is computed in the plan's own frame."""
    x0, x1, y0, y1 = G["box"]
    g = G["g"]
    if shade is not None:
        val_d, alpha, res, _, cmap, s = shade
        rgba = cmap(t01(val_d))
        rgba[..., 3] = alpha
        ext = turn_box((x0, x0 + alpha.shape[1] * res, y0, y0 + alpha.shape[0] * res), k)
        ax.imshow(np.rot90(rgba, -k), extent=list(ext),  # origin "lower": the array turns the other way round
                  origin="lower", interpolation="bilinear", zorder=1)
    ax.add_collection(LineCollection(turn_xy(g["other"], k), colors="#b9bec4", linewidths=0.25, zorder=2))
    if "tree" in g and len(g["tree"]):
        ax.add_collection(LineCollection(turn_xy(g["tree"], k), colors="#9cc79c", linewidths=0.25, zorder=2))
    if len(g["glass"]):
        ax.add_collection(LineCollection(turn_xy(g["glass"], k), colors=GLASS, linewidths=0.7, zorder=3))
    ax.add_collection(LineCollection(turn_xy(g["wall"], k), colors=WALL, linewidths=0.55, zorder=3))
    xy = turn_xy(d[["x", "y"]].to_numpy(), k)
    nn = np.sort(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)), 1)[:, 1]
    R = min(0.34 * float(np.median(nn)), 0.022 * G["span"])
    show = spread(xy, R)
    for r, (px, py), (sx, sy) in zip(d.itertuples(), xy, show):
        if np.hypot(sx - px, sy - py) > 0.15 * R:  # nudged apart: thin line back to the true spot
            ax.plot([px, sx], [py, sy], color="#6b6f75", lw=0.35, zorder=4)
            ax.scatter([px], [py], s=1.5, c="#6b6f75", zorder=4, linewidths=0)
        draw_dot(ax, sx, sy, getattr(r, f"PA_{fmt}_z"), getattr(r, f"NA_{fmt}_z"),
                 int(getattr(r, f"PA_{fmt}_level")), int(getattr(r, f"NA_{fmt}_level")), R)
        if MARK_NO_GLOW and str(r.code) in NO_GLOW:  # the two dots keep no glow either way
            ax.text(sx + 1.15 * R, sy + 1.15 * R, NO_GLOW[str(r.code)], fontsize=FS, color=INK, ha="left",
                    va="bottom", zorder=11)
    x0, x1, y0, y1 = turn_box(G["box"], k)
    scale_bar(ax, (x0, x1, y0, y1), area)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_axis_off()


KEY_ROWS = 4  # rows above the note lines
ROW = 0.2     # inches between key rows


def key_height(note, s="PA"):
    return 0.12 + ROW * KEY_ROWS + (ROW * 1.15 if s == "NA" else 0.0) + 0.14 * len(note) + 0.12


def scale_bar_key(lg, y, cmap):
    """Colour bar with its z values (review finding 3)."""
    grad = np.linspace(0, 1, 256)[None, :]
    lg.imshow(cmap(grad), extent=[0.1, 0.85, y - 0.035, y + 0.035], aspect="auto", zorder=1)
    for x, lab, ha in ((0.1, f"−{ZMAX:g}", "left"), (0.475, "0", "center"), (0.85, f"+{ZMAX:g}", "right")):
        lg.text(x, y - 0.09, lab, fontsize=FS_SMALL, color=MUTED, ha=ha, va="center")


def legend(fig, H, bot_in, note, s="PA"):
    """Key in inches along the bottom of the figure, one column, at final print size."""
    lg = fig.add_axes([0, 0, 1, bot_in / H])
    lg.set_xlim(0, FIG_W)
    lg.set_ylim(0, bot_in)
    lg.set_aspect("equal")
    lg.set_axis_off()
    y = bot_in - 0.06
    lg.plot([0.08, FIG_W - 0.08], [y, y], color="#cccccc", lw=0.5)
    # row 1: gold scale with z values
    y -= ROW * 0.85
    scale_bar_key(lg, y, GOLD)
    lg.text(0.97, y, "Gold = PA, compared with elsewhere in the complex (z score)", fontsize=FS, color=INK,
            va="center")
    # row 2: NA ring (the NA glow panel gets the purple bar as well)
    y -= ROW * 1.15
    if s == "NA":
        scale_bar_key(lg, y, PURPLE)
        lg.text(0.97, y, "Purple = NA (glow and ring), compared with elsewhere (z score)", fontsize=FS,
                color=INK, va="center")
        y -= ROW * 1.15
    for x, n in ((0.24, -ZMAX), (0.6, ZMAX)):
        draw_dot(lg, x, y, 0.0, n, 0, 0, 0.065, lw=0.45)
    lg.text(0.97, y, "Purple ring = NA, compared with elsewhere: thicker, darker = more", fontsize=FS,
            color=INK, va="center")
    # row 3: disagreement on NA
    y -= ROW
    lg.text(0.1, y, "8 models disagree on NA:", fontsize=FS, color=INK, va="center")
    for x, lab, lvl in ((1.55, "agree", 0), (2.25, "some", 1), (2.95, "strong", 2)):
        draw_dot(lg, x, y, 0.6, 0.0, 0, lvl, 0.065, lw=0.45)
        lg.text(x + 0.13, y, lab, fontsize=FS, color=INK, va="center")
    lg.text(3.5, y, "(PA not marked:", fontsize=FS_SMALL, color=MUTED, va="center")
    lg.text(3.5, y - 0.11, "did not repeat)", fontsize=FS_SMALL, color=MUTED, va="center")
    # row 4: wall, glass
    y -= ROW
    lg.plot([0.1, 0.4], [y, y], color=WALL, lw=1.2)
    lg.text(0.46, y, "wall", fontsize=FS, color=INK, va="center")
    lg.plot([0.85, 1.15], [y, y], color=GLASS, lw=1.2)
    lg.text(1.21, y, "glass", fontsize=FS, color=INK, va="center")
    for k, line in enumerate(note):
        lg.text(0.1, y - 0.2 - 0.14 * k, line, fontsize=FS_SMALL, color=INK, va="center")
    return lg


SIDE_W = 1.42      # inches: key column of the landscape layout
LAND_PLOT_H = 2.9  # inches: tallest plot in the landscape layout


def legend_side(fig, H, x_in, top_in, s="PA"):
    """Landscape layout: a narrow key column to the right of the plan (authors' request 2026-12-06)."""
    W = fig.get_size_inches()[0]
    lg = fig.add_axes([x_in / W, 0, SIDE_W / W, 1])
    lg.set_xlim(0, SIDE_W)
    lg.set_ylim(0, H)
    lg.set_aspect("equal")
    lg.set_axis_off()
    y = H - top_in - 0.05
    r = 0.05
    def bar(y, cmap, label):
        lg.text(0.04, y, label, fontsize=FS, color=INK, va="center")
        y -= 0.15
        lg.imshow(cmap(np.linspace(0, 1, 256)[None, :]), extent=[0.06, 1.16, y - 0.03, y + 0.03], aspect="auto", zorder=1)
        for x, lab, ha in ((0.06, f"−{ZMAX:g}", "left"), (0.61, "0", "center"), (1.16, f"+{ZMAX:g}", "right")):
            lg.text(x, y - 0.085, lab, fontsize=FS_SMALL, color=MUTED, ha=ha, va="center")
        return y - 0.27
    y = bar(y, GOLD, "Gold: PA (z score)")
    if s == "NA":
        y = bar(y, PURPLE, "Purple: NA (z score)")
    lg.text(0.04, y, "Purple ring: NA", fontsize=FS, color=INK, va="center")
    y -= 0.15
    for x, n in ((0.12, -ZMAX), (0.42, ZMAX)):
        draw_dot(lg, x, y, 0.0, n, 0, 0, r, lw=0.4)
    lg.text(0.55, y, "low to high", fontsize=FS_SMALL, color=MUTED, va="center")
    y -= 0.22
    lg.text(0.04, y, "Models disagree on NA:", fontsize=FS, color=INK, va="center")
    for lab, lvl in (("agree", 0), ("some", 1), ("strong", 2)):
        y -= 0.15
        draw_dot(lg, 0.12, y, 0.6, 0.0, 0, lvl, r, lw=0.4)
        lg.text(0.25, y, lab, fontsize=FS_SMALL, color=INK, va="center")
    y -= 0.22
    for col, lab in ((WALL, "wall"), (GLASS, "glass")):
        lg.plot([0.06, 0.3], [y, y], color=col, lw=1.0)
        lg.text(0.37, y, lab, fontsize=FS_SMALL, color=INK, va="center")
        y -= 0.14
    return lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", nargs="*", help="only these areas (default: all)")
    ap.add_argument("--fmt", nargs="*", help="only these formats: pano spot8 v2 (default: all)")
    ap.add_argument("--no-notes", action="store_true", help="leave the text notes off the figure (they go in the caption)")
    ap.add_argument("--dpi", type=int, default=DPI, help=f"PNG resolution (default {DPI})")
    ap.add_argument("--out", help="write here instead of the usual folders, as <out>/<format or NA>/<area>.png and .pdf")
    ap.add_argument("--landscape", action="store_true", help="wide layout: plan left, key column right, smaller type (no notes)")
    a = ap.parse_args()
    if a.landscape:
        global FS, FS_SMALL, MARK_NO_GLOW
        FS, FS_SMALL = 6.5, 6.0
        a.no_notes = True
        MARK_NO_GLOW = False
    mp = pd.read_csv(RQ1 / "map_points.csv", dtype={"code": str})
    dec_file = mc.CHECK / "decision.json"
    decision = json.loads(dec_file.read_text(encoding="utf-8")) if dec_file.exists() else None
    grids, shades = {}, {}
    for fmt, fname in FORMATS.items():
        if a.fmt and fmt not in a.fmt:
            continue
        for area in PLANS:
            if a.area and area not in a.area:
                continue
            d = mp[(mp.area == area) & (mp[f"PA_{fmt}_n"] > 0)].reset_index(drop=True)
            if area not in grids:
                grids[area] = mc.area_grid(area, d[["x", "y"]].to_numpy(), EXTRA_BOTTOM.get(area, 0.0))
            G = grids[area]
            panels = [("PA", Path(a.out).resolve() / fmt if a.out else OUT / fmt)]
            na_ok = (fmt == RULES["main_format"] and decision is not None
                     and decision["NA"].get(area, {}).get("shading"))
            if na_ok:
                panels.append(("NA", Path(a.out).resolve() / "pano_NA_supplement" if a.out else OUT / "pano_NA_supplement"))
            for s, folder in panels:
                shade = None
                passed = (fmt == RULES["main_format"] and decision is not None
                          and decision[s].get(area, {}).get("shading"))
                if passed:
                    key = (area, s, fmt)
                    if key not in shades:
                        shades[key] = glow(G, d, s, fmt, area)
                    shade = shades[key] + ((GOLD if s == "PA" else PURPLE), s)
                if fmt != RULES["main_format"]:
                    note = ["Dots only: the hide-one-dot check ran on the panorama map alone."]
                elif area in RULES["no_shading_areas"]:
                    note = ["Dots only: too few spots in this area to test colour between the dots."]
                elif decision is None:
                    note = ["Dots only: the hide-one-dot check has not run yet."]
                elif shade is not None:
                    edge = shade[3] / 100
                    word = "Gold" if s == "PA" else "Purple"
                    stops = ("buildings, the garden edge, planters, kerbs, and railings" if PLANS[area] is None
                             else "walls and glass")
                    note = [f"{word} glow: only where colour passed the hide-one-dot check. It fades out",
                            f"within one usual spacing of a spot and stops at {stops}.",
                            ("Trees are left clear. " if PLANS[area] is None else "")
                            + f"A paler glow means farther from a spot, not lower {s}."]
                    note.append("Read the values from the dots: the glow only shows how far each dot's value spreads.")
                    if PLANS[area] is None:
                        note[1] = "within one usual spacing of a spot and stops at buildings,"
                        note.insert(2, "the garden edge, planters, kerbs, and railings.")
                    if s == "NA":
                        note.append("NA passed here narrowly (6 of 8 models) and not robustly.")
                else:
                    note = ["Dots only: colour between the dots did not pass the hide-one-dot check here."]
                # every caption opens with the spot spacing (authors' request 2026-12-05, backs "high-resolution"
                # in the abstract); plan positions only, the same median as the glow's fade distance
                sp = mc.usual_spacing(d[["x", "y"]].to_numpy()) / 100
                if shade is not None:
                    assert abs(sp - edge) < 1e-9, (area, s, fmt, sp, edge)
                note.insert(0, f"Spots are about {sp:.0f} m apart (usual spacing: median distance to the nearest spot).")
                if fmt == "v2":
                    note.append("Single photos look more agreed partly because each spot averages 8 asks.")
                codes = set(d["code"].astype(str))
                tail = ", no glow" if shade is not None else ""
                if "ג2" in codes:
                    note.append(f"† Enclosed covered arcade: no other spot reaches it on the plan (dot only{tail}).")
                if "L9" in codes:
                    note.append(f"‡ L9 shares N4's plan position, but its photo is indoors: position unsure"
                                f"{' (no glow)' if shade is not None else ''}.")
                note.append(f"Spots beyond ±{ZMAX:g} are drawn at the end colour.")
                if fmt == RULES["main_format"]:
                    # source: review_2026-12-05/REPORT.md finding 3 (3-run NA means, panorama)
                    note.append("NA is low everywhere (10.4 to 20.7 on the 10 to 50 scale): the purple shows "
                                "only differences.")
                if a.no_notes:
                    note = []
                k = TURN_LAND.get(area, 0) if a.landscape else 0
                x0, x1, y0, y1 = turn_box(G["box"], k)
                role = ("Main map" if fmt == RULES["main_format"] and s == "PA"
                        else "Supplement, NA glow" if s == "NA" else "Supplement")
                if a.landscape:
                    top_in, gap = 0.34, 0.08
                    plot_w = FIG_W - SIDE_W - gap
                    plot_h = plot_w * (y1 - y0) / (x1 - x0)
                    if plot_h > LAND_PLOT_H:
                        plot_h = LAND_PLOT_H
                        plot_w = plot_h * (x1 - x0) / (y1 - y0)
                    H = max(plot_h, 1.95 + (0.42 if s == "NA" else 0)) + top_in + 0.03
                    fig = plt.figure(figsize=(FIG_W, H), dpi=a.dpi)
                    left = max(0.02, (FIG_W - (plot_w + gap + SIDE_W)) / 2)  # centre plan + key as one group
                    ax = fig.add_axes([left / FIG_W, (H - top_in - plot_h) / H, plot_w / FIG_W, plot_h / H])
                    draw_area(ax, area, d, fmt, G, shade, k)
                    fig.text(0.04 / FIG_W, 1 - 0.04 / H, f"{area}", fontsize=8, fontweight="bold", color=INK, va="top")
                    fig.text(0.04 / FIG_W, 1 - 0.19 / H, f"{role} · {fname} · consensus of 8 models",
                             fontsize=FS_SMALL, color=MUTED, va="top")
                    legend_side(fig, H, min(FIG_W - SIDE_W, left + plot_w + gap), top_in, s)
                else:
                  top_in, bot_in = 0.42, key_height(note, s)
                  plot_w = FIG_W - 0.04
                  plot_h = plot_w * (y1 - y0) / (x1 - x0)
                  if plot_h > MAX_PLOT_H:
                      plot_h = MAX_PLOT_H
                      plot_w = plot_h * (x1 - x0) / (y1 - y0)
                  H = plot_h + top_in + bot_in
                  fig = plt.figure(figsize=(FIG_W, H), dpi=a.dpi)
                  ax = fig.add_axes([(FIG_W - plot_w) / 2 / FIG_W, bot_in / H, plot_w / FIG_W, plot_h / H])
                  draw_area(ax, area, d, fmt, G, shade)
                  role = ("Main map" if fmt == RULES["main_format"] and s == "PA"
                          else "Supplement, NA glow" if s == "NA" else "Supplement")
                  fig.text(0.1 / FIG_W, 1 - 0.06 / H, f"{area}", fontsize=10, fontweight="bold", color=INK, va="top")
                  fig.text(0.1 / FIG_W, 1 - 0.24 / H, f"{role} · {fname} · consensus of 8 models", fontsize=FS_SMALL,
                           color=MUTED, va="top")
                  legend(fig, H, bot_in, note, s)
                folder.mkdir(parents=True, exist_ok=True)
                p = folder / f"{area.split(',')[0].replace(' ', '_')}.png"
                fig.savefig(p, facecolor="white", dpi=a.dpi)
                if a.out:
                    fig.savefig(p.with_suffix(".pdf"), facecolor="white", dpi=a.dpi)
                plt.close(fig)
                print(p, flush=True)
    print("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
