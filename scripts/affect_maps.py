"""Separate PA, NA, and agreement maps on Ofir's glass (2026-12-09; the authors' 12-08 design).

    python scripts/affect_maps.py [--area ...] [--dpi 600] [--fmt pano|spot8|v2] [--rules-only]
        -> output/results/rq1_maps_direction/affect_maps_colour_2026-12-09/ (--rules-only: affect_maps_2026-12-09/)
           <Area>.png and .pdf: (a) PA, (b) NA, (c) agreement on NA, and the key, one figure per area
           NOTES.md, qa.txt

What the panels show (panorama, consensus of the 8 models, map_points.csv):
- (a) PA and (b) NA: each point's value compared with all 223 points. Each model's PANAS scores (10 to 50) become z
  scores within the model, and the 8 models' z are averaged (0 = average point, 1 = one standard deviation). One
  fixed range, -1.5 to +1.5 (rules.json zmax), for every area; darker = higher.
- Colour between the points in every PA and NA panel (the authors' decision, 2026-12-09: no points-only maps): the
  tested weighted mean (1/d^2 by walking distance, walls and glass block) at constant strength with a crisp edge, out
  to one usual spacing (RULES.md 3.11; amendment 1 point 6, with the 8.2% grid allowance of emotion_maps.shading). It
  stops at walls and glass and, in the square, at the garden edge, planters, kerbs, and railings; trees stay clear.
  The hide-one-point check on Ofir's glass (map_check_ofir_2026-12-09/decision.json) is reported per panel in qa.txt
  and NOTES.md; where it fails or never ran, the colour has no check behind it. This departs from amendment 1
  ("fails -> dots only"); --rules-only draws the first 12-09 set, which follows it.
- (c) agreement: how far the 8 models agree on NA at each point (SD of their z: agree below 0.5, some from 0.5,
  strong from 1.0; RULES.md section 2). NA only, because the PA marks did not repeat between runs (review B1).
Colours are set once (PA_RAMP, NA_RAMP, AGREE), so a later choice changes one line each.
Plan lines: data/site/glass_ofir_2026-12-09 (Ofir's marking, scripts/ofir_glass.py). The garden boundary lines are
read from the garden DXF with the 12-08 exec-loader (ofir_glass.NS). map_check.geometry() is never called, and
make_check_assets and heatmap are never imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import emotion_maps as em  # noqa: E402  (helpers only: turn, spread, scale bar, tested shading; no geometry())
import map_check as mc  # noqa: E402
import ofir_glass as og  # noqa: E402  (exec-loaded DXF reader for the garden boundaries; npz names)

import matplotlib.pyplot as plt  # noqa: E402  (em has set the Agg backend)
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

OUT_RULES = em.RQ1 / "affect_maps_2026-12-09"   # the first 12-09 set: colour only where the check passes
OUT = em.RQ1 / "affect_maps_colour_2026-12-09"  # colour in every PA and NA panel
TEST = "--test" in sys.argv
if TEST:  # quick low-resolution draft, kept apart from the real output
    OUT = ROOT / "output/test/am_test"
    sys.argv.remove("--test")
# The authors, 2026-12-09: "dont do only points for NA in any fig", then colour for PA too in the two untested areas
# (balcony, Sela hall). So every PA and NA panel gets colour; --rules-only keeps amendment 1 (fails -> dots only).
COLOUR_EVERYWHERE = True
NPZ = ROOT / "data/site/glass_ofir_2026-12-09"
DECISION = em.RQ1 / "map_check_ofir_2026-12-09" / "decision.json"
FMT = "pano"
ZMAX = em.ZMAX
# ---- colours, one line each (the authors' choice)
PA_RAMP = ["#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"]  # yellow to dark red, the
#   family of the authors' earlier PA heat maps (YlOrRd), starting at a clear tint so the lowest values never read as white
NA_RAMP = list(em.RULES["purple"])[1:]  # the chapter's NA purple from its second step (the first is near white); blue,
#   the authors' earlier NA colour, would hide the glass lines
AGREE = {0: "#ffffff", 1: "#a6a6a6", 2: "#1a1a1a"}  # agree, some, strong disagreement
PA_CMAP = LinearSegmentedColormap.from_list("pa_2026_12_09", PA_RAMP)
NA_CMAP = LinearSegmentedColormap.from_list("na_2026_12_09", NA_RAMP)
CMAP = {"PA": PA_CMAP, "NA": NA_CMAP}
OTHER, TREE, DOT_EDGE = "#c4c8cd", "#9cc79c", "#55595f"
FIG_W = em.FIG_W     # 12.2 cm, the Springer text width
FS, FS_SMALL = 7.5, 7.0
INK, MUTED = em.INK, em.MUTED
DOT_SCALE = 1.15     # dots a little larger than the 12-05 maps, which were drawn one panel to a page width
NAME = {"Yaakov garden": "Culture Square", "Louis hall, ground floor": "Lowy hall, ground floor",  # names as in the
        "Second floor": "Second floor", "Louis balcony": "Lowy balcony", "Sela hall": "Sela hall"}  # doc (Lowy: the sign)
TITLE = {"PA": "PA (positive affect)", "NA": "NA (negative affect)", "agree": "Model disagreement on NA"}
MAX_H = 19.3 / 2.54  # inches: the Springer text height


def geom(area):
    z = np.load(NPZ / f"{og.NAMES[area]}.npz")
    return {k: z[k].astype(float) for k in z.files}


def garden_boundaries(box):
    """emotion_maps.garden_boundaries, line for line, with the exec-loaded reader instead of make_check_assets."""
    import ezdxf
    segs_of, garden = og.NS["segs_of"], og.NS["GARDEN"]
    X0, X1, Y0, Y1 = box
    by = {k: [] for k in em.GARDEN_BOUNDARY}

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
        for (ax_, ay), (bx, by_) in segs_of(e):
            if (X0 <= ax_ <= X1 and Y0 <= ay <= Y1) or (X0 <= bx <= X1 and Y0 <= by_ <= Y1):
                by[layer].append(((ax_, ay), (bx, by_)))
    for e in ezdxf.readfile(garden).modelspace():
        visit(e)
    out = [em.chains_at_least(np.array(v, float).reshape(-1, 2, 2), em.MIN_CHAIN_CM) for v in by.values() if v]
    return np.concatenate(out) if out else np.zeros((0, 2, 2))


def turn_k(area, box):
    """Quarter turns for drawing only: the same turns as the maps now in the doc (emotion_maps --landscape)."""
    return em.TURN_LAND.get(area, 0)


def sealed(G, d):
    """Points that reach no other point outside their hide group on the walking grid (walls and glass block), as in
    map_check.distances. Their colour would be a lone patch of their own score, so they get a dot only, like ג2 on
    12-05. On Ofir's glass: ג2 (ground floor) and G4 (balcony)."""
    xy = d[["x", "y"]].to_numpy()
    D = np.array([[f[t] for t in G["starts"]] for f in
                  (mc.field(G["bar"]["walk_closed"], s, G["res"]) for s in G["starts"])])
    D = np.where(np.isfinite(D) & np.isfinite(D.T), (D + D.T) / 2, np.inf)
    groups = mc.hide_groups(xy)
    return {str(d.code.iloc[i]) for i in range(len(d)) if not np.isfinite(np.delete(D[i], groups[i])).any()}


def reach(G, d, boundary, ok, edge, skip=frozenset()):
    """Cells the colour may fill, on a grid em.GLOW_FINE times finer than the check grid: within the tested reach
    (emotion_maps.shading) and within one usual spacing of a point by the larger of the straight distance and the
    walking distance / 1.0824 on the fine grid, where the garden boundaries block as well; never on a line or under
    a tree. The same extent as the 12-05 glow, filled at constant strength."""
    f = em.GLOW_FINE  # ok and edge come from em.shading, whose reach does not depend on the score
    res = G["res"] / f
    shape = (G["shape"][0] * f, G["shape"][1] * f)
    x0, y0 = G["box"][0], G["box"][2]
    reach_d = np.repeat(np.repeat(ok, f, 0), f, 1)[:shape[0], :shape[1]]
    g = G["g"]
    segs = [g["wall"]] + ([g["glass"]] if len(g["glass"]) else []) + ([boundary] if boundary is not None else [])
    bar = mc.rasterise(np.concatenate([x for x in segs if len(x)]), x0, y0, res, shape, 1)
    canopy = np.zeros(shape, bool)
    if "tree" in g and len(g["tree"]):
        canopy = ndimage.binary_fill_holes(ndimage.binary_dilation(mc.rasterise(g["tree"], x0, y0, res, shape, 0),
                                                                   iterations=1))
    xy = d[["x", "y"]].to_numpy()
    W = int(np.ceil(edge / res)) + 3
    cost = np.where(bar, np.inf, 1.0)
    near = np.full(shape, np.inf)
    for (x, y), code in zip(xy, d["code"].astype(str)):
        if code in em.NO_GLOW or code in skip:  # ג2 and G4 (no other point reaches them), L9 (position unsure)
            continue
        r, c = mc.free_cell(bar, int((y - y0) / res), int((x - x0) / res), win=8)
        ra, rb, ca, cb = max(0, r - W), min(shape[0], r + W + 1), max(0, c - W), min(shape[1], c + W + 1)
        walk, _ = MCP_Geometric(cost[ra:rb, ca:cb], fully_connected=True).find_costs([(r - ra, c - ca)])
        rr, cc = np.ogrid[ra:rb, ca:cb]
        dd = np.maximum(np.hypot(rr - r, cc - c), walk / em.OCTILE) * res / edge
        near[ra:rb, ca:cb] = np.minimum(near[ra:rb, ca:cb], np.where(np.isfinite(walk), dd, np.inf))
    inside = (near < 1.0) & reach_d & ~bar & ~canopy
    return inside, res


def field(val, inside):
    """The tested colour (emotion_maps.shading: 1/d^2 by walking distance, walls and glass block), on the fine grid."""
    idx = ndimage.distance_transform_edt(~np.isfinite(val), return_distances=False, return_indices=True)
    f = em.GLOW_FINE
    val_d = ndimage.zoom(val[idx[0], idx[1]], f, order=1)[:inside.shape[0], :inside.shape[1]]
    return val_d


def draw_lines(ax, g, k):
    ax.add_collection(LineCollection(em.turn_xy(g["other"], k), colors=OTHER, linewidths=0.2, zorder=2))
    if "tree" in g and len(g["tree"]):
        ax.add_collection(LineCollection(em.turn_xy(g["tree"], k), colors=TREE, linewidths=0.2, zorder=2))
    if len(g["glass"]):
        ax.add_collection(LineCollection(em.turn_xy(g["glass"], k), colors="white", linewidths=1.6, zorder=3))
    ax.add_collection(LineCollection(em.turn_xy(g["wall"], k), colors="white", linewidths=1.3, zorder=3))
    if len(g["glass"]):  # white casing under both, so the lines stay clear on dark colour
        ax.add_collection(LineCollection(em.turn_xy(g["glass"], k), colors=em.GLASS, linewidths=0.75, zorder=3.2))
    ax.add_collection(LineCollection(em.turn_xy(g["wall"], k), colors=em.WALL, linewidths=0.5, zorder=3.4))


def dot_radius(xy, span):
    nn = np.sort(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)), 1)[:, 1]
    return DOT_SCALE * min(0.34 * float(np.median(nn)), 0.022 * span)


def draw_panel(ax, area, d, G, k, kind, fill=None, scale=True):
    """kind: "PA", "NA" (dots in the score's colour, field if given) or "agree" (dots by NA disagreement level)."""
    x0, x1, y0, y1 = em.turn_box(G["box"], k)
    if fill is not None:
        val_d, inside, res = fill
        rgba = CMAP[kind](em.t01(val_d))
        rgba[..., 3] = inside.astype(float)
        ext = em.turn_box((G["box"][0], G["box"][0] + inside.shape[1] * res, G["box"][2],
                           G["box"][2] + inside.shape[0] * res), k)
        ax.imshow(np.rot90(rgba, -k), extent=list(ext), origin="lower", interpolation="bilinear", zorder=1)
    draw_lines(ax, G["g"], k)
    xy = em.turn_xy(d[["x", "y"]].to_numpy(), k)
    R = dot_radius(xy, G["span"])
    show = em.spread(xy, R)
    for i, ((px, py), (sx, sy)) in enumerate(zip(xy, show)):
        if np.hypot(sx - px, sy - py) > 0.15 * R:
            ax.plot([px, sx], [py, sy], color="#6b6f75", lw=0.3, zorder=4)
        if kind == "agree":
            face = AGREE[int(d[f"NA_{FMT}_level"].iloc[i])]
        else:
            face = CMAP[kind](float(em.t01(d[f"{kind}_{FMT}_z"].iloc[i])))
        ax.add_patch(Circle((sx, sy), R * 1.3, facecolor="white", edgecolor="none", zorder=5))  # white collar (3.11)
        ax.add_patch(Circle((sx, sy), R, facecolor=face, edgecolor=DOT_EDGE, linewidth=0.3, zorder=6))
    if scale:
        em.scale_bar(ax, (x0, x1, y0, y1), area)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return R


def bar_key(lg, x, y, w, cmap, label):
    lg.text(x, y, label, fontsize=FS, color=INK, va="center", ha="left")
    y -= 0.13
    lg.imshow(cmap(np.linspace(0, 1, 256)[None, :]), extent=[x, x + w, y - 0.035, y + 0.035], aspect="auto", zorder=1)
    for xx, lab, ha in ((x, f"−{ZMAX:g}", "left"), (x + w / 2, "0", "center"), (x + w, f"+{ZMAX:g}", "right")):
        lg.text(xx, y - 0.085, lab, fontsize=FS_SMALL, color=MUTED, ha=ha, va="center")
    return y - 0.21


def agree_key(lg, x, y, r=0.045):
    lg.text(x, y, "Models disagree on NA:", fontsize=FS, color=INK, va="center")
    xx = x
    y -= 0.15
    for lab, lvl in (("no", 0), ("some", 1), ("strongly", 2)):
        lg.add_patch(Circle((xx + r, y), r, facecolor=AGREE[lvl], edgecolor=DOT_EDGE, linewidth=0.35))
        lg.text(xx + 2.6 * r, y, lab, fontsize=FS_SMALL, color=INK, va="center")
        xx += 0.36 if lab == "no" else 0.5
    return y - 0.18


def lines_key(lg, x, y):
    for col, lab, dx in ((em.WALL, "wall", 0.0), (em.GLASS, "glass", 0.55)):
        lg.plot([x + dx, x + dx + 0.24], [y, y], color=col, lw=1.0)
        lg.text(x + dx + 0.3, y, lab, fontsize=FS_SMALL, color=INK, va="center")
    return y - 0.16


def key_cell(fig, H, left, bottom, w, h, any_field):
    lg = fig.add_axes([left / FIG_W, bottom / H, w / FIG_W, h / H])
    lg.set_xlim(0, w)
    lg.set_ylim(0, h)
    lg.set_aspect("equal")
    lg.set_axis_off()
    x, y = 0.12, h - 0.1
    if FMT != "pano":  # e.g. "single photos (mean of 8 views)": the name in bold, the part in brackets below it
        name, _, extra = em.FORMATS[FMT].partition(" (")
        lg.text(x, y, f"Format: {name}", fontsize=FS, color=INK, va="center", fontweight="bold")
        if extra:
            y -= 0.11
            lg.text(x, y, f"({extra}", fontsize=FS_SMALL, color=MUTED, va="center")
        y -= 0.16
    lg.text(x, y, "Map value = mean z of the 8 models", fontsize=FS, color=INK, va="center")
    y -= 0.11
    lg.text(x, y, "z of each model's PANAS scores (10 to 50)", fontsize=FS_SMALL, color=MUTED, va="center")
    y -= 0.1
    lg.text(x, y, "0 = average of all 223 points", fontsize=FS_SMALL, color=MUTED, va="center")
    y -= 0.1
    lg.text(x, y, "±1 = one standard deviation", fontsize=FS_SMALL, color=MUTED, va="center")
    y -= 0.17
    bw = min(1.45, w - 0.3)
    y = bar_key(lg, x, y, bw, PA_CMAP, "PA, darker = more positive")
    y = bar_key(lg, x, y, bw, NA_CMAP, "NA, darker = more negative")
    y = agree_key(lg, x, y + 0.02)
    y = lines_key(lg, x, y + 0.02)
    if any_field:
        lg.text(x, y, "White: no point close enough to colour", fontsize=FS_SMALL, color=MUTED, va="center")
    return lg


def label(fig, H, left, top, letter, text, tag=None):
    fig.text(left / FIG_W, top / H, letter, fontsize=8, fontweight="bold", color=INK, va="bottom", ha="left")
    return fig.text((left + 0.13) / FIG_W, top / H, text + (f" {tag}" if tag else ""), fontsize=FS, color=INK,
                    va="bottom", ha="left")


def check_of(area, s, dec):
    """What the hide-one-point check says about this panel's colour."""
    if FMT != mc.RULES["main_format"]:
        return "not tested (panorama only)"
    if area in mc.RULES["no_shading_areas"]:
        return "not tested"
    return "passes" if dec[s][area]["shading"] else "fails"


def tag_of(area, s, dec):
    if s == "agree" or COLOUR_EVERYWHERE:
        return None
    if FMT != mc.RULES["main_format"] or area in mc.RULES["no_shading_areas"]:
        return "· points only"
    return None if dec[s][area]["shading"] else "· points only"


def prepare(area, mp, dec, cache):
    if area in cache:
        return cache[area]
    d = mp[(mp.area == area) & (mp[f"PA_{FMT}_n"] > 0)].reset_index(drop=True)
    frame = mp[(mp.area == area) & (mp["PA_pano_n"] > 0)]  # the same frame in every format, as in emotion_maps
    g = geom(area)
    G = mc.area_grid(area, frame[["x", "y"]].to_numpy(), em.EXTRA_BOTTOM.get(area, 0.0), geom=g)
    boundary = garden_boundaries(G["box"]) if mc.PLANS[area] is None else None
    fills, info = {}, {"area": area, "points": len(d)}
    sh = {s: em.shading(G, d, s, FMT) for s in ("PA", "NA")
          if COLOUR_EVERYWHERE or (FMT == mc.RULES["main_format"] and dec[s].get(area, {}).get("shading"))}
    if sh:
        assert len(d) == len(frame), area  # the tested grid's start cells belong to the panorama points
    if sh:
        _, _, ok, edge = next(iter(sh.values()))
        assert all((v[2] == ok).all() for v in sh.values())  # the reach is the same for both scores
        skip = sealed(G, d)
        info["dot_only"] = sorted((skip | set(em.NO_GLOW)) & set(d.code.astype(str)))
        inside, res = reach(G, d, boundary, ok, edge, skip)
        assert abs(edge - mc.usual_spacing(d[["x", "y"]].to_numpy())) < 1e-9
        info["filled_m2"] = round(float(inside.sum() * (res / 100) ** 2), 1)
        info["usual_spacing_m"] = round(edge / 100, 2)
        for s, (val, _, _, _) in sh.items():
            fills[s] = (field(val, inside), inside, res)
    for s in ("PA", "NA"):
        z = d[f"{s}_{FMT}_z"].to_numpy(float)
        info[f"{s}_field"] = s in fills
        info[f"{s}_check"] = check_of(area, s, dec)
        info[f"{s}_clipped"] = int((np.abs(z) > ZMAX).sum())
    info["NA_levels"] = {lab: int((d[f"NA_{FMT}_level"] == lv).sum()) for lv, lab in ((0, "agree"), (1, "some"), (2, "strong"))}
    cache[area] = (d, G, fills, info)
    return cache[area]


def figure_area(area, mp, dec, dpi, cache):
    d, G, fills, info = prepare(area, mp, dec, cache)
    k = turn_k(area, G["box"])
    x0, x1, y0, y1 = em.turn_box(G["box"], k)
    M, GAP, LAB = 0.03, 0.12, 0.17
    pw = (FIG_W - 2 * M - GAP) / 2
    ph = pw * (y1 - y0) / (x1 - x0)
    key_h = 1.74 + (0.0 if FMT == "pano" else 0.16 + (0.11 if " (" in em.FORMATS[FMT] else 0.0))  # room for the format lines
    row2 = max(ph, key_h)
    H = LAB + ph + 0.06 + LAB + row2 + 0.03
    assert H <= MAX_H, (area, round(H * 2.54, 1))
    info["height_cm"] = round(H * 2.54, 1)
    fig = plt.figure(figsize=(FIG_W, H), dpi=dpi)
    tops = (H - LAB, H - LAB - ph - 0.06 - LAB)
    cells = [("a", "PA", 0, 0), ("b", "NA", 1, 0), ("c", "agree", 0, 1)]
    for letter, s, col, row in cells:
        left = M + col * (pw + GAP)
        top = tops[row]
        ax = fig.add_axes([left / FIG_W, (top - ph) / H, pw / FIG_W, ph / H])
        info[f"R_{s}"] = draw_panel(ax, area, d, G, k, s, fills.get(s), scale=True)
        label(fig, H, left, top + 0.03, letter, TITLE[s], tag_of(area, s, dec))
    key_cell(fig, H, M + pw + GAP, tops[1] - row2, pw, row2, bool(fills))
    r, fb = fig.canvas.get_renderer(), fig.bbox  # every piece of text must sit inside the figure
    for t in fig.findobj(lambda o: isinstance(o, plt.Text) and o.get_visible() and o.get_text()):
        e = t.get_window_extent(r)
        assert fb.x0 - 1 <= e.x0 and e.x1 <= fb.x1 + 1 and fb.y0 - 1 <= e.y0 and e.y1 <= fb.y1 + 1, (area, t.get_text())
    return fig, info


def save(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", dpi=dpi)
    plt.close(fig)
    print(path, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def notes(infos):
    rows = ["| Figure file | Area | Points | Usual spacing | PA check | NA check | NA: agree / some / strong |",
            "|---|---|---|---|---|---|---|"]
    for i in infos:
        f = f"{i['area'].split(',')[0].replace(' ', '_')}.png"
        sp = f"{i['usual_spacing_m']:.1f} m" if "usual_spacing_m" in i else ""
        lv = i["NA_levels"]
        rows.append(f"| {f} | {NAME[i['area']]} | {i['points']} | {sp} | {i['PA_check']} | {i['NA_check']} | "
                    f"{lv['agree']} / {lv['some']} / {lv['strong']} |")
    mode = ("Every PA and NA panel has colour (the authors' decision, 2026-12-09)." if COLOUR_EVERYWHERE else
            "Colour only where the check passes (amendment 1); every other panel shows points only.")
    text = [
        "# Affect maps on Ofir's glass (2026-12-09)", "",
        "Made by scripts/affect_maps.py, following the authors' design from the 12-08 meeting: separate PA and NA maps, a "
        "map of model disagreement, and stronger contrast. Each area gets one figure: (a) PA, (b) NA, (c) model "
        "disagreement on NA, and a key. " + mode, "",
        *rows, "",
        "Check: the hide-one-point check on Ofir's glass (map_check_ofir_2026-12-09/decision.json; no pass or fail "
        "changed against 12-05). The balcony and Sela hall were never part of it.", "",
        "## What follows the fixed rules",
        "- Map value: each model's panorama scores become z scores over all 223 points, then the 8 models' z are "
        f"averaged (map_points.csv). One fixed range, -{ZMAX:g} to +{ZMAX:g}, in every area; values beyond take the end "
        "colour.",
        "- The colour is the weighted mean the check tests (1/d^2, walking distance, walls and glass block) at constant strength "
        "with a crisp edge, out to one usual spacing (RULES 3.11; amendment 1 point 6). The 12-05 glow faded with "
        "distance; on a heat map read as darker = higher, a fade would make far cells look lower, so the strength is "
        "now constant.",
        "- The colour stops at walls and glass and, in the square, at the garden edge, planters, kerbs, and railings; "
        "trees stay clear. Points ג2 and L9 keep a dot without colour around it, as on 12-05, and so does G4 on the "
        "balcony, which reaches no other point on Ofir's glass (the reason for ג2).",
        "- Panel (c) shows NA disagreement only (SD of the 8 models' z: below 0.5, from 0.5, from 1.0). PA marks are "
        "left off because they did not repeat between runs (review B1).",
        "- Known departure, as listed with the rules: the walking test allows the grid's 8.2% overstatement.", "",
        "## Departure from the rules (the authors' decision, 2026-12-09)",
        "- Amendment 1 says a score that fails the check, and an area that is not tested, shows dots only. The authors "
        "asked for no points-only maps (\"dont do only points for NA in any fig\") and chose colour for PA in the two "
        "untested areas too. So every PA and NA panel now has colour, drawn by the same rule as where the check "
        "passes. Where the check fails or never ran, the colour shows the pattern near the points, but no check backs "
        "it; the table above and the captions say which panels these are.",
        "- The first 12-09 set, which follows amendment 1, stays in affect_maps_2026-12-09 "
        "(python scripts/affect_maps.py --rules-only).", "",
        "## Supplement maps",
        "- supplement_spot8/ (8 views in one request) and supplement_v2/ (single photos, mean of 8 views) hold the same "
        "figures for the two other formats, made with --fmt. Their panels have colour too, by the same choice; the "
        "hide-one-point check ran on the panorama map alone (rules.json main_format), so none of them is tested. "
        "Their z are computed within each format, over the same 223 points.", "",
        "## Drawing choices that are not rules",
        "- Colours, approved by the authors on 2026-12-09, are one constant each in the script (PA_RAMP, NA_RAMP, AGREE): PA yellow to dark red "
        "(the family of the authors' earlier PA heat maps), NA the chapter's purple from its second step, agreement "
        "white, grey, and black. Blue for NA is avoided because the glass lines are blue.",
        "- The key says what the map value is: the z of each model's PANAS scores (10 to 50), so -1.5 to +1.5 reads "
        "as standard deviations from the average point (the authors' 12-08 question about the scale).",
        "- Walls and glass have a white casing so they stay clear on dark colour; dots keep a white collar.",
        "- Quarter turns as in the maps now in the doc. Size: 12.2 cm wide, under the 19.3 cm text height.",
        "- A merged figure (square and ground floor side by side, 6 panels) was drawn as a test at low resolution: "
        "17.7 cm tall before its caption, so with a caption it would not fit the 19.3 cm text height. Not kept.",
        "- Before saving, the script checks that every piece of text lies inside the figure.",
        "- Area names as in the doc: Culture Square for the garden plan, and Lowy hall in place of Louis hall (the "
        "hall's sign; the authors' choice, 2026-12-09). Data keys and file names keep the old names.",
    ]
    (OUT / "NOTES.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", nargs="*", help="only these areas (default: all five)")
    ap.add_argument("--dpi", type=int, default=em.DPI)
    ap.add_argument("--fmt", default="pano", choices=list(em.FORMATS), help="pano (main maps) or a supplement format")
    ap.add_argument("--rules-only", action="store_true",
                    help="colour only where the check passes (amendment 1): the first 12-09 set")
    a = ap.parse_args()
    global FMT, OUT, COLOUR_EVERYWHERE
    if a.rules_only:
        COLOUR_EVERYWHERE = False
        if not TEST:
            OUT = OUT_RULES
    FMT = a.fmt
    if FMT != "pano":
        OUT = OUT / f"supplement_{FMT}"
    dec = json.loads(DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints(), "decision.json was not made under the fixed rules"
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    cache, infos = {}, []
    for area in mc.PLANS:
        if a.area and area not in a.area:
            continue
        fig, info = figure_area(area, mp, dec, a.dpi, cache)
        save(fig, OUT / f"{area.split(',')[0].replace(' ', '_')}.png", a.dpi)
        infos.append(info)
    qa = [mc.fingerprints(),
          f"decision: {DECISION.relative_to(ROOT)} sha256 {sha(DECISION)}",
          f"map_points.csv sha256 {sha(em.RQ1 / 'map_points.csv')}"]
    qa += [f"{p.name} sha256 {sha(p)}" for p in sorted(NPZ.glob("*.npz"))]
    qa += [json.dumps(i, ensure_ascii=False) for i in infos]
    qa.append(f"heatmap loaded: {'heatmap' in sys.modules}; make_check_assets loaded: {'make_check_assets' in sys.modules}")
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    if not a.area and FMT == "pano":
        notes(infos)
    print("\n".join(qa[-len(infos) - 1:]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
