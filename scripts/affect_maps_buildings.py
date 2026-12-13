"""Mock-up (2026-12-11, the authors): unmapped buildings white, covered areas as dashed lines.

    python scripts/affect_maps_buildings.py
        -> output/results/rq1_maps_direction/affect_maps_buildings_2026-12-11/Culture_Square.png and .pdf, qa.txt

the authors marked Fig. 2 (red = large buildings over one storey, blue = a covered area that architects draw as a dashed
line) and the NA map ("This building was not mapped and it must be white").

Drawing only. The colour surface is computed exactly as in affect_maps_carbon_units.py (Gemini Carbon, 3-run panorama
mean, walking-distance IDW, walls and glass block), so every map value and the hide-one-point check stay as they are.
On top of it:
  1. White masks: the free space inside the closed plan outline of the Habima Theatre and of the block at the far left,
     found by flood fill on the drawn plan lines (10 cm grid). Assert: no rated point lies inside a mask. The small
     structure at the top of the covered strip waits for confirmation (rated point 17 sits on its corner).
  2. Dashed lines: the architect's dashed layer of the plaza plan ("מקווקו", DASHED2; make_check_assets skipped it)
     and the outer roof outline of Heichal HaTarbut (layer A_HIDN_UP, HIDDEN2; drawn so far as solid grey lines).
The two parking-entrance pavilions are left as they are: rated point 94 stands under the roof of the western one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ezdxf
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_carbon_units as amu  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402

amb, ar, am, em, mc, plt = amu.amb, amu.ar, amu.am, amu.em, amu.mc, amu.plt
og = am.og
OUT = em.RQ1 / "affect_maps_buildings_2026-12-11"
AREA = "Yaakov garden"
RES = 10.0  # cm, mask grid
SEEDS = {"Habima Theatre": (11000, 16000), "block at the far left": (1500, 17500)}  # plan cm, inside each outline
EDGE_LEFT = {"block at the far left": 0.0}  # plan x of the CAD frame line that cuts the block; white continues to the edge
RECTS: dict = {}  # x0, x1, y0, y1; the structure at the top of the covered strip (17250, 19650, 17646, 18660)
# is left out of the mock-up: rated point 17 sits on its north-west corner, so its outline needs confirming
ROOF = [((26755, 3321), (26772, 12517)), ((16821, 12085), (16805, 3340)), ((16805, 3340), (21833, 3330)),
        ((21833, 3330), (26755, 3321))]  # the four long A_HIDN_UP segments: the hall roof's outer outline
SHOW_DASHED = True  # 12-12 (authors): keep the dashed lines, but say nothing about them in the caption
DASH = dict(colors="#3d3d3d", linewidths=0.55, linestyles=(0, (4, 2.5)), zorder=3.6)
_draw = ar.draw
STATE: dict = {}


def dashed_garden():
    segs_of = og.NS["segs_of"]
    out = []

    def visit(e, parent=None, depth=0, inb=False):
        layer = e.dxf.layer
        if layer == "0" and parent:
            layer = parent
        if e.dxftype() == "INSERT":
            if depth > 5:
                return
            try:
                for v in e.virtual_entities():
                    visit(v, layer, depth + 1, inb or e.dxf.name.startswith("היכל"))
            except Exception:
                pass
            return
        if not inb and layer == "מקווקו":
            out.extend(segs_of(e))
    for e in ezdxf.readfile(og.NS["GARDEN"]).modelspace():
        visit(e)
    return np.array(out, float).reshape(-1, 2, 2)


def masks(G, d):
    x0, x1, y0, y1 = G["box"]
    W, H = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1
    lines = np.zeros((H, W), bool)
    segs = np.concatenate([G["g"][c] for c in ("wall", "glass", "other") if len(G["g"][c])])
    for (ax_, ay), (bx, by_) in segs:
        n = int(max(abs(bx - ax_), abs(by_ - ay)) / RES * 2) + 2
        xs = ((np.linspace(ax_, bx, n) - x0) / RES).astype(int)
        ys = ((np.linspace(ay, by_, n) - y0) / RES).astype(int)
        m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        lines[ys[m], xs[m]] = True
    lab, _ = ndimage.label(~ndimage.binary_dilation(lines, iterations=2))
    out, info = np.zeros((H, W), bool), {}
    for name, (sx, sy) in SEEDS.items():
        k = lab[int((sy - y0) / RES), int((sx - x0) / RES)]
        assert k > 0, name
        m = ndimage.binary_dilation(lab == k, iterations=2)  # back to the line centres
        if name in EDGE_LEFT:  # the block runs on past the plan's frame line at x = 0: white out to the map edge
            c0 = int((EDGE_LEFT[name] - x0) / RES)
            rows = m[:, c0 + 1:c0 + 6].any(axis=1)
            m[rows, :c0 + 3] = True
        info[name] = round(float(m.sum() * (RES / 100) ** 2), 1)
        assert info[name] < 8000, (name, info[name])  # a leak into the square would be far larger
        out |= m
    for name, (a, b, c, e) in RECTS.items():
        m = np.zeros((H, W), bool)
        m[int((c - y0) / RES):int((e - y0) / RES) + 1, int((a - x0) / RES):int((b - x0) / RES) + 1] = True
        info[name] = round(float(m.sum() * (RES / 100) ** 2), 1)
        out |= m
    xy = d[["x", "y"]].to_numpy(float)
    inside = out[((xy[:, 1] - y0) / RES).astype(int), ((xy[:, 0] - x0) / RES).astype(int)]
    assert not inside.any(), list(d.code[inside])
    near = {}  # the rated points closest to a mask, as a check on the outlines
    D = ndimage.distance_transform_edt(~out) * RES
    dist = D[((xy[:, 1] - y0) / RES).astype(int), ((xy[:, 0] - x0) / RES).astype(int)]
    for i in np.argsort(dist)[:6]:
        near[str(d.code.iloc[i])] = round(float(dist[i]), 0)
    info["closest points to a mask (cm)"] = near
    return out, (x0, x0 + W * RES, y0, y0 + H * RES), info


def key(a):
    a = np.round(np.asarray(a, float), 0)
    return {tuple(np.sort(s, axis=0).ravel()) for s in a}


def draw(ax, d, G, s, val, ok, r):
    if STATE.get("area") != AREA:
        return _draw(ax, d, G, s, val, ok, r)
    if not SHOW_DASHED:  # plan lines exactly as in the carbon-units maps; only the white buildings are added
        _draw(ax, d, G, s, val, ok, r)
        white(ax, G)
        return
    roof = np.array(ROOF, float)
    other = G["g"]["other"]
    rk = key(roof)
    near_roof = np.array([any(np.abs(np.sort(seg, axis=0).ravel() - np.array(k)).max() < 30 for k in rk)
                          for seg in np.round(other, 0)]) if len(other) else np.zeros(0, bool)
    G2 = dict(G)
    G2["g"] = dict(G["g"])
    G2["g"]["other"] = other[~near_roof]
    STATE["roof_segments_taken_from_other"] = int(near_roof.sum())
    _draw(ax, d, G2, s, val, ok, r)
    white(ax, G)
    ax.add_collection(LineCollection(np.concatenate([STATE["dashed"], roof]), **DASH))


def white(ax, G):
    m, ext, info = STATE["mask"]
    rgba = np.zeros(m.shape + (4,))
    rgba[m] = (1, 1, 1, 1)
    ax.imshow(rgba, extent=list(ext), origin="lower", interpolation="nearest", zorder=1.5)
    # black outline round each white building (authors, 12-11), like the walls of the pavilion at the top right; under the
    # glass lines, so the Habima's glass front stays blue
    ys = ext[2] + (np.arange(m.shape[0]) + 0.5) * RES
    xs = ext[0] + (np.arange(m.shape[1]) + 0.5) * RES
    ax.contour(xs, ys, ndimage.binary_closing(m, iterations=3).astype(float), levels=[0.5], colors=[em.WALL],
               linewidths=0.5, zorder=3.1)
    ax.set_xlim(G["box"][0], G["box"][1])
    ax.set_ylim(G["box"][2], G["box"][3])


def main():
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints()
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    best, _, means = amb.choose(models)
    assert best == "gemini-4-carbon", best
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    for s in ("PA", "NA"):  # as affect_maps_carbon_units.main
        A = allc.map(means[best][s]).astype(float).dropna()
        lo, hi = np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10
        ar.RANGE[s] = (lo, hi)
        st = amb.STEP[s]
        ar.TICKS[s] = [float(t) for t in np.arange(np.ceil(lo / st) * st, hi, st)
                       if t - lo > 0.15 * (hi - lo) and hi - t > 0.1 * (hi - lo)]
    assert ar.RANGE == {"PA": (16.0, 33.9), "NA": (11.1, 17.3)}, ar.RANGE
    d, G, _, _ = am.prepare(AREA, mp, dec, {})
    STATE.update(area=AREA, dashed=dashed_garden(), mask=masks(G, d))
    ar.draw = draw
    try:
        info = amu.draw_area_units(AREA, mp, dec, means[best], OUT)
    finally:
        ar.draw = _draw
    qa = [mc.fingerprints(), f"model {best}", json.dumps(info, ensure_ascii=False),
          "masks (m2) and closest rated points: " + json.dumps(STATE["mask"][2], ensure_ascii=False),
          f"dashed plaza segments {len(STATE['dashed'])}; roof outline segments 4; "
          f"matching solid grey segments removed {STATE.get('roof_segments_taken_from_other')}",
          f"height at 16.51 cm width: {round(info['height_cm'] * 16.51 / (ar.FIG_W * 2.54), 2)} cm"]
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print("\n".join(qa))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
