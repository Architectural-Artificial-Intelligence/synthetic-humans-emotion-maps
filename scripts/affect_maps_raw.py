"""PA and NA maps in raw PANAS scores, drawn the way heatmap.py drew them (mock-up, 2026-12-10).

User (12-10): no z scores; each point shows the mean of the eight models' raw panorama score (basis.point_means,
the 3-run mean, PANAS sum 10 to 50); colour legend at the bottom. White = the low end of the range shown.
Both colour scales run over the full PANAS range, 10 to 50 (authors, 12-10); legend = one gradient bar.
Otherwise as affect_maps_og.py:

    python scripts/affect_maps_og.py
        -> output/results/rq1_maps_direction/affect_maps_og_2026-12-10/Lowy_hall_ground_floor.png and .pdf, qa.txt

Why: the authors wanted clearer maps. The authors (12-10): white at the start, PA rising to golden yellow and
NA rising to deep blue, no circles; follow the original heatmap script; only the PA and NA maps.

What heatmap.py did, and is followed here (heatmap.py is read, not run or imported):
- inverse-distance weighting, power 2, by walking distance (walls block), over every cell any point reaches;
  no reach limit, so there are no discs;
- a white-to-colour ramp, white at the low end of the range (heat_wr / heat_wb);
- bilinear drawing, walls on top.
Kept from the chapter maps: each point's mean z of the eight models, the fixed range -1.5 to +1.5 (clipped), Ofir's
glass as a barrier, L9 out of the colour (its position is unsure; it keeps its dot).
DEPARTURE: the chapter rule (RULES.md 3.11, amendment 1 point 6) stops the colour one usual spacing from each point.
This mock-up drops that limit, as heatmap.py had none. The hide-one-point check was not rerun for it.
No text on the image apart from the panel letters and the legend values (authors, 12-10).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import affect_maps as am  # noqa: E402  (points, plan, and walking grid only)
import basis  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402

em, mc = am.em, am.mc
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = em.RQ1 / "affect_maps_raw_2026-12-10"
AREA = "Louis hall, ground floor"
FS = 8.0
FIG_W = am.FIG_W
# Change of plan (authors, 12-10): PA green, NA red; each scale runs from the lowest to the highest score the models
# actually gave, i.e. the min and max of the 8-model mean over all 223 points (set in main, same for every area).
RANGE = {"PA": None, "NA": None}
TICKS = {"PA": [20, 25, 30], "NA": [13, 15]}  # inner ticks; the max is labelled too
IDW_POWER = 2  # as heatmap.py
CMAP = {  # white at the lowest observed score, as heatmap.py's heat_* ramps
    # PA: lighter top, and most of the change in the upper part where most scores lie (median 27.8) (authors, 12-10)
    "PA": LinearSegmentedColormap.from_list("w_green", [(0.0, "#ffffff"), (0.35, "#f1f9ee"), (0.55, "#cdebc5"), (0.68, "#9ad694"),
                                                        (0.82, "#55b75d"), (1.0, "#1f8a3a")], N=4096),
    "NA": LinearSegmentedColormap.from_list("w_red", ["#ffffff", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"], N=4096),
}
DOT_MM = 0.35


def surface(G, d, s):
    """heatmap.py's interpolation: 1/d^2 by walking distance over every reachable cell."""
    bar = G["bar"][mc.DRAWN]
    v = d[f"{s}_raw"].to_numpy(float)
    num, den = np.zeros(G["shape"]), np.zeros(G["shape"])
    for i, st in enumerate(G["starts"]):
        if str(d.code.iloc[i]) == "L9":
            continue
        f = mc.field(bar, st, G["res"])
        w = np.where(np.isfinite(f), 1.0 / np.maximum(f, em.RULES["min_distance_cm"]) ** IDW_POWER, 0.0)
        num += w * v[i]
        den += w
    ok = (den > 0) & ~bar
    return np.where(ok, num / np.maximum(den, 1e-300), np.nan), ok


def draw(ax, d, G, s, val, ok, r):
    x0, x1, y0, y1 = G["box"]
    lo, hi = RANGE[s]
    rgba = CMAP[s](np.clip((val - lo) / (hi - lo), 0, 1))
    rgba[..., 3] = ok.astype(float)
    ext = (x0, x0 + ok.shape[1] * G["res"], y0, y0 + ok.shape[0] * G["res"])
    ax.imshow(rgba, extent=list(ext), origin="lower", interpolation="bilinear", zorder=1)
    am.draw_lines(ax, G["g"], 0)
    for x, y in d[["x", "y"]].to_numpy():
        ax.add_patch(Circle((x, y), r, facecolor=am.INK, edgecolor="white", linewidth=0.3, zorder=6))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color(am.INK)


def legend(fig, H, left, bottom, w, h):
    """One shared bar (authors, 12-10): PA max (left end, under map a) <- centre -> NA max (right end, under map b).
    Each half runs from the lowest observed score (centre, white) to the highest; the centre is labelled 0."""
    lg = fig.add_axes([left / FIG_W, bottom / H, w / FIG_W, h / H])
    lg.set_xlim(0, w)
    lg.set_ylim(0, h)
    lg.set_axis_off()
    x, bh = 0.32, 0.11
    bw = w - 2 * x
    y = h - 0.06 - bh
    half = bw / 2
    # colours run from each observed min (centre) to its max (ends); the centre is labelled 0 (authors, 12-10)
    t = np.linspace(0, 1, 1024)
    lg.imshow(CMAP["PA"](t[::-1])[None, :], extent=[x, x + half, y, y + bh], aspect="auto")
    lg.imshow(CMAP["NA"](t)[None, :], extent=[x + half, x + bw, y, y + bh], aspect="auto")
    lg.add_patch(Rectangle((x, y), bw, bh, facecolor="none", edgecolor=am.DOT_EDGE, linewidth=0.3))
    lg.plot([x + half, x + half], [y - 0.03, y], color=am.INK, lw=0.4)
    lg.text(x + half, y - 0.05, "0", fontsize=FS, color=am.INK, ha="center", va="top")
    for s_, sign in (("PA", -1), ("NA", 1)):
        lo, hi = RANGE[s_]
        for v in TICKS[s_] + [hi]:
            xx = x + half + sign * half * (v - lo) / (hi - lo)
            lg.plot([xx, xx], [y - 0.03, y], color=am.INK, lw=0.4)
            lg.text(xx, y - 0.05, f"{v:.1f}" if v == hi else f"{v:g}", fontsize=FS, color=am.INK, ha="center", va="top")
    lg.text(x - 0.06, y + bh / 2, "PA", fontsize=FS, fontweight="bold", color=am.INK, ha="right", va="center")
    lg.text(x + bw + 0.06, y + bh / 2, "NA", fontsize=FS, fontweight="bold", color=am.INK, ha="left", va="center")


def main():
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints(), "decision.json was not made under the fixed rules"
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    d, G, _, info = am.prepare(AREA, mp, dec, {})
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    for s in ("PA", "NA"):
        A = pd.DataFrame({m: allc.map(basis.point_means("pano", m)[s]).astype(float) for m in models}).mean(1)
        A = A.dropna()  # J4 is in the positions file but has no ratings
        assert len(A) == 223
        RANGE[s] = (np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10)  # rounded outward, so no score is clipped
        info[f"{s}_scale_all_223"] = [float(v) for v in RANGE[s]]
        V = pd.DataFrame({m: d.code.map(basis.point_means("pano", m)[s]).astype(float) for m in models})
        d[f"{s}_raw"] = V.mean(1)
        info[f"{s}_raw_min_max"] = [round(float(d[f"{s}_raw"].min()), 2), round(float(d[f"{s}_raw"].max()), 2)]
        assert d[f"{s}_raw"].notna().all()
    x0, x1, y0, y1 = G["box"]
    M, GAP, LAB, LEG = 0.03, 0.12, 0.15, 0.42
    pw = (FIG_W - 2 * M - GAP) / 2
    ph = pw * (y1 - y0) / (x1 - x0)
    H = LAB + ph + 0.04 + LEG
    r = DOT_MM * (x1 - x0) / (pw * 25.4)
    fig = plt.figure(figsize=(FIG_W, H), dpi=em.DPI)
    for c, (s, letter) in enumerate((("PA", "a"), ("NA", "b"))):
        left = M + c * (pw + GAP)
        val, ok = surface(G, d, s)
        info[f"{s}_filled_m2"] = round(float(ok.sum() * (G["res"] / 100) ** 2), 1)
        ax = fig.add_axes([left / FIG_W, LEG / H + 0.04 / H, pw / FIG_W, ph / H])
        draw(ax, d, G, s, val, ok, r)
        fig.text(left / FIG_W, (H - LAB + 0.02) / H, letter, fontsize=FS, fontweight="bold", color=am.INK,
                 va="bottom", ha="left")
    legend(fig, H, M, 0.0, FIG_W - 2 * M, LEG)
    info["height_cm"] = round(H * 2.54, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "Lowy_hall_ground_floor.png"
    fig.savefig(p, dpi=em.DPI, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
    qa = [mc.fingerprints(), f"affect_maps.py sha256 {sha(ROOT / 'scripts/affect_maps.py')} (imported; not changed)",
          f"map_points.csv sha256 {sha(em.RQ1 / 'map_points.csv')}", json.dumps(info, ensure_ascii=False),
          "DEPARTURES: raw scores, not z; no one-spacing reach (heatmap.py style); hide-one-point check not rerun."]
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print(p)
    print(qa[3])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
