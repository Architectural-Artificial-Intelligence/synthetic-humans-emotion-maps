"""Fig. 2 (study areas) with the covered areas dashed, as in the Fig. 4 mock-up (2026-12-11, the authors).

    python scripts/fig2_areas_buildings.py [--dpi 800]
        -> output/chapter/fig2_buildings_2026-12-12/Fig2_areas.png and .pdf, NOTES.md

The 12-09 figure (fig1_areas_ofir.py, unchanged) plus, on the Culture Square panel only: the plaza plan's dashed layer
("מקווקו") and the outer roof outline of Heichal HaTarbut (four A_HIDN_UP segments, until now solid grey lines), drawn
dashed. Fig. 2 has no colour, so its buildings are already white. The ground-floor plan of the hall (louis.dxf) has no
roof outline: its dashed A_HIDN_UP lines are all inside the hall, so that panel is unchanged.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fig1_areas_ofir as fo  # noqa: E402
import affect_maps_buildings as ab  # noqa: E402  (dashed plaza lines and the roof outline, as in the Fig. 4 mock-up)

f1, mc, em = fo.f1, fo.mc, fo.f1.em
OUT = ROOT / "output/chapter/fig2_buildings_2026-12-12"
SQUARE = "Yaakov garden"
ROOF = np.array(ab.ROOF, float)
DASHED = ab.dashed_garden()
_grid, _panel = fo.area_grid, f1.panel
COUNT = {}


def area_grid(area, xy, extra=0.0, geom=None):
    G = _grid(area, xy, extra, geom)
    if area == SQUARE:  # the roof outline is drawn dashed below, so it leaves the solid grey lines
        o = G["g"]["other"]
        rk = ab.key(ROOF)
        hit = np.array([any(np.abs(np.sort(s, axis=0).ravel() - np.array(k)).max() < 30 for k in rk)
                        for s in np.round(o, 0)])
        COUNT["roof segments taken from the grey lines"] = int(hit.sum())
        G = dict(G)
        G["g"] = dict(G["g"])
        G["g"]["other"] = o[~hit]
    return G


def panel(ax, area, d, k=0):
    n = _panel(ax, area, d, k)
    if area == SQUARE:
        ax.add_collection(LineCollection(em.turn_xy(np.concatenate([DASHED, ROOF]), k), colors="#3d3d3d",
                                         linewidths=0.45, linestyles=(0, (4, 2.5)), zorder=3.6))
        COUNT["dashed segments"] = len(DASHED) + len(ROOF)
    return n


_save = fo.Figure.savefig


def savefig(self, *a, **k):
    """Key: one more line under "glass", a dashed line for covered areas (added once per figure)."""
    if not getattr(self, "_covered_key", False):
        lg = self.axes[-1]
        t = [x for x in lg.texts if x.get_text() == "glass"]
        assert len(t) == 1
        y = t[0].get_position()[1] - 0.16
        lg.plot([0.0, 0.14], [y, y], color="#3d3d3d", lw=0.8, ls=(0, (4, 2.5)))
        lg.text(0.17, y, "covered area", fontsize=em.FS, color=em.INK, va="center")
        self._covered_key = True
    return _save(self, *a, **k)


def main():
    fo.Figure.savefig = savefig
    fo.OUT = OUT
    fo.area_grid = area_grid
    f1.panel = panel
    fo.main()
    assert COUNT.get("roof segments taken from the grey lines") == 4 and COUNT.get("dashed segments") == 15, COUNT
    for ext in ("png", "pdf"):
        src = OUT / f"Fig1_areas.{ext}"
        if src.exists():
            src.replace(OUT / f"Fig2_areas.{ext}")
    (OUT / "NOTES.md").write_text(
        "# Fig. 2 with dashed covered areas (2026-12-11)\n\n"
        "Made by scripts/fig2_areas_buildings.py: the 12-09 study-area figure (fig1_areas_ofir.py) with, on the Culture "
        "Square panel, the plaza plan's dashed layer and the roof outline of Heichal HaTarbut drawn dashed (authors: "
        "covered areas are drawn as a dashed line). Points, frames, layout, and key are unchanged. " + str(COUNT) + "\n",
        encoding="utf-8")
    print(COUNT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
