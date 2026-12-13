"""Figs. 4 to 8 with darker inner plan lines (2026-12-12, the authors: the inner outlines are hard to see).

    python scripts/affect_maps_darker.py [area ...] [--out DIR] [--dpi 1200]
        -> output/results/rq1_maps_direction/affect_maps_darker_2026-12-12/<area>.png and .pdf

Drawing only. The "other" plan lines (furniture, seating, steps, paving) go from #c4c8cd at 0.2 pt to OTHER_DARK at
0.3 pt, and the tree outlines from #9cc79c to TREE_DARK. Walls, glass, colour field, dots, legend, and every number are
those of affect_maps_carbon_units.py (Figs. 5 to 8) and affect_maps_buildings.py (Fig. 4: white buildings with black
outline, dashed covered areas). Neither script, nor affect_maps.py, is edited; this one swaps the colours at run time.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_buildings as ab  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

amu, am, em, mc = ab.amu, ab.am, ab.em, ab.mc
OTHER_DARK, TREE_DARK, LW = "#878d94", "#6fa86f", 0.3
OUT = em.RQ1 / "affect_maps_darker_2026-12-12"


def draw_lines(ax, g, k):
    """affect_maps.draw_lines with the darker inner lines; walls and glass as before."""
    ax.add_collection(LineCollection(em.turn_xy(g["other"], k), colors=OTHER_DARK, linewidths=LW, zorder=2))
    if "tree" in g and len(g["tree"]):
        ax.add_collection(LineCollection(em.turn_xy(g["tree"], k), colors=TREE_DARK, linewidths=LW, zorder=2))
    if len(g["glass"]):
        ax.add_collection(LineCollection(em.turn_xy(g["glass"], k), colors="white", linewidths=1.6, zorder=3))
    ax.add_collection(LineCollection(em.turn_xy(g["wall"], k), colors="white", linewidths=1.3, zorder=3))
    if len(g["glass"]):
        ax.add_collection(LineCollection(em.turn_xy(g["glass"], k), colors=em.GLASS, linewidths=0.75, zorder=3.2))
    ax.add_collection(LineCollection(em.turn_xy(g["wall"], k), colors=em.WALL, linewidths=0.5, zorder=3.4))


def main():
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else OUT
    names = [a for a in args if not a.startswith("--") and (("--out" not in args) or a != str(out)) and not a.isdigit()]
    am.draw_lines = draw_lines
    em.DPI = int(args[args.index("--dpi") + 1]) if "--dpi" in args else 1200  # 12-12: highest resolution, same size
    out.mkdir(parents=True, exist_ok=True)
    areas = names or list(mc.PLANS)
    rest = [a for a in areas if a != ab.AREA]
    if rest:  # Figs. 5 to 8: the loop of affect_maps_carbon_units.main, for these areas only
        import json
        import numpy as np
        import pandas as pd
        ar, amb = ab.ar, ab.amb
        dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
        assert dec["fingerprints"] == mc.fingerprints()
        models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
        best, _, means = amb.choose(models)
        assert best == "gemini-4-carbon", best
        mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
        allc = pd.read_csv(amu.POINT_POSITIONS, dtype={"code": str}).code
        for s in ("PA", "NA"):
            A = allc.map(means[best][s]).astype(float).dropna()
            lo, hi = np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10
            ar.RANGE[s] = (lo, hi)
            st = amb.STEP[s]
            ar.TICKS[s] = [float(t) for t in np.arange(np.ceil(lo / st) * st, hi, st)
                           if t - lo > 0.15 * (hi - lo) and hi - t > 0.1 * (hi - lo)]
        assert ar.RANGE == {"PA": (16.0, 33.9), "NA": (11.1, 17.3)}, ar.RANGE
        for area in rest:
            assert area in mc.PLANS, area
            print(json.dumps(amu.draw_area_units(area, mp, dec, means[best], out), ensure_ascii=False), flush=True)
    if ab.AREA in areas:  # Fig. 4
        ab.OUT = out
        ab.main()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
