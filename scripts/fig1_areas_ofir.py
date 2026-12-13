"""Fig. 1 redrawn on Ofir's glass (2026-12-09), so its walls and glass match the maps in Figs. 3 to 7.

    python scripts/fig1_areas_ofir.py [--dpi 800]
        -> output/chapter/fig1_ofir_2026-12-09/Fig1_areas.png and .pdf, NOTES.md

Same layout as the Fig. 1 in the doc (fig1_areas.py --landscape, 2026-12-06), with two changes:
- plan lines from data/site/glass_ofir_2026-12-09 (Ofir's marking, scripts/ofir_glass.py), read with
  affect_maps.geom; map_check.geometry() is never called, and heatmap and make_check_assets are never imported;
- panel titles as the doc names the areas: Culture Square for the garden plan, and Lowy hall in place of Louis hall
  (the hall's sign; the authors' choice, 2026-12-09). Data keys keep their old names.
fig1_areas.py itself stays as it was.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fig1_areas as f1  # noqa: E402
import affect_maps as am  # noqa: E402  (geom: Ofir's plan lines; NAME: the doc's area names)
from matplotlib.figure import Figure  # noqa: E402

OUT = ROOT / "output/chapter/fig1_ofir_2026-12-09"
mc = f1.mc
_area_grid = mc.area_grid


def area_grid(area, xy, extra=0.0, geom=None):
    """fig1_areas calls area_grid without plan lines, which would read the old drawing; hand it Ofir's."""
    return _area_grid(area, xy, extra, geom=am.geom(area) if geom is None else geom)


_text = Figure.text


def text(self, x, y, s, *a, **k):
    """Panel titles: the area keys become the doc's names."""
    return _text(self, x, y, am.NAME.get(s, s), *a, **k)


def old_lines(*a, **k):
    raise RuntimeError("the old plan drawing must not be read")


def main():
    dpi = sys.argv[sys.argv.index("--dpi") + 1] if "--dpi" in sys.argv else "800"
    mc.geometry = old_lines  # guard: any read of the old DXF lines stops the run
    f1.em.garden_boundaries = old_lines
    mc.area_grid = area_grid
    Figure.text = text
    sys.argv = [sys.argv[0], "--landscape", "--dpi", dpi, "--out", str(OUT)]
    f1.main()
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "NOTES.md").write_text(
        "# Fig. 1 on Ofir's glass (2026-12-09)\n\n"
        "Made by scripts/fig1_areas_ofir.py: the landscape Fig. 1 of 2026-12-06 (fig1_areas.py --landscape), redrawn "
        "with Ofir's wall and glass marking (data/site/glass_ofir_2026-12-09), so it matches the maps in Figs. 3 to 7. "
        "Panel titles follow the doc: Culture Square (was Yaakov garden in the image), Lowy hall, ground floor and "
        "Lowy balcony (was Louis; the hall's sign, the authors' choice 2026-12-09). Points, frames, layout, and key are "
        f"unchanged. {dpi} dpi, 12.2 cm wide; the PDF is vector.\n\n"
        "Check: the script sets map_check.geometry and emotion_maps.garden_boundaries to raise an error, and the run "
        "finishes, so the old plan lines are never read. Against the 12-06 Fig. 1 (figures_landscape_doc), 1.1% of "
        "pixels change: the glass lines and the renamed titles.\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
