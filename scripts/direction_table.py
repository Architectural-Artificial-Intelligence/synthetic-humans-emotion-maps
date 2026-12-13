"""Per-point direction table, in camera terms (front / right / back / left).

For each point: the view most models rate most positive (PA) and the view
most models rate most negative (NA), how many of the 8 models pick it, and the
mean gap between best and worst view (PA, mean over models). "Front" is
wherever the camera faced at that point, so the table is read point by point.

Needs output/results/rq1_maps_direction/direction_per_point.csv (scripts/direction_effect.py).
    python scripts/direction_table.py -> output/results/rq1_maps_direction/direction_table.csv / .md
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "output/results/rq1_maps_direction"


def main():
    d = pd.read_csv(OUT / "direction_per_point.csv", dtype={"point": str}, keep_default_na=False)
    d["spread"] = d.spread.astype(float)
    pos = pd.read_csv(OUT / "point_positions.csv", dtype={"code": str})
    area = dict(zip(pos.code, pos.area))
    rows = []
    for p, g in d.groupby("point"):
        pa, na = g[g.score == "PA"], g[g.score == "NA"]
        best = pa.best.value_counts(); worst = na.worst.value_counts()
        rows.append(dict(point=p, area=area.get(p, area.get(p.split()[0] + "*", None) or (area[p.split()[0]] + " (extra photo)" if p.split()[0] in area else "not on plan")),
                         most_positive_view=best.index[0], models_agree_pos=int(best.iloc[0]),
                         most_negative_view=worst.index[0], models_agree_neg=int(worst.iloc[0]),
                         pa_gap=round(pa.spread.mean(), 1)))
    t = pd.DataFrame(rows).sort_values(["models_agree_pos", "pa_gap"], ascending=False)
    t.to_csv(OUT / "direction_table.csv", index=False, encoding="utf-8")
    strong = t[(t.models_agree_pos >= 6) & (t.pa_gap >= 5)]
    lines = ["# Which way each point feels best (camera terms)", "",
             f"{len(t)} points. At {len(strong)} points, 6+ of 8 models pick the same most positive view "
             "and the best and worst views differ by 5+ PA points (scale 10-50).", "",
             "| Point | Area | Most positive view (models) | Most negative view (models) | PA gap |",
             "|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.point} | {r.area} | {r.most_positive_view} ({r.models_agree_pos}/8) | "
                     f"{r.most_negative_view} ({r.models_agree_neg}/8) | {r.pa_gap} |")
    (OUT / "direction_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4])); print(t.head(12).to_string(index=False))
    print("\nmost positive = opposite of most negative at", round(100 * (t.most_positive_view != t.most_negative_view).mean()), "% of points (different views)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
