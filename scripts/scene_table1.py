"""
Counts behind Table 1 of the chapter (scene features and PA/NA, panorama and single photos).

Reads only saved results; fits nothing and draws no resamples.
- panorama: output/results/creative_qs/scene_estimates.csv, kind = score, fit = M1
- single photos: output/results/creative_qs/scene_views.csv (view-level M1)
For each feature, outcome and format, it counts the models whose 95% interval lies wholly below
zero ("lower") or wholly above zero ("higher"). SCENE_RESULTS.md counts only the side of the
median; this file also lists the other side, which Table 1 shows where it is not zero.
Usage: python scripts/scene_table1.py  ->  output/results/creative_qs/TABLE1_counts.md
"""
import csv
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "output" / "results" / "creative_qs"
FEATS = [("greenery", "Greenery"), ("sky", "Sky"), ("brightness", "Brightness"),
         ("ceiling", "Ceiling"), ("people", "People")]
TERMS = {t for t, _ in FEATS}
COLS = [("pano", "PA", "PA, panorama"), ("pano", "NA", "NA, panorama"),
        ("photo", "PA", "PA, single photos"), ("photo", "NA", "NA, single photos")]

cells = {}
with open(D / "scene_estimates.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["kind"] == "score" and r["fit"] == "M1" and r["term"] in TERMS:
            cells.setdefault(("pano", r["term"], r["outcome"]), []).append((float(r["lo"]), float(r["hi"])))
with open(D / "scene_views.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["term"] in TERMS:
            cells.setdefault(("photo", r["term"], r["outcome"]), []).append((float(r["lo"]), float(r["hi"])))


def word(key):
    ci = cells[key]
    assert len(ci) == 8, (key, len(ci))
    lo = sum(1 for a, b in ci if b < 0)
    hi = sum(1 for a, b in ci if a > 0)
    parts = ([f"{lo} lower"] if lo else []) + ([f"{hi} higher"] if hi else [])
    return ", ".join(parts) if parts else "0"


lines = ["# Table 1 counts", "",
         "Models (of 8) whose 95% interval lies wholly below zero (lower) or above zero (higher).",
         "Panorama: scene_estimates.csv, score, M1. Single photos: scene_views.csv. Made by scripts/scene_table1.py.", "",
         "| Feature | " + " | ".join(c[2] for c in COLS) + " |",
         "|---" * (len(COLS) + 1) + "|"]
for t, name in FEATS:
    lines.append(f"| {name} | " + " | ".join(word((fmt, t, o)) for fmt, o, _ in COLS) + " |")
(D / "TABLE1_counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
