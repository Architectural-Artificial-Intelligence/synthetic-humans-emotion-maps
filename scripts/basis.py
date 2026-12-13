"""The one basis for every number the chapter reports (step 1, 2026-12-03).

  runs    a model's score is the mean of its 3 runs (the valid ones)
  points  only the points on the plans (paths.POINT_POSITIONS): 224 codes, of which 223 have
          ratings under the same code (J4's only photo is the sitting-height variant "J4 SITTING")
  scores  PA and NA separately; net stays in some tables only for comparison

A point's score pools all its valid ratings: for single photos that is 8 views x 3 runs,
exactly as map_coherence.place_means does. view_means() gives the per-view version
for the analyses that need single views.
"""
from __future__ import annotations
import csv
import numpy as np, pandas as pd
from paths import ROOT, POINT_POSITIONS

RUNS = ("", "_run2", "_run3")
COLS = {"PA": "positive_affect_score", "NA": "negative_affect_score", "net": "net_affect_score"}
csv.field_size_limit(10**9)

POINTS = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code.tolist()
POINT_SET = set(POINTS)


def long(fmt: str, model: str) -> pd.DataFrame:
    """Every valid rating of the 3 runs at the mapped points: point, direction, run, PA, NA, net.

    Valid = the rule place_means uses: no error and a model name; a missing score stays NaN,
    so each score keeps exactly the ratings place_means would keep for it.
    """
    rows = []
    for k, run in enumerate(RUNS, 1):
        with open(ROOT / f"data/runs/results_{fmt}{run}/{model}/all_images_panas.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["source_image"] not in POINT_SET or r.get("error") or not r.get("model"):
                    continue
                rec = dict(point=r["source_image"], direction=r.get("direction") or "", run=k)
                for s, col in COLS.items():
                    rec[s] = float(r[col]) if r.get(col) else np.nan
                rows.append(rec)
    return pd.DataFrame(rows)


def point_means(fmt: str, model: str) -> pd.DataFrame:
    """index = point; columns PA, NA, net; pooled over runs (and views)."""
    return long(fmt, model).groupby("point")[list(COLS)].mean()


def view_means(fmt: str, model: str) -> pd.DataFrame:
    """index = (point, direction); columns PA, NA, net; mean over the 3 runs."""
    return long(fmt, model).groupby(["point", "direction"])[list(COLS)].mean()
