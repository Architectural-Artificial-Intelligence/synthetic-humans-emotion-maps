"""Per-spot consensus and disagreement of the 8 AIs, for the emotion maps.

Rules: output/results/rq1_maps_direction/map_check/RULES.md (fixed 2026-12-05, before any result).

    python scripts/map_points.py
        -> output/results/rq1_maps_direction/map_points.csv
           output/results/rq1_maps_direction/map_check/disagreement_summary.txt

For each AI and format: the 3-run mean per spot (basis.point_means), z over the 223 rated spots (ddof 1).
  consensus     mean of the 8 AIs' z (the map value)
  disagreement  SD of the 8 AIs' z (ddof 1)
  level         0 agree (< cut_some), 1 some, 2 strong (>= cut_strong); cut-offs from rules.json, same for PA and NA
Leaves hotspots_points.csv (old basis, read by older scripts) untouched.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ1, POINT_POSITIONS  # noqa: E402
import basis  # noqa: E402

CHECK = RQ1 / "map_check"
RULES_FILE = CHECK / "rules.json"
RULES = json.loads(RULES_FILE.read_text(encoding="utf-8"))
OUT = RQ1 / "map_points.csv"


def rules_hash() -> str:
    return hashlib.sha256(RULES_FILE.read_bytes()).hexdigest()


def level(sd: pd.Series) -> pd.Series:
    lv = np.where(sd >= RULES["cut_strong"], 2, np.where(sd >= RULES["cut_some"], 1, 0))
    return pd.Series(np.where(sd.isna(), np.nan, lv), index=sd.index)


def main():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    out = pos.copy()
    lines = [f"rules.json sha256 {rules_hash()}",
             f"cut-offs: some >= {RULES['cut_some']}, strong >= {RULES['cut_strong']} (SD of the 8 AIs' z-scores)", ""]
    names = {0: "agree", 1: "some", 2: "strong"}
    for fmt, fname in RULES["formats"].items():
        for s in ("PA", "NA"):
            Z = {}
            for m in RULES["models"]:
                v = pos.code.map(basis.point_means(fmt, m)[s]).astype(float)
                Z[m] = (v - v.mean()) / v.std(ddof=RULES["z_ddof"])
            Z = pd.DataFrame(Z)
            n = Z.notna().sum(1)
            key = f"{s}_{fmt}"
            out[f"{key}_z"] = Z.mean(1).where(n > 0).round(6)
            out[f"{key}_sd"] = Z.std(1, ddof=RULES["disagreement_ddof"]).where(n > 1).round(6)
            out[f"{key}_level"] = level(out[f"{key}_sd"])
            out[f"{key}_n"] = n
            rated = n > 0
            short = int(((n > 0) & (n < len(RULES["models"]))).sum())
            cnt = out.loc[rated, f"{key}_level"].value_counts().reindex([0, 1, 2], fill_value=0)
            tot = int(rated.sum())
            sd = out.loc[rated, f"{key}_sd"]
            lines.append(f"{fname:14s} {s}: {tot} spots | " + " | ".join(
                f"{names[k]} {int(cnt[k])} ({100 * cnt[k] / tot:.0f}%)" for k in (0, 1, 2))
                + f" | median SD {sd.median():.2f} | spots with fewer than 8 AIs: {short}")
    lines += ["", "Panorama, by area:"]
    for s in ("PA", "NA"):
        key = f"{s}_pano"
        for a, g in out[out[f"{key}_n"] > 0].groupby("area", sort=False):
            cnt = g[f"{key}_level"].value_counts().reindex([0, 1, 2], fill_value=0)
            lines.append(f"  {s} {a:26s} n={len(g):3d} | " + " | ".join(f"{names[k]} {int(cnt[k])}" for k in (0, 1, 2))
                         + f" | median SD {g[f'{key}_sd'].median():.2f}")
    out.to_csv(OUT, index=False, encoding="utf-8")
    txt = "\n".join(lines)
    (CHECK / "disagreement_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print("saved", OUT.relative_to(OUT.parents[3]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
