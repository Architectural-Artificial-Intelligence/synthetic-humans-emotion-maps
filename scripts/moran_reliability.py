"""RQ1 (peer-review check F3, 2026-12-04): is "PA maps hold together more than NA maps" only reliability?

Run noise in a point's 3-run mean lowers Moran's I: with noise e independent between points, the numerator of I
keeps only the true scores, while the denominator also counts the noise, so I_observed = I_true x reliability.
Here, per format, model and score:
  rel_within_area   1 - (mean over points of the run variance / number of runs) / (within-area variance of the
                    point means, pooled over the 5 areas); the reliability of the area-centred 3-run means
  I_adjusted        morans_I_area_centred (map_coherence.csv, all points) / rel_within_area

    python scripts/moran_reliability.py -> output/results/rq1_maps_direction/map_coherence_reliability.csv / .txt

Reads the ratings and map_coherence.csv only; no model is called (the data is final).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ1, POINT_POSITIONS  # noqa: E402
from basis import long  # noqa: E402
from map_coherence import MODELS, FORMATS  # noqa: E402


def main():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).set_index("code")
    mc = pd.read_csv(RQ1 / "map_coherence.csv", keep_default_na=False, na_values=[""])
    rows = []
    for fname, fmt in FORMATS.items():
        for m, short in MODELS.items():
            d = long(fmt, m)
            for s in ("PA", "NA"):
                t = d[d[s].notna()]
                per_run = t.groupby(["point", "run"])[s].mean().unstack("run")  # a run's point score (mean over its views)
                pm = t.groupby("point")[s].mean()  # the basis point score (all valid ratings pooled)
                pts = [p for p in pm.index if p in pos.index]
                err = (per_run.loc[pts].var(axis=1, ddof=1) / per_run.loc[pts].notna().sum(axis=1)).mean()
                area = pos.loc[pts, "area"].to_numpy()
                c = pm.loc[pts] - pm.loc[pts].groupby(area).transform("mean")
                var_w = float((c ** 2).sum() / (len(pts) - len(set(area))))
                rel = 1 - err / var_w
                I = float(mc[(mc.format == fname) & (mc.model == short) & (mc.score == s) & (mc.part == "all")].morans_I_area_centred.iloc[0])
                rows.append(dict(format=fname, model=short, score=s, n=len(pts), rel_within_area=rel, morans_I_area_centred=I, I_adjusted=I / rel))
    out = pd.DataFrame(rows)
    out.to_csv(RQ1 / "map_coherence_reliability.csv", index=False, float_format="%.6f")
    med = out.groupby(["format", "score"], sort=False)[["rel_within_area", "morans_I_area_centred", "I_adjusted"]].median()
    lines = ["Moran's I (all points, each area centred) divided by the within-area reliability of the 3-run point means; "
             "median over the 8 models", ""]
    for (f, s), r in med.iterrows():
        lines.append(f"  {f:14} {s}  reliability {r.rel_within_area:.3f}  I {r.morans_I_area_centred:.3f}  adjusted I {r.I_adjusted:.3f}")
    txt = "\n".join(lines)
    (RQ1 / "map_coherence_reliability.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
