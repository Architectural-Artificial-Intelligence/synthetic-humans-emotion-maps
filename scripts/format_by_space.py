"""Q2 by space: does the format effect differ outdoors (garden), indoors, and by building area?

Per model, score (PA, NA) and part (outdoors / indoors / each building area): mean shift of
8 views and panorama against the single-photo mean (3 runs averaged), and the
ranking agreement (Spearman) between formats inside that part.
Step 2 (2026-12-03): shift_pano_vs_8views, the panorama against the 8 views (the second step of the split;
the first is shift_8views: the same 8 images rated together vs one at a time).

    python scripts/format_by_space.py   -> output/results/rq2_format/format_by_space.csv / .txt
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_coherence import MODELS, SCORES, place_means
from paths import RQ2 as OUT, POINT_POSITIONS

AREAS_IN = ["Louis hall, ground floor", "Second floor", "Louis balcony", "Sela hall"]


def main():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    rows = []
    for m, short in MODELS.items():
        for s, col in SCORES.items():
            F = {f: pos.code.map(place_means(f, m, col)).astype(float) for f in ("v2", "spot8", "pano")}
            parts = [("outdoors", pos.area == "Yaakov garden"), ("indoors", pos.area != "Yaakov garden")]
            parts += [(a, pos.area == a) for a in AREAS_IN]  # by building area (step 1, 2026-12-03)
            for part, sel in parts:
                ok = sel & F["v2"].notna() & F["spot8"].notna() & F["pano"].notna()
                a, b, c = F["v2"][ok], F["spot8"][ok], F["pano"][ok]
                ra, rb, rc = a.round(9), b.round(9), c.round(9)  # equal means tie exactly when ranked (float noise broke ties; 12-03)
                rows.append(dict(model=short, score=s, part=part, n=int(ok.sum()),
                                 shift_8views=(b - a).mean(), shift_pano=(c - a).mean(),
                                 rho_single_8views=spearmanr(ra, rb)[0], rho_single_pano=spearmanr(ra, rc)[0],
                                 rho_8views_pano=spearmanr(rb, rc)[0],
                                 shift_pano_vs_8views=(c - b).mean()))  # step 2: the second step of the split (added last: old columns keep their place)
    d = pd.DataFrame(rows).round(6); d.to_csv(OUT / "format_by_space.csv", index=False)  # 6 decimals: no double rounding (12-03)
    lines = ["Shift vs single-photo mean (points, scale 10-50) and ranking agreement between formats. Median over 8 models [min-max].", ""]
    for (s, part), g in d.groupby(["score", "part"], sort=False):
        f = lambda c: f"{g[c].median():+.1f} [{g[c].min():+.1f} to {g[c].max():+.1f}]" if "shift" in c else f"{g[c].median():.2f} [{g[c].min():.2f}-{g[c].max():.2f}]"
        lines.append(f"{s} {part:8s} n={g.n.iloc[0]:3d}  8 views {f('shift_8views')}  panorama {f('shift_pano')}")
        lines.append(f"             rank r: single~8views {f('rho_single_8views')}  single~pano {f('rho_single_pano')}  8views~pano {f('rho_8views_pano')}")
    txt = "\n".join(lines); (OUT / "format_by_space.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
