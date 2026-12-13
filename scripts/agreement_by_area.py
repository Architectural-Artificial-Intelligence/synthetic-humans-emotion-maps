"""How well do the 8 models agree, floor by floor and format by format?

For each area x format x score (PA, NA), using the mean of the 3 runs per point:

  W         Kendall's W: do the 8 models rank the places in this area the same
            way? 0 = no agreement, 1 = identical order. p from the Friedman
            chi-square (df = n - 1). 95% CI by bootstrapping places (2000).
  rho       mean Spearman correlation over the 28 model pairs (W's plain cousin).
  ICC(C,k)  consistency of the 8-model average: how much the map colour would
            stay the same if 8 other, similar models were used. >= .75 good,
            >= .90 excellent (Koo & Li 2016).

Rankings are within the area, so each model's overall level does not matter.

    python scripts/agreement_by_area.py
Writes output/results/rq4_agreement/agreement_by_area.csv and .txt.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_coherence import MODELS, FORMATS, SCORES, place_means
from paths import RQ4 as OUT, POINT_POSITIONS

AREAS = ["Yaakov garden", "Louis hall, ground floor", "Second floor", "Louis balcony", "Sela hall"]
rng = np.random.default_rng(7)


def kendall_w(X):
    """X: places x models, no NaN. Ties get average ranks (W with tie correction)."""
    n, m = X.shape
    R = np.apply_along_axis(stats.rankdata, 0, np.round(X, 9))  # equal means tie exactly (float noise broke ties; 12-03)
    S = ((R.sum(1) - m * (n + 1) / 2) ** 2).sum()
    T = sum(((c := np.unique(R[:, j], return_counts=True)[1]) ** 3 - c).sum() for j in range(m))
    return 12 * S / (m ** 2 * (n ** 3 - n) - m * T)


def icc_ck(X):
    n, k = X.shape
    gm = X.mean()
    ssr = k * ((X.mean(1) - gm) ** 2).sum()
    ssc = n * ((X.mean(0) - gm) ** 2).sum()
    sse = ((X - gm) ** 2).sum() - ssr - ssc
    msr = ssr / (n - 1); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / msr


def mean_rho(X):
    r = stats.spearmanr(np.round(X, 9)).correlation
    return r[np.triu_indices(X.shape[1], 1)].mean()


def main():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    rows = []
    for fname, fmt in FORMATS.items():
        for s, col in SCORES.items():
            M = pd.concat({MODELS[m]: pos.code.map(place_means(fmt, m, col)).astype(float) for m in MODELS}, axis=1)
            for area in AREAS + ["All areas"]:
                sel = (pos.area == area) if area != "All areas" else pos.area.notna()
                X = M[sel].dropna().to_numpy()
                n, m = X.shape
                w = kendall_w(X)
                chi = m * (n - 1) * w
                p = stats.chi2.sf(chi, n - 1)
                bs = [kendall_w(X[idx]) for idx in (rng.integers(0, n, n) for _ in range(2000))]
                rows.append(dict(format=fname, score=s, area=area, n=n, W=w,
                                 W_lo=np.nanpercentile(bs, 2.5), W_hi=np.nanpercentile(bs, 97.5), p=p,
                                 rho=mean_rho(X), ICC_ck=icc_ck(X)))
    df = pd.DataFrame(rows)
    df.round(6).to_csv(OUT / "agreement_by_area.csv", index=False)  # 6 decimals: no double rounding (12-03)
    lines = []
    for s in SCORES:
        lines.append(f"== {s}: Kendall's W [95% CI]  /  ICC(C,k) of the 8-model average")
        t = df[df.score == s].pivot(index="area", columns="format", values=["W", "W_lo", "W_hi", "ICC_ck", "n", "p"])
        for a in AREAS + ["All areas"]:
            cells = []
            for f in FORMATS:
                star = "" if t.loc[a, ("p", f)] < .05 else " n.s."
                cells.append(f"{f}: W {t.loc[a, ('W', f)]:.2f} [{t.loc[a, ('W_lo', f)]:.2f}-{t.loc[a, ('W_hi', f)]:.2f}]{star}, ICC {t.loc[a, ('ICC_ck', f)]:.2f}")
            lines.append(f"  {a} (n={int(t.loc[a, ('n', 'single photos')])}): " + " | ".join(cells))
        lines.append("")
    txt = "\n".join(lines); (OUT / "agreement_by_area.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
