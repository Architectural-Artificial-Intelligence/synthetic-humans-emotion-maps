"""
RQ5 - does the score depend on how a place is shown?

Three conditions per point and model:
  view   - 8 separate requests, one direction each (also: their mean, "view-mean")
  spot8  - all 8 views of the point in one request
  pano   - the 360 panorama in one request

H5a  whole-point scores (spot8, pano) vs the mean of the 8 single views:
     correlation (Pearson, Spearman) and the paired mean difference (level shift)
H5b  spot8~pano agreement vs each one's agreement with a single view
     (mean over the 8 directions of r(whole, that direction)) and with the view-mean
H5c  how much single views of one point differ: ICC(1) of the 8 directions
     (share of variance that lies between points), the within-point SD,
     and the paired difference between the 4 upward and the 4 horizontal views
All CIs: 2000 bootstrap resamples of points.
Basis (step 1, 2026-12-03): 3-run means at the points on the plans (basis.py); before, run 1 at all points.

Usage: python scripts/rq5_presentation.py [--boot 2000]
Writes output/results/rq2_format/rq5_*.csv and prints a summary.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ2  # noqa: E402
from basis import long  # noqa: E402

MODELS = {'gpt-5.4-2026-03-05': 'gpt-5.4', 'gpt-6.1-sol': '6.1 Sol',
          'gemini-3.1-pro-preview': '3.1 Pro', 'gemini-4-carbon': 'Carbon',
          'Qwen3.5-27B': 'Qwen3.5', 'Qwen3.8-27B': 'Qwen3.8', 'Kimi-K2.6': 'Kimi K2.6', 'Kimi-K3.1-Pro': 'Kimi K3.1'}
OUTCOMES = {'PA': 'positive_affect_score', 'NA': 'negative_affect_score', 'net': 'net_affect_score'}
DIRS = ['front', 'right', 'back', 'left', 'front-up', 'right-up', 'back-up', 'left-up']
FMT = {'view': 'v2', 'spot8': 'spot8', 'pano': 'pano'}


def read(cond, m):
    """3-run means at the mapped points (basis.py): one row per view for single photos, else per point."""
    d = long(FMT[cond], m).rename(columns={'point': 'source_image'})
    keys = ['source_image', 'direction'] if cond == 'view' else ['source_image']
    return d.groupby(keys)[list(OUTCOMES)].mean().reset_index()


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def spear(a, b):
    return corr(pd.Series(a).rank().values, pd.Series(b).rank().values)


def icc1(x):
    """One-way ICC(1,1): rows = points, cols = directions."""
    n, k = x.shape
    msb = k * ((x.mean(1) - x.mean()) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def stats(V, S, P):
    """V: n x 8 single views, S/P: n whole-point scores (spot8, pano)."""
    vm = V.mean(1)
    up, hz = V[:, 4:].mean(1), V[:, :4].mean(1)
    out = {
        'H5a r(spot8, view-mean)': corr(S, vm), 'H5a r(pano, view-mean)': corr(P, vm),
        'H5a rho(spot8, view-mean)': spear(S, vm), 'H5a rho(pano, view-mean)': spear(P, vm),
        'H5a mean diff spot8 - view-mean': (S - vm).mean(), 'H5a mean diff pano - view-mean': (P - vm).mean(),
        'H5a mean diff pano - spot8': (P - S).mean(),
        'H5b r(spot8, pano)': corr(S, P),
        'H5b r(spot8, single view) avg': np.mean([corr(S, V[:, j]) for j in range(8)]),
        'H5b r(pano, single view) avg': np.mean([corr(P, V[:, j]) for j in range(8)]),
        'H5c ICC(1) of the 8 directions': icc1(V),
        'H5c within-point SD': np.sqrt(((V - vm[:, None]) ** 2).sum() / (V.shape[0] * 7)),
        'H5c between-point SD of view-mean': vm.std(ddof=1),
        'H5c mean diff up - horizontal': (up - hz).mean(),
        'H5c r(single view, other view of same point) avg': np.mean([corr(V[:, i], V[:, j]) for i in range(8) for j in range(i + 1, 8)]),
    }
    out['H5b r(spot8,pano) - avg r(whole, single view)'] = out['H5b r(spot8, pano)'] - (out['H5b r(spot8, single view) avg'] + out['H5b r(pano, single view) avg']) / 2
    out['H5b r(spot8,pano) - avg r(whole, view-mean)'] = out['H5b r(spot8, pano)'] - (out['H5a r(spot8, view-mean)'] + out['H5a r(pano, view-mean)']) / 2
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--boot', type=int, default=2000); a = ap.parse_args()
    os.makedirs(RQ2, exist_ok=True)
    rng = np.random.default_rng(20261124)
    rows, means = [], []
    for m, short in MODELS.items():
        v, s, p = read('view', m), read('spot8', m), read('pano', m)
        for o in OUTCOMES:
            V = v.pivot(index='source_image', columns='direction', values=o)[DIRS].dropna()
            S = s.set_index('source_image')[o]; P = p.set_index('source_image')[o]
            pts = V.index.intersection(S.index).intersection(P.index)
            Vx, Sx, Px = V.loc[pts].values, S.loc[pts].values, P.loc[pts].values
            st = stats(Vx, Sx, Px)
            reps = [stats(Vx[i], Sx[i], Px[i]) for i in (rng.integers(0, len(pts), len(pts)) for _ in range(a.boot))]
            for k, val in st.items():
                lo, hi = np.percentile([r[k] for r in reps], [2.5, 97.5])
                rows.append(dict(model=short, outcome=o, stat=k, value=val, lo=lo, hi=hi, n=len(pts)))
            means.append(dict(model=short, outcome=o, view_mean=Vx.mean(), spot8=Sx.mean(), pano=Px.mean(),
                              sd_view_single=Vx.std(ddof=1), sd_view_mean=Vx.mean(1).std(ddof=1), sd_spot8=Sx.std(ddof=1), sd_pano=Px.std(ddof=1)))
    r, mn = pd.DataFrame(rows), pd.DataFrame(means)
    r.to_csv(RQ2 / 'rq5_stats.csv', index=False); mn.to_csv(RQ2 / 'rq5_means.csv', index=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500)
    print(mn.round(2).to_string(index=False)); print()
    r['cell'] = r.value.map('{:.2f}'.format) + ' [' + r.lo.map('{:.2f}'.format) + ', ' + r.hi.map('{:.2f}'.format) + ']'
    for o in OUTCOMES:
        print(f'--- {o}'); print(r[r.outcome == o].pivot(index='stat', columns='model', values='cell')[list(MODELS.values())].to_string()); print()


if __name__ == '__main__':
    main()
