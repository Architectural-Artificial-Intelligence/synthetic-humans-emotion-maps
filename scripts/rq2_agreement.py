"""
RQ2 - agreement between models (per-view condition).

For PA, NA and net affect, at two levels:
  view  - each of the 1784 views (223 points x 8 directions)
  point - mean of a point's 8 views (223 points)
Basis (step 1, 2026-12-03): 3-run means at the points on the plans (basis.py); before, run 1 at all points.
it reports
  - each model's mean and SD (absolute levels, spread)
  - pairwise Spearman (ranking) and Pearson correlations, with 95% CIs from a
    bootstrap that resamples points (views of one point are not independent)
  - ICC(2,1) absolute agreement and ICC(3,1) consistency across the 8 models
  - H2a: consistency vs absolute agreement (ranking vs levels)
  - H2b: mean Spearman of same-vendor pairs (the two GPT, two Gemini, two Qwen,
    two Kimi models) vs cross-vendor pairs (the other 24), with a bootstrap CI of the difference

Usage: python scripts/rq2_agreement.py [--boot 2000] [--condition view]
Writes output/results/rq4_agreement/rq2_<condition>_*.csv and prints a summary.
"""
import argparse, itertools, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ4  # noqa: E402
from basis import long  # noqa: E402

MODELS = {  # id: vendor
    'gpt-5.4-2026-03-05': 'openai',
    'gpt-6.1-sol': 'openai',
    'gemini-3.1-pro-preview': 'google',
    'gemini-4-carbon': 'google',
    'Qwen3.5-27B': 'alibaba',
    'Qwen3.8-27B': 'alibaba',
    'Kimi-K2.6': 'moonshot',
    'Kimi-K3.1-Pro': 'moonshot',
}
SHORT = {'gpt-5.4-2026-03-05': 'gpt-5.4', 'gpt-6.1-sol': '6.1 Sol',
         'gemini-3.1-pro-preview': '3.1 Pro', 'gemini-4-carbon': 'Carbon',
         'Qwen3.5-27B': 'Qwen3.5', 'Qwen3.8-27B': 'Qwen3.8', 'Kimi-K2.6': 'Kimi K2.6', 'Kimi-K3.1-Pro': 'Kimi K3.1'}
OUTCOMES = {'PA': 'positive_affect_score', 'NA': 'negative_affect_score', 'net': 'net_affect_score'}
FMT = {'view': 'v2', 'spot8': 'spot8', 'pano': 'pano'}


def load(condition):
    """Wide tables (rows = targets, cols = models) of 3-run means at the mapped points (basis.py).

    Returns (views, points): per view, and per point pooled over runs and views (= place_means).
    """
    L = {m: long(FMT[condition], m) for m in MODELS}
    views, points = {}, {}
    for o in OUTCOMES:
        v = pd.concat({m: L[m].groupby(['point', 'direction'])[o].mean() for m in MODELS}, axis=1)
        views[o] = v[list(MODELS)].dropna().rename_axis(['source_image', 'direction'])
        p = pd.concat({m: L[m].groupby('point')[o].mean() for m in MODELS}, axis=1)[list(MODELS)].dropna()
        p.index = pd.MultiIndex.from_arrays([p.index, ['all'] * len(p)], names=['source_image', '_d'])
        points[o] = p
    return views, points


def icc(x):
    """x: n targets x k raters. Returns ICC(2,1) absolute and ICC(3,1) consistency (Shrout & Fleiss)."""
    n, k = x.shape
    gm = x.mean()
    ss_r = k * ((x.mean(1) - gm) ** 2).sum()
    ss_c = n * ((x.mean(0) - gm) ** 2).sum()
    ss_e = ((x - gm) ** 2).sum() - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    icc2 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc3 = (msr - mse) / (msr + (k - 1) * mse)
    return icc2, icc3


def pair_type(a, b):
    return 'same vendor' if MODELS[a] == MODELS[b] else 'cross vendor'


def stats(w):
    """All statistics for one wide table (rows = targets, cols = models)."""
    x = w.values
    xr = np.round(x, 9)  # equal means tie exactly when ranked (float noise broke ties; 12-03 check)
    out = {}
    for a, b in itertools.combinations(range(len(MODELS)), 2):
        out[('rho', a, b)] = spearmanr(xr[:, a], xr[:, b])[0]
        out[('r', a, b)] = pearsonr(x[:, a], x[:, b])[0]
    out['icc2'], out['icc3'] = icc(x)
    cols = list(w.columns)
    by = {}
    for a, b in itertools.combinations(range(len(MODELS)), 2):
        by.setdefault(pair_type(cols[a], cols[b]), []).append(out[('rho', a, b)])
    for t, v in by.items():
        out[('type', t)] = np.mean(v)
    out[('diff', 'same-cross vendor')] = out[('type', 'same vendor')] - out[('type', 'cross vendor')]
    out[('diff', 'icc3-icc2')] = out['icc3'] - out['icc2']
    return out


def boot(w, B, seed=20261124):
    """Cluster bootstrap: resample points, keep all of a point's rows."""
    rng = np.random.default_rng(seed)
    codes, points = pd.factorize(w.index.get_level_values(0))
    rows = [np.flatnonzero(codes == i) for i in range(len(points))]
    reps = []
    for _ in range(B):
        s = rng.integers(0, len(points), len(points))
        reps.append(stats(w.iloc[np.concatenate([rows[i] for i in s])]))
    return reps


def ci(reps, key):
    v = np.array([r[key] for r in reps])
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--condition', default='view', choices=list(FMT))
    args = ap.parse_args()
    os.makedirs(RQ4, exist_ok=True)
    views, points = load(args.condition)
    levels = ['view', 'point'] if args.condition == 'view' else ['point']
    desc, pairs, summ = [], [], []
    for o in OUTCOMES:
        for level in levels:
            t = views[o] if level == 'view' else points[o]
            names = [SHORT[c] for c in t.columns]
            s, reps = stats(t), boot(t, args.boot)
            for i, c in enumerate(t.columns):
                desc.append(dict(outcome=o, level=level, model=SHORT[c], n=len(t), mean=t[c].mean(), sd=t[c].std()))
            for a, b in itertools.combinations(range(len(MODELS)), 2):
                lo, hi = ci(reps, ('rho', a, b)); rlo, rhi = ci(reps, ('r', a, b))
                pairs.append(dict(outcome=o, level=level, pair=f'{names[a]} ~ {names[b]}',
                                  type=pair_type(t.columns[a], t.columns[b]),
                                  spearman=s[('rho', a, b)], sp_lo=lo, sp_hi=hi,
                                  pearson=s[('r', a, b)], pe_lo=rlo, pe_hi=rhi,
                                  mean_diff=(t.iloc[:, a] - t.iloc[:, b]).mean()))
            keys = ['icc2', 'icc3', ('diff', 'icc3-icc2'),
                    ('type', 'same vendor'), ('type', 'cross vendor'), ('diff', 'same-cross vendor')]
            for k in keys:
                lo, hi = ci(reps, k)
                name = k if isinstance(k, str) else ': '.join(k)
                summ.append(dict(outcome=o, level=level, stat=name, value=s[k], lo=lo, hi=hi))
    pre = RQ4 / f'rq2_{args.condition}'
    pd.DataFrame(desc).to_csv(f'{pre}_descriptives.csv', index=False)
    pd.DataFrame(pairs).to_csv(f'{pre}_pairs.csv', index=False)
    pd.DataFrame(summ).to_csv(f'{pre}_summary.csv', index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
    fmt = lambda d: d.round(3).to_string(index=False)
    print(fmt(pd.DataFrame(desc))); print(); print(fmt(pd.DataFrame(pairs).drop(columns=['pe_lo', 'pe_hi']))); print(); print(fmt(pd.DataFrame(summ)))


if __name__ == '__main__':
    main()
