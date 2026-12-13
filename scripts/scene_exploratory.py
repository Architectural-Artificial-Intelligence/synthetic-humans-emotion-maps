"""
Creative q's, exploratory (AMENDMENT_2.md): does the sky -> PA result survive without brightness?
Sky and brightness correlate 0.71 across the 223 points, and their parts of the garden gap nearly cancel,
so M1 is refitted without brightness (E1). Same data, units, resamples, and reporting as scene_analysis.py.
Writes output/results/creative_qs/EXPLORATORY_no_brightness.md
Usage: python scripts/scene_exploratory.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import basis  # noqa: E402
from paths import ROOT, POINT_POSITIONS  # noqa: E402

OUT = ROOT / 'output/results/creative_qs'
FOLD = ['gpt-5.4-2026-03-05', 'gpt-6.1-sol', 'gemini-3.1-pro-preview', 'gemini-4-carbon', 'Qwen3.5-27B', 'Qwen3.8-27B',
        'Kimi-K2.6', 'Kimi-K3.1-Pro']
FE = ['greenery', 'sky', 'ceiling', 'brightness', 'people']
U = {'greenery': .1, 'sky': .1, 'ceiling': .1, 'brightness': .1, 'people': .001}
pos = pd.read_csv(POINT_POSITIONS, dtype={'code': str}).set_index('code')
P = pd.read_csv(OUT / 'scene_features_pano.csv', dtype={'point': str}).set_index('point')
pm = {f: basis.point_means('pano', f) for f in FOLD}
pts = sorted(pm[FOLD[0]].index)
O = (pos.loc[pts, 'area'] == 'Yaakov garden').to_numpy(float)
RS = np.load(OUT / 'scene_resamples.npz'); R6 = [RS[f'r6_{i}'] for i in range(2000)]
L = ['# Exploratory (AMENDMENT_2.md): sky and the other features without brightness', '',
     'Panorama, 223 points, per model; median over the 8 models (lowest to highest), n of 8 with a 95% CI clear of zero '
     'on the median\'s side; same 2,000 block resamples as SCENE_RESULTS.md.', '',
     '| Term | Unit | PA, M1 (with brightness) | PA, E1 (without) | NA, M1 | NA, E1 |', '|---|---|---|---|---|---|']
res = {}
for name, feats in (('M1', FE), ('E1', [c for c in FE if c != 'brightness'])):
    X = np.column_stack([np.ones(len(pts)), O] + [P.loc[pts, c].to_numpy() / U[c] for c in feats])
    Y = np.column_stack([pm[f].loc[pts, s].to_numpy() for f in FOLD for s in ('PA', 'NA')])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    bb = np.array([np.linalg.lstsq(X[i], Y[i], rcond=None)[0] for i in R6])
    lo, hi = np.percentile(bb, 2.5, axis=0), np.percentile(bb, 97.5, axis=0)
    for k, t in enumerate(['outdoors'] + feats, 1):
        for si, s in enumerate(('PA', 'NA')):
            j = [m * 2 + si for m in range(8)]
            est, l_, h_ = b[k, j], lo[k, j], hi[k, j]
            med = float(np.median(est)); sd = np.sign(med)
            n = int(((l_ > 0) & (sd > 0)).sum() + ((h_ < 0) & (sd < 0)).sum())
            res[(name, t, s)] = f'{med:+.2f} ({est.min():+.2f} to {est.max():+.2f}), {n}/8'
for t in ['outdoors'] + FE:
    unit = 'PANAS points' if t == 'outdoors' else ('per +0.1 luma' if t == 'brightness' else
                                                  'per +0.1 pp of view' if t == 'people' else 'per +10 pp of view')
    L.append(f'| {t} | {unit} | {res[("M1", t, "PA")]} | {res.get(("E1", t, "PA"), "–")} | {res[("M1", t, "NA")]} | '
             f'{res.get(("E1", t, "NA"), "–")} |')
main = (OUT / 'SCENE_RESULTS.md').read_text(encoding='utf-8')
assert res[('M1', 'sky', 'PA')] in main and res[('M1', 'greenery', 'NA')] in main, 'M1 does not reproduce SCENE_RESULTS.md'
L += ['', 'Check: the M1 columns reproduce SCENE_RESULTS.md section 1 (sky PA and greenery NA cells found there).']
(OUT / 'EXPLORATORY_no_brightness.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))

# ---- the same check for single photos (view level, each view's own features)
V = pd.read_csv(OUT / 'scene_features_views.csv', dtype={'point': str})
V = V[V.point.isin(pts)].sort_values(['point', 'direction']).reset_index(drop=True)
vy = []
for f in FOLD:
    vm = basis.long('v2', f).groupby(['point', 'direction'])[['PA', 'NA']].mean().loc[list(zip(V.point, V.direction))]
    vy += [vm.PA.to_numpy(), vm.NA.to_numpy()]
VY = np.column_stack(vy)
VO = (pos.loc[V.point, 'area'].to_numpy() == 'Yaakov garden').astype(float)
vr = {i: np.flatnonzero(V.point.to_numpy() == p) for i, p in enumerate(pts)}
vres = {}
for name, feats in (('M1', FE), ('E1', [c for c in FE if c != 'brightness'])):
    X = np.column_stack([np.ones(len(V)), VO] + [V[c].to_numpy() / U[c] for c in feats])
    b = np.linalg.lstsq(X, VY, rcond=None)[0]
    bb = np.array([np.linalg.lstsq(X[np.concatenate([vr[i] for i in idx])], VY[np.concatenate([vr[i] for i in idx])],
                                   rcond=None)[0] for idx in R6])
    lo, hi = np.percentile(bb, 2.5, axis=0), np.percentile(bb, 97.5, axis=0)
    for k, t in enumerate(['outdoors'] + feats, 1):
        for si, s in enumerate(('PA', 'NA')):
            j = [m * 2 + si for m in range(8)]
            est = b[k, j]; med = float(np.median(est)); sd = np.sign(med)
            n = int(((lo[k, j] > 0) & (sd > 0)).sum() + ((hi[k, j] < 0) & (sd < 0)).sum())
            vres[(name, t, s)] = f'{med:+.2f} ({est.min():+.2f} to {est.max():+.2f}), {n}/8'
assert vres[('M1', 'sky', 'PA')] in main and vres[('M1', 'greenery', 'PA')] in main, 'view M1 does not reproduce SCENE_RESULTS.md'
L += ['', '## Single photos (view level, 1,784 views)', '',
      '| Term | Unit | PA, M1 (with brightness) | PA, E1 (without) | NA, M1 | NA, E1 |', '|---|---|---|---|---|---|']
for t in ['outdoors'] + FE:
    unit = 'PANAS points' if t == 'outdoors' else ('per +0.1 luma' if t == 'brightness' else
                                                  'per +0.1 pp of view' if t == 'people' else 'per +10 pp of view')
    L.append(f'| {t} | {unit} | {vres[("M1", t, "PA")]} | {vres.get(("E1", t, "PA"), "–")} | {vres[("M1", t, "NA")]} | '
             f'{vres.get(("E1", t, "NA"), "–")} |')
L += ['', 'Check: the view M1 columns reproduce SCENE_RESULTS.md section 5 (sky PA and greenery PA cells found there).']
(OUT / 'EXPLORATORY_no_brightness.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[-11:]))
