"""
Independent recheck of scripts/scene_analysis.py (rules: output/results/creative_qs/RULES.md).

Shares nothing with the analysis except the input files: no basis.py, no statsmodels, no scene_features.py.
- ratings read straight from the run CSVs (valid row = mapped code, no error, a model name)
- panorama features recomputed from the label maps (pixel - 1 = class; cos-latitude row weights) and the images
- view features from rq3_segmentation.csv and the Nov-30 rq3_features.csv brightness (an earlier, separate computation)
- every model fitted with numpy lstsq on its own design matrix; CIs recomputed from the saved resamples
- every table cell of SCENE_RESULTS.md rebuilt here and looked up in the file
Usage: python scripts/scene_recheck.py
"""
import csv, re
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/results/creative_qs'
csv.field_size_limit(10 ** 9)
FOLD = ['gpt-5.4-2026-03-05', 'gpt-6.1-sol', 'gemini-3.1-pro-preview', 'gemini-4-carbon', 'Qwen3.5-27B', 'Qwen3.8-27B',
        'Kimi-K2.6', 'Kimi-K3.1-Pro']
NAME = ['GPT-5.4', 'GPT Sol', 'Gemini 3.1', 'Gemini Carbon', 'Qwen3.5', 'Qwen3.8', 'Kimi K2.6', 'Kimi K3.1']
PAI = 'interested excited strong enthusiastic proud alert inspired determined attentive active'.split()
NAI = 'distressed upset guilty scared hostile irritable ashamed nervous jittery afraid'.split()
FE = ['greenery', 'sky', 'ceiling', 'brightness', 'people']
U = np.array([0.1, 0.1, 0.1, 0.1, 0.001])
problems = []


def check(ok, what):
    if not ok:
        problems.append(what)


pos = pd.read_csv(ROOT / 'output/results/rq1_maps_direction/point_positions.csv', dtype={'code': str}).set_index('code')
codes = set(pos.index)


def load(fmt, f):
    d = []
    for run in ('', '_run2', '_run3'):
        with open(ROOT / f'data/runs/results_{fmt}{run}/{f}/all_images_panas.csv', encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                if r['source_image'] in codes and not r.get('error') and r.get('model'):
                    num = lambda c: float(r[c]) if r.get(c) else np.nan   # a missing value stays missing
                    d.append([r['source_image'], r.get('direction', ''), num('positive_affect_score'),
                              num('negative_affect_score')] + [num(c) for c in PAI + NAI])
    return pd.DataFrame(d, columns=['point', 'dir', 'PA', 'NA'] + PAI + NAI)


# ---- ratings
R = {f: load('pano', f) for f in FOLD}
pts = sorted(set(R[FOLD[0]].point))
check(len(pts) == 223 and all(sorted(set(R[f].point)) == pts for f in FOLD), 'point set')
check(all(R[f].groupby('point').size().eq(3).all() for f in FOLD), 'three runs per point')
mx = max(float((R[f][PAI].sum(1) - R[f].PA).abs().max()) + float((R[f][NAI].sum(1) - R[f].NA).abs().max()) for f in FOLD)
check(mx < 1e-9, f'item sums {mx}')
PM = {f: R[f].groupby('point').mean(numeric_only=True).loc[pts] for f in FOLD}

# ---- panorama features from the label maps
hdr = next(csv.reader(open(OUT / 'pano_segmentation.csv', encoding='utf-8')))[1:]
cls = {n: i for i, n in enumerate(hdr)}
groups = {'greenery': ['tree', 'grass', 'plant', 'flower', 'palm', 'field'], 'sky': ['sky'], 'ceiling': ['ceiling'],
          'people': ['person']}
lat = np.pi / 2 - (np.arange(512) + 0.5) / 512 * np.pi
w = np.repeat(np.cos(lat)[:, None], 1024, 1); w /= w.sum()
feat = {}
for p in pts:
    lab = np.array(Image.open(OUT / 'pano_seg_maps' / f'{p}.png')).astype(int) - 1
    check(lab.shape == (512, 1024) and lab.min() >= 0, f'label map {p}')
    sh = np.bincount(lab.ravel(), weights=w.ravel(), minlength=len(hdr))
    rgb = np.asarray(Image.open(ROOT / f'data/images/views_v2/{p}/{p}_equirectangular.png').convert('RGB'), float) / 255
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    cw = np.cos(np.pi / 2 - (np.arange(y.shape[0]) + 0.5) / y.shape[0] * np.pi)
    feat[p] = [sum(sh[cls[c]] for c in groups['greenery']), sh[cls['sky']], sh[cls['ceiling']],
               float((y.mean(1) * cw).sum() / cw.sum()), sh[cls['person']]]
Ffull = np.array([feat[p] for p in pts])                       # shares at full precision from the label maps
seg = pd.read_csv(OUT / 'pano_segmentation.csv', dtype={'source_image': str}).set_index('source_image').loc[pts]
shc = np.column_stack([seg[groups['greenery']].sum(1), seg.sky, seg.ceiling, seg.person])  # stored at 6 decimals
SH = [0, 1, 2, 4]
dsh = np.abs(Ffull[:, SH] - shc).max()
check(dsh <= 6 * 5e-7 + 1e-12, f'label-map shares vs stored shares differ by {dsh}')  # greenery adds up to 6 rounded classes
Fr = Ffull.copy(); Fr[:, SH] = shc                               # the rules' source: the stored shares
fa = pd.read_csv(OUT / 'scene_features_pano.csv', dtype={'point': str}).set_index('point').loc[pts, FE].to_numpy()
check(np.abs(Fr - fa).max() < 1e-12, f'pano features differ by {np.abs(Fr - fa).max()}')
print(f'pano features: label maps vs stored shares max |diff| {dsh:.1e} (6-decimal storage); feature file matches to '
      f'{np.abs(Fr - fa).max():.1e}')
F = Fr / U
area = pos.loc[pts, 'area'].to_numpy()
O = (area == 'Yaakov garden').astype(float)
X0 = np.column_stack([np.ones(223), O]); X1 = np.column_stack([np.ones(223), O, F])

E = pd.read_csv(OUT / 'scene_estimates.csv', keep_default_na=False, na_values=[''])  # 'NA' is a score name, not missing
E = E[E.kind == 'score']


def lsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ---- point estimates, gaps, Gelbach
mine = []
d0 = F[O == 1].mean(0) - F[O == 0].mean(0)
RS = np.load(OUT / 'scene_resamples.npz'); R6 = [RS[f'r6_{i}'] for i in range(2000)]
for f, nm in zip(FOLD, NAME):
    for s in ('PA', 'NA'):
        y = PM[f][s].to_numpy()
        gap = y[O == 1].mean() - y[O == 0].mean()
        b0, b1 = lsq(X0, y), lsq(X1, y)
        check(abs(b0[1] - gap) < 1e-10, 'M0 gap = difference of means')
        parts = b1[2:] * d0
        check(abs((b0[1] - b1[1]) - parts.sum()) < 1e-10, 'Gelbach identity')
        bb = np.array([lsq(X1[i], y[i]) for i in R6])
        bg = np.array([lsq(X0[i], y[i])[1] for i in R6])
        dl = np.array([F[i][O[i] == 1].mean(0) - F[i][O[i] == 0].mean(0) for i in R6])
        rows = [('M0', 'gap', gap, bg)] + [('M1', t, b1[k], bb[:, k]) for k, t in enumerate(['outdoors'] + FE, 1)] + \
               [('gelbach', t, parts[k], bb[:, k + 2] * dl[:, k]) for k, t in enumerate(FE)] + \
               [('gelbach', 'explained', parts.sum(), (bb[:, 2:] * dl).sum(1))]
        for fit, t, e, a in rows:
            lo, hi = np.percentile(a, [2.5, 97.5])
            mine.append(dict(model=nm, outcome=s, fit=fit, term=t, est=e, lo=lo, hi=hi))
M = pd.DataFrame(mine)
J = M.merge(E, on=['model', 'outcome', 'fit', 'term'], suffixes=('', '_a'))
check(len(J) == len(M), 'all rechecked estimates found in the analysis file')
for c in ('est', 'lo', 'hi'):
    dmax = float((J[c] - J[c + '_a']).abs().max())
    check(dmax < 1e-6, f'{c} differs by {dmax}')                                 # file stores 6 decimals
print(f'core: {len(J)} estimates and CIs match (max |diff| est {float((J.est - J.est_a).abs().max()):.1e}, '
      f'lo {float((J.lo - J.lo_a).abs().max()):.1e}, hi {float((J.hi - J.hi_a).abs().max()):.1e})')

# ---- how much the 6-decimal storage of the shares moves the results (information, not a check)
X1f = np.column_stack([np.ones(223), O, Ffull / U])
dfull = max(abs(lsq(X1f, PM[f][s].to_numpy())[k] - lsq(X1, PM[f][s].to_numpy())[k])
            for f in FOLD for s in ('PA', 'NA') for k in range(1, 7))
print(f'full-precision shares move the M1 estimates by at most {dfull:.1e} PANAS points (printed precision 0.01)')
check(dfull < 5e-3, 'storage rounding would change a printed number')

# ---- resamples are whole blocks, stratified by area
bl = pd.read_csv(OUT / 'scene_blocks.csv', dtype={'point': str}).set_index('point').loc[pts]
kk = bl.groupby('area').block6.nunique().to_dict()
check(kk == {'Yaakov garden': 16, 'Louis hall, ground floor': 10, 'Second floor': 7, 'Louis balcony': 3, 'Sela hall': 2}, f'blocks {kk}')
b6 = bl.block6.to_numpy()
for i in R6[:200]:
    for a, k in kk.items():
        sub = i[area[i] == a]
        cnt = pd.Series(b6[sub]).value_counts()
        size = pd.Series(b6).value_counts()
        check(all(cnt[b] % size[b] == 0 for b in cnt.index) and sum(cnt[b] // size[b] for b in cnt.index) == k,
              f'resample is not whole blocks in {a}')

# ---- rebuild the table cells and look them up in SCENE_RESULTS.md
md = (OUT / 'SCENE_RESULTS.md').read_text(encoding='utf-8')


def cellof(q):
    q = q.set_index('model').loc[NAME]
    med = float(np.median(q.est)); sd = np.sign(med)
    n = int(((q.lo > 0) & (sd > 0)).sum() + ((q.hi < 0) & (sd < 0)).sum())
    return f'{med:+.2f} ({q.est.min():+.2f} to {q.est.max():+.2f}), {n}/8'


cells = 0
for (fit, t, s), q in M.groupby(['fit', 'term', 'outcome']):
    c = cellof(q)
    check(c in md, f'cell not in SCENE_RESULTS.md: {fit} {t} {s} {c}'); cells += 1
for s in ('PA',):
    g0 = M[(M.fit == 'M0') & (M.outcome == s)].set_index('model').est
    ex = M[(M.fit == 'gelbach') & (M.term == 'explained') & (M.outcome == s)].set_index('model').est
    check(f'median {np.median(ex[NAME] / g0[NAME]):.0%}' in md, 'share explained')

# ---- single photos
segv = pd.read_csv(ROOT / 'output/results/rq4_agreement/rq3_segmentation.csv', dtype={'source_image': str})
old = pd.read_csv(ROOT / 'output/results/rq4_agreement/rq3_features.csv', dtype={'source_image': str})
segv = segv[segv.source_image.isin(pts)].merge(old[['source_image', 'direction', 'brightness']], on=['source_image', 'direction'])
segv = segv.sort_values(['source_image', 'direction']).reset_index(drop=True)
check(len(segv) == 1784, 'views')
FV = np.column_stack([segv[groups['greenery']].sum(1), segv.sky, segv.ceiling, segv.brightness, segv.person]) / U
OV = (pos.loc[segv.source_image, 'area'].to_numpy() == 'Yaakov garden').astype(float)
XV = np.column_stack([np.ones(len(segv)), OV, FV])
VE = pd.read_csv(OUT / 'scene_views.csv', keep_default_na=False, na_values=[''])
vmax = 0.0
for f, nm in zip(FOLD, NAME):
    v = load('v2', f).groupby(['point', 'dir'])[['PA', 'NA']].mean().loc[list(zip(segv.source_image, segv.direction))]
    for s in ('PA', 'NA'):
        b = lsq(XV, v[s].to_numpy())
        a = VE[(VE.model == nm) & (VE.outcome == s)].set_index('term').est
        vmax = max(vmax, max(abs(b[k] - a[t]) for k, t in enumerate(['outdoors'] + FE, 1)))
check(vmax < 1e-3, f'view estimates differ by {vmax}')   # brightness here from the Nov-30 file (float32): small drift allowed
print(f'single photos: estimates match within {vmax:.1e} (brightness from the separate Nov-30 computation)')

# ---- disagreement
DE = pd.read_csv(OUT / 'scene_disagreement.csv', keep_default_na=False, na_values=[''])
for s in ('PA', 'NA'):
    Z = np.column_stack([(PM[f][s] - PM[f][s].mean()) / PM[f][s].std(ddof=1) for f in FOLD])
    b = lsq(X1, Z.std(1, ddof=1))
    a = DE[(DE.fit == 'M1') & (DE.outcome == s)].set_index('term').est
    check(max(abs(b[k] - a[t]) for k, t in enumerate(['outdoors'] + FE, 1)) < 1e-5, f'disagreement {s}')
    check(f'{b[2]:+.3f}' in md, f'disagreement {s} greenery cell')

# ---- words
gre = re.compile(r'\b(trees?|greenery|plants?|planted|plantings?|foliage|leaf|leaves|leafy|vegetation|grass|grassy|lawn|'
                 r'shrubs?|bush|bushes|palms?)\b', re.I)
txt = []
for f in FOLD:
    for run in ('', '_run2', '_run3'):
        with open(ROOT / f'data/runs/results_pano{run}/{f}/all_images_panas.csv', encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                if r['source_image'] in codes and not r.get('error') and r.get('model'):
                    txt.append((r['source_image'], bool(gre.search((r.get('reasoning') or '') + ' ' + (r.get('brief_description') or '')))))
T = pd.DataFrame(txt, columns=['point', 'hit']).groupby('point').hit.mean().loc[pts]
rho = pd.Series(T.to_numpy()).rank().corr(pd.Series(Fr[:, 0]).rank())
check(f'Spearman rho {rho:.2f}' in md, f'words rho {rho:.2f}')

# ---- items (M0 gap, M1 greenery), sensitivities S1/S2/S3: estimates, CIs, and the printed cells
EA = pd.read_csv(OUT / 'scene_estimates.csv', keep_default_na=False, na_values=[''])
AR = ['Yaakov garden', 'Louis hall, ground floor', 'Second floor', 'Louis balcony', 'Sela hall']
XS1 = np.column_stack([np.ones(223), O, np.delete(F, 2, 1)])
XS2 = np.column_stack([(area == a).astype(float) for a in AR] + [F])
R12 = [RS[f'r12_{i}'] for i in range(2000)]
YI = np.column_stack([PM[f][it].to_numpy() for f in FOLD for it in PAI + NAI])
YS = np.column_stack([PM[f][s].to_numpy() for f in FOLD for s in ('PA', 'NA')])
ic = [(nm, it) for nm in NAME for it in PAI + NAI]; sc = [(nm, s) for nm in NAME for s in ('PA', 'NA')]


def bootci(X, Yb, R):
    bb = np.array([lsq(X[i], Yb[i]) for i in R])
    return np.percentile(bb, 2.5, axis=0), np.percentile(bb, 97.5, axis=0)


rows = []
b0, b1 = lsq(X0, YI), lsq(X1, YI)
(l0, h0), (l1, h1) = bootci(X0, YI, R6), bootci(X1, YI, R6)
for j, (nm, it) in enumerate(ic):
    rows += [dict(kind='item', model=nm, outcome=it, fit='M0', term='gap', est=b0[1, j], lo=l0[1, j], hi=h0[1, j]),
             dict(kind='item', model=nm, outcome=it, fit='M1', term='greenery', est=b1[2, j], lo=l1[2, j], hi=h1[2, j])]
for fit, X, R, terms in (('S1', XS1, R6, ['outdoors', 'greenery', 'sky', 'brightness', 'people']),
                         ('S2', XS2, R6, AR + FE), ('S3', X1, R12, ['outdoors'] + FE)):
    bs = lsq(X, YS); ls, hs = bootci(X, YS, R)
    off = 0 if fit == 'S2' else 1
    for j, (nm, s) in enumerate(sc):
        for k, t in enumerate(terms):
            if fit == 'S2' and t not in FE:
                continue
            rows.append(dict(kind='score', model=nm, outcome=s, fit=fit, term=t, est=bs[k + off, j],
                             lo=ls[k + off, j], hi=hs[k + off, j]))
M2 = pd.DataFrame(rows)
J2 = M2.merge(EA, on=['kind', 'model', 'outcome', 'fit', 'term'], suffixes=('', '_a'))
check(len(J2) == len(M2), f'items/sensitivities found {len(J2)} of {len(M2)}')
d2 = max(float((J2[c] - J2[c + '_a']).abs().max()) for c in ('est', 'lo', 'hi'))
check(d2 < 1e-6, f'items/sensitivities differ by {d2}')
for it in PAI + NAI:
    for fit, t in (('M0', 'gap'), ('M1', 'greenery')):
        c = cellof(M2[(M2.outcome == it) & (M2.fit == fit) & (M2.term == t)])
        check(c in md, f'item cell {it} {fit} {c}'); cells += 1
for c_ in FE:
    parts = []
    for s in ('PA', 'NA'):
        seq = []
        for fit in ('M1', 'S1', 'S2', 'S3'):
            q = (M[(M.fit == 'M1') & (M.term == c_) & (M.outcome == s)] if fit == 'M1'
                 else M2[(M2.kind == 'score') & (M2.fit == fit) & (M2.term == c_) & (M2.outcome == s)])
            if not len(q):
                seq.append('–'); continue
            q = q.set_index('model').loc[NAME]; med = float(np.median(q.est)); sd = np.sign(med)
            n = int(((q.lo > 0) & (sd > 0)).sum() + ((q.hi < 0) & (sd < 0)).sum())
            seq.append(f'{"+" if sd > 0 else "−"}{n}')
        parts.append(' → '.join(seq))
    row = f'| {c_} | {parts[0]} | {parts[1]} |'
    check(row in md, f'sensitivity row {row}'); cells += 1
print(f'items and sensitivities: {len(J2)} estimates and CIs match (max |diff| {d2:.1e})')

# ---- CIs of the single-photo and disagreement models, and the words rates
YV = np.column_stack([load('v2', f).groupby(['point', 'dir'])[s].mean().loc[list(zip(segv.source_image, segv.direction))]
                      .to_numpy() for f in FOLD for s in ('PA', 'NA')])
vr = {i: np.flatnonzero(segv.source_image.to_numpy() == p) for i, p in enumerate(pts)}
vb = np.array([lsq(XV[np.concatenate([vr[i] for i in idx])], YV[np.concatenate([vr[i] for i in idx])]) for idx in R6])
vlo, vhi = np.percentile(vb, 2.5, axis=0), np.percentile(vb, 97.5, axis=0)
dv = 0.0
for j, (nm, s) in enumerate(sc):
    a_ = VE[(VE.model == nm) & (VE.outcome == s)].set_index('term')
    for k, t in enumerate(['outdoors'] + FE, 1):
        dv = max(dv, abs(vlo[k, j] - a_.lo[t]), abs(vhi[k, j] - a_.hi[t]))
check(dv < 1e-3, f'single-photo CIs differ by {dv}')   # brightness from the Nov-30 float32 file: small drift allowed
for t in ['outdoors'] + FE:
    for s in ('PA', 'NA'):
        js = [j for j, (nm, s2) in enumerate(sc) if s2 == s]; k = (['outdoors'] + FE).index(t) + 1
        q = pd.DataFrame(dict(model=NAME, est=[lsq(XV, YV[:, j])[k] for j in js], lo=vlo[k, js], hi=vhi[k, js]))
        check(cellof(q) in md, f'single-photo cell {t} {s} {cellof(q)}'); cells += 1
ZD = {s: np.column_stack([(PM[f][s] - PM[f][s].mean()) / PM[f][s].std(ddof=1) for f in FOLD]).std(1, ddof=1) for s in ('PA', 'NA')}
for s in ('PA', 'NA'):
    db = np.array([lsq(X1[i], ZD[s][i]) for i in R6]); be = lsq(X1, ZD[s])
    lo_, hi_ = np.percentile(db, 2.5, axis=0), np.percentile(db, 97.5, axis=0)
    for k, t in enumerate(['outdoors'] + FE, 1):
        check(f'{be[k]:+.3f} ({lo_[k]:+.3f} to {hi_[k]:+.3f})' in md, f'disagreement cell {s} {t}'); cells += 1
    check(f'{s} {ZD[s].mean():.3f}' in md, f'mean disagreement {s}')
zero, top = T[Fr[:, 0] == 0], T[Fr[:, 0] >= np.quantile(Fr[:, 0], .75)]
check(f'{zero.mean():.0%} of explanations at the {len(zero)} points' in md and f'{top.mean():.0%} at the {len(top)} points' in md,
      'words rates')
print(f'single-photo CIs match within {dv:.1e}; disagreement and words cells rebuilt')
print(f'table cells rebuilt and found: {cells}')
print('PROBLEMS:' if problems else 'ALL CHECKS PASS', *problems, sep='\n- ')
