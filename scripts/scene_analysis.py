"""
Creative q's: scene features and the affect the models attribute (rules: output/results/creative_qs/RULES.md).

Core (panorama, 223 points, per model, PA and NA apart):
  M0  score ~ outdoors                                   raw garden-building gap
  M1  score ~ outdoors + greenery + sky + ceiling + brightness + people
  gap split (Gelbach 2016): gap_M0 - gap_M1 = sum_k beta_k(M1) * delta_k
Sensitivities: S1 M1 without ceiling; S2 area dummies instead of outdoors; S3 blocks of about 12 points.
Checks: Q6 the 20 items; Q7 single photos at view level; Q10 model disagreement; Q9 word counts.
Uncertainty: spatial block bootstrap (k-means blocks within areas, resampled within areas), 2,000 resamples.

Point estimates: statsmodels OLS. Bootstrap: numpy lstsq with all outcomes at once (same X per resample).
Writes output/results/creative_qs/: scene_estimates.csv, scene_items.csv, scene_views.csv,
scene_disagreement.csv, scene_words.csv, words_check_sample.csv, scene_blocks.csv, scene_resamples.npz,
SCENE_RESULTS.md.
Usage: python scripts/scene_analysis.py
"""
from __future__ import annotations
import csv, hashlib, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basis  # noqa: E402
from paths import ROOT, POINT_POSITIONS  # noqa: E402

OUT = ROOT / 'output/results/creative_qs'
RULES_SHA = '5558d0f1e2b081439035988ce41584ebb29b218e0ac0195fb277a76b3b79907d'
assert hashlib.sha256((OUT / 'RULES.md').read_bytes()).hexdigest() == RULES_SHA, 'RULES.md changed since it was fixed'

MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
NAMES = list(MODELS.values())
FEATS = ['greenery', 'sky', 'ceiling', 'brightness', 'people']
UNIT = {'greenery': 0.10, 'sky': 0.10, 'ceiling': 0.10, 'brightness': 0.1, 'people': 0.001}
UNIT_TXT = {'greenery': 'per +10 pp of view', 'sky': 'per +10 pp of view', 'ceiling': 'per +10 pp of view',
            'brightness': 'per +0.1 luma', 'people': 'per +0.1 pp of view'}
AREAS = ['Yaakov garden', 'Louis hall, ground floor', 'Second floor', 'Louis balcony', 'Sela hall']
K6 = {'Yaakov garden': 16, 'Louis hall, ground floor': 10, 'Second floor': 7, 'Louis balcony': 3, 'Sela hall': 2}
K12 = {'Yaakov garden': 8, 'Louis hall, ground floor': 5, 'Second floor': 3, 'Louis balcony': 2, 'Sela hall': 1}
B, SEED = 2000, 20261207
PA_ITEMS = ['interested', 'excited', 'strong', 'enthusiastic', 'proud', 'alert', 'inspired', 'determined', 'attentive', 'active']
NA_ITEMS = ['distressed', 'upset', 'guilty', 'scared', 'hostile', 'irritable', 'ashamed', 'nervous', 'jittery', 'afraid']
ITEMS = PA_ITEMS + NA_ITEMS
GREEN_RE = re.compile(r'\b(trees?|greenery|plants?|planted|plantings?|foliage|leaf|leaves|leafy|vegetation|grass|grassy|'
                      r'lawn|shrubs?|bush|bushes|palms?)\b', re.I)
SKY_RE = re.compile(r'\b(sky|skies)\b', re.I)

# ---------------------------------------------------------------- data
pos = pd.read_csv(POINT_POSITIONS, dtype={'code': str}).set_index('code')
P = pd.read_csv(OUT / 'scene_features_pano.csv', dtype={'point': str}).set_index('point')


def rows_of(fmt, f):
    """Valid rows at the mapped points, the rule of basis.long: no error and a model name."""
    out = []
    for k, run in enumerate(basis.RUNS, 1):
        with open(ROOT / f'data/runs/results_{fmt}{run}/{f}/all_images_panas.csv', encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                if r['source_image'] not in basis.POINT_SET or r.get('error') or not r.get('model'):
                    continue
                rec = dict(point=r['source_image'], direction=r.get('direction') or '', run=k,
                           text=(r.get('reasoning') or '') + ' ' + (r.get('brief_description') or ''))
                for c in ITEMS:
                    rec[c] = float(r[c]) if r.get(c) else np.nan
                rec['PA'] = float(r['positive_affect_score']) if r.get('positive_affect_score') else np.nan
                rec['NA'] = float(r['negative_affect_score']) if r.get('negative_affect_score') else np.nan
                out.append(rec)
    return pd.DataFrame(out)


raw = {f: rows_of('pano', f) for f in MODELS}
pts = sorted(set.intersection(*[set(d.point) for d in raw.values()]))
assert len(pts) == 223 and set(pts) <= set(P.index) and all(set(d.point) == set(pts) for d in raw.values())
item_sum_err = max(max(float((d[PA_ITEMS].sum(1) - d.PA).abs().max()), float((d[NA_ITEMS].sum(1) - d.NA).abs().max()))
                   for d in raw.values())
n_nan = sum(int(d[ITEMS + ['PA', 'NA']].isna().sum().sum()) for d in raw.values())
pm = {f: d.groupby('point')[ITEMS + ['PA', 'NA']].mean().loc[pts] for f, d in raw.items()}
for f in MODELS:  # same numbers as the chapter's basis
    b = basis.point_means('pano', f).loc[pts]
    assert np.allclose(b.PA, pm[f].PA, atol=1e-12) and np.allclose(b.NA, pm[f].NA, atol=1e-12)

area = pos.loc[pts, 'area']
O = (area == 'Yaakov garden').to_numpy(float)
F = np.column_stack([P.loc[pts, c].to_numpy() / UNIT[c] for c in FEATS])
one = np.ones(len(pts))
D = np.column_stack([(area == a).to_numpy(float) for a in AREAS])
X0 = np.column_stack([one, O])
X1 = np.column_stack([one, O, F])
XS1 = np.column_stack([one, O, np.delete(F, FEATS.index('ceiling'), 1)])
XS2 = np.column_stack([D, F])
T1 = ['const', 'outdoors'] + FEATS
TS1 = ['const', 'outdoors'] + [c for c in FEATS if c != 'ceiling']
TS2 = AREAS + FEATS

# outcomes: per model PA, NA; then items; then disagreement
cols, Y = [], []
for f, nm in MODELS.items():
    for s in ('PA', 'NA'):
        cols.append(('score', nm, s)); Y.append(pm[f][s].to_numpy())
for f, nm in MODELS.items():
    for it in ITEMS:
        cols.append(('item', nm, it)); Y.append(pm[f][it].to_numpy())
for s in ('PA', 'NA'):
    Z = np.column_stack([(pm[f][s] - pm[f][s].mean()) / pm[f][s].std(ddof=1) for f in MODELS])
    cols.append(('disagree', 'all', s)); Y.append(Z.std(1, ddof=1))
Y = np.column_stack(Y)
ci = {c: j for j, c in enumerate(cols)}


# ---------------------------------------------------------------- blocks and resamples
def blocks(kmap):
    lab = pd.Series(index=pts, dtype=object)
    for a, k in kmap.items():
        idx = [p for p in pts if area[p] == a]
        km = KMeans(n_clusters=k, random_state=0, n_init=50).fit(pos.loc[idx, ['x', 'y']].to_numpy())
        lab[idx] = [f'{a}|{l}' for l in km.labels_]
    return lab


def resamples(lab, seed):
    rng = np.random.default_rng(seed)
    pi = {p: i for i, p in enumerate(pts)}
    by_area = [[np.array([pi[p] for p in lab.index[lab == b]]) for b in sorted(lab[area == a].unique())] for a in AREAS]
    out = []
    for _ in range(B):
        sel = []
        for bl in by_area:
            sel += [bl[j] for j in rng.integers(0, len(bl), len(bl))]
        out.append(np.concatenate(sel))
    return out


lab6, lab12 = blocks(K6), blocks(K12)
R6, R12 = resamples(lab6, SEED), resamples(lab12, SEED)
pd.DataFrame({'point': pts, 'area': area.to_numpy(), 'block6': lab6.to_numpy(), 'block12': lab12.to_numpy()}).to_csv(
    OUT / 'scene_blocks.csv', index=False)
np.savez_compressed(OUT / 'scene_resamples.npz', **{f'r6_{i}': r for i, r in enumerate(R6)},
                    **{f'r12_{i}': r for i, r in enumerate(R12)})


def solve(X, Yb):
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    return np.linalg.lstsq(X, Yb, rcond=None)[0]


def boot(X, R, extra=None):
    """B x p x K coefficients (NaN where skipped) and the skipped count."""
    out = np.full((len(R), X.shape[1], Y.shape[1]), np.nan); skipped = 0
    for b, idx in enumerate(R):
        beta = solve(X[idx], Y[idx])
        if beta is None:
            skipped += 1; continue
        out[b] = beta
    return out, skipped


def delta(idx):
    o = O[idx] == 1
    return F[idx][o].mean(0) - F[idx][~o].mean(0)


bt0, sk0 = boot(X0, R6)
bt1, sk1 = boot(X1, R6)
btS1, skS1 = boot(XS1, R6)
btS2, skS2 = boot(XS2, R6)
bt12, sk12 = boot(X1, R12)
dl = np.array([delta(idx) for idx in R6])                                      # B x 5
gel_bt = bt1[:, 2:, :] * dl[:, :, None]                                       # B x 5 x K


def ols(X, y):
    r = sm.OLS(y, X).fit()
    return r.params, r.rsquared


def lohi(a):
    return np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5)


# ---------------------------------------------------------------- point estimates + CIs
est = []
d0 = F[O == 1].mean(0) - F[O == 0].mean(0)
gel_identity = 0.0
for c, j in ci.items():
    b0, r20 = ols(X0, Y[:, j]); b1, r21 = ols(X1, Y[:, j])
    bs1, _ = ols(XS1, Y[:, j]); bs2, _ = ols(XS2, Y[:, j])
    parts = b1[2:] * d0
    gel_identity = max(gel_identity, abs((b0[1] - b1[1]) - parts.sum()))
    rec = lambda model, term, e, a: est.append(dict(kind=c[0], model=c[1], outcome=c[2], fit=model, term=term, est=e,
                                                    lo=lohi(a)[0], hi=lohi(a)[1]))
    rec('M0', 'gap', b0[1], bt0[:, 1, j])
    for t, name in enumerate(T1[1:], 1):
        rec('M1', name, b1[t], bt1[:, t, j])
    for k, name in enumerate(FEATS):
        rec('gelbach', name, parts[k], gel_bt[:, k, j])
    rec('gelbach', 'explained', parts.sum(), gel_bt[:, :, j].sum(1))
    for t, name in enumerate(TS1[1:], 1):
        rec('S1', name, bs1[t], btS1[:, t, j])
    for t, name in enumerate(TS2):
        if name in FEATS:
            rec('S2', name, bs2[t], btS2[:, t, j])
    for t, name in enumerate(T1[1:], 1):
        rec('S3', name, b1[t], bt12[:, t, j])
    est.append(dict(kind=c[0], model=c[1], outcome=c[2], fit='R2', term='M0', est=r20, lo=np.nan, hi=np.nan))
    est.append(dict(kind=c[0], model=c[1], outcome=c[2], fit='R2', term='M1', est=r21, lo=np.nan, hi=np.nan))
E = pd.DataFrame(est)
E.to_csv(OUT / 'scene_estimates.csv', index=False, float_format='%.6f')
assert gel_identity < 1e-10, gel_identity


def summary(q):
    """median (min-max) over models and n of 8 with CI clear of zero on the median's side."""
    q = q.set_index('model').loc[NAMES]
    med = float(np.median(q.est)); side = np.sign(med)
    n = int(((q.lo > 0) & (side > 0)).sum() + ((q.hi < 0) & (side < 0)).sum())
    return med, float(q.est.min()), float(q.est.max()), n


def cell(q, nd=2, sign=True):
    med, lo, hi, n = summary(q)
    f = f'{{:{"+" if sign else ""}.{nd}f}}'
    return f'{f.format(med)} ({f.format(lo)} to {f.format(hi)}), {n}/8'


def S(fit, term, outcome, kind='score'):
    return E[(E.kind == kind) & (E.fit == fit) & (E.term == term) & (E.outcome == outcome)]


# ---------------------------------------------------------------- Q7 single photos (view level)
V = pd.read_csv(OUT / 'scene_features_views.csv', dtype={'point': str})
V = V[V.point.isin(pts)].sort_values(['point', 'direction']).reset_index(drop=True)
assert len(V) == 223 * 8
vy = []
for f in MODELS:
    vm = basis.long('v2', f).groupby(['point', 'direction'])[['PA', 'NA']].mean()
    vm = vm.loc[list(zip(V.point, V.direction))]
    assert len(vm) == len(V) and not vm.isna().any().any()
    vy += [vm.PA.to_numpy(), vm.NA.to_numpy()]
VY = np.column_stack(vy)
vcols = [(nm, s) for nm in NAMES for s in ('PA', 'NA')]
VO = (pos.loc[V.point, 'area'].to_numpy() == 'Yaakov garden').astype(float)
VX = np.column_stack([np.ones(len(V)), VO] + [V[c].to_numpy() / UNIT[c] for c in FEATS])
vrows = {i: np.flatnonzero(V.point.to_numpy() == p) for i, p in enumerate(pts)}
vbt = np.full((B, VX.shape[1], VY.shape[1]), np.nan); vsk = 0
for b, idx in enumerate(R6):
    rr = np.concatenate([vrows[i] for i in idx])
    beta = None if np.linalg.matrix_rank(VX[rr]) < VX.shape[1] else np.linalg.lstsq(VX[rr], VY[rr], rcond=None)[0]
    if beta is None:
        vsk += 1; continue
    vbt[b] = beta
vest = []
for j, (nm, s) in enumerate(vcols):
    bv, r2v = ols(VX, VY[:, j])
    for t, name in enumerate(T1[1:], 1):
        lo, hi = lohi(vbt[:, t, j])
        vest.append(dict(model=nm, outcome=s, term=name, est=bv[t], lo=lo, hi=hi))
    vest.append(dict(model=nm, outcome=s, term='R2', est=r2v, lo=np.nan, hi=np.nan))
VE = pd.DataFrame(vest)
VE.to_csv(OUT / 'scene_views.csv', index=False, float_format='%.6f')

# ---------------------------------------------------------------- Q9 words
allrows = pd.concat([d.assign(model=MODELS[f]) for f, d in raw.items()], ignore_index=True)
allrows['green_hit'] = allrows.text.apply(lambda t: bool(GREEN_RE.search(t)))
allrows['sky_hit'] = allrows.text.apply(lambda t: bool(SKY_RE.search(t)))
W = allrows.groupby('point').agg(n=('text', 'size'), green=('green_hit', 'mean'), sky=('sky_hit', 'mean')).loc[pts]
W['greenery'] = P.loc[pts, 'greenery'].to_numpy(); W['sky_share'] = P.loc[pts, 'sky'].to_numpy()
W.to_csv(OUT / 'scene_words.csv', float_format='%.6f')
rho_g = spearmanr(W.green, W.greenery); rho_s = spearmanr(W.sky, W.sky_share)
q75 = W.greenery.quantile(.75)
zero, top = W[W.greenery == 0], W[W.greenery >= q75]
hits = allrows[allrows.green_hit].reset_index(drop=True)
samp = hits.sample(40, random_state=SEED)
ctx = []
for r in samp.itertuples():
    m = GREEN_RE.search(r.text); a, z = max(0, m.start() - 70), min(len(r.text), m.end() + 70)
    ctx.append(dict(point=r.point, model=r.model, run=r.run, word=m.group(0),
                    context=r.text[a:z].replace('\n', ' '), refers_to_vegetation='', negated_or_absent=''))
pd.DataFrame(ctx).to_csv(OUT / 'words_check_sample.csv', index=False, encoding='utf-8')

# ---------------------------------------------------------------- report
def hand_check_line():
    """The 40 hits were judged by hand (words_check_judged.csv); the sample must be the same one."""
    jf = OUT / 'words_check_judged.csv'
    if not jf.exists():
        return '- Hand check of 40 random greenery hits: words_check_sample.csv (not judged yet).'
    j = pd.read_csv(jf, dtype={'point': str}).fillna('')
    s = pd.read_csv(OUT / 'words_check_sample.csv', dtype={'point': str})
    assert (j[['point', 'model', 'run', 'word']].astype(str).values == s[['point', 'model', 'run', 'word']].astype(str).values).all()
    yes = int((j.refers_to_vegetation == 'yes').sum()); ab = int((j.negated_or_absent == 'absent').sum())
    sc = int((j.negated_or_absent == 'scarce').sum())
    return (f'- Hand check of {len(j)} random greenery hits (words_check_judged.csv, read 2026-12-07): {yes} of {len(j)} refer '
            f'to vegetation (precision {yes / len(j):.0%}); {ab + sc} of them name it as missing ({ab}) or scarce ({sc}), so a '
            'mention is a reference to greenery, not always to its presence.')


L = ['# Scene features and attributed affect: results', '',
     f'Rules: RULES.md (sha256 {RULES_SHA[:12]}…, fixed before the numbers). Panorama ratings, 223 points, each model '
     'the mean of its 3 runs. Cell: median over the 8 models (lowest to highest model), then how many of 8 have a 95% '
     'CI clear of zero on the median\'s side. CI: spatial block bootstrap, 2,000 resamples.', '',
     f'Checks: item sums vs PA/NA max error {item_sum_err:.1e}; missing values {n_nan}; point scores equal basis.py; '
     f'Gelbach identity max error {gel_identity:.1e}; skipped resamples M0 {sk0}, M1 {sk1}, S1 {skS1}, S2 {skS2}, '
     f'S3 {sk12}, views {vsk}.', '',
     '## 1. Garden vs building in the panorama, and what goes with it (M0, M1)', '',
     '| Term | Unit | PA | NA |', '|---|---|---|---|',
     f'| Garden minus building, raw (M0) | PANAS points | {cell(S("M0", "gap", "PA"))} | {cell(S("M0", "gap", "NA"))} |',
     f'| Garden minus building, with features (M1) | PANAS points | {cell(S("M1", "outdoors", "PA"))} | {cell(S("M1", "outdoors", "NA"))} |']
for c in FEATS:
    L.append(f'| {c} | {UNIT_TXT[c]} | {cell(S("M1", c, "PA"))} | {cell(S("M1", c, "NA"))} |')
r2 = lambda t, s: E[(E.kind == 'score') & (E.fit == 'R2') & (E.term == t) & (E.outcome == s)].est
L.append(f'| R² | M0 / M1 | {np.median(r2("M0", "PA")):.2f} / {np.median(r2("M1", "PA")):.2f} | '
         f'{np.median(r2("M0", "NA")):.2f} / {np.median(r2("M1", "NA")):.2f} |')
L += ['', '## 2. Splitting the raw gap (Gelbach)', '',
      'Part of the raw gap that goes with each feature: beta(M1) x (garden mean - building mean of the feature). '
      'The parts and the remaining gap add up to the raw gap exactly.', '',
      '| Part | PA | NA |', '|---|---|---|']
for c in FEATS + ['explained']:
    L.append(f'| {c} | {cell(S("gelbach", c, "PA"))} | {cell(S("gelbach", c, "NA"))} |')
for s in ('PA',):
    g0 = S('M0', 'gap', s).set_index('model').est; ex = S('gelbach', 'explained', s).set_index('model').est
    L.append(f'\n{s}: share of the raw gap explained, per model: ' +
             ', '.join(f'{m} {ex[m] / g0[m]:.0%}' for m in NAMES) + f'; median {np.median(ex[NAMES] / g0[NAMES]):.0%}.')
L.append('\nNA: no share is given. The raw NA gap is about zero (see section 1), so a share of it means nothing '
         '(AMENDMENT_1.md). The NA parts above stay, in PANAS points.')
L += ['', '## 3. Sensitivities (n of 8 for each feature: M1 → S1 no ceiling, S2 area dummies, S3 blocks of ~12)', '',
      '| Feature | PA | NA |', '|---|---|---|']
for c in FEATS:
    row = []
    for s in ('PA', 'NA'):
        ns = [summary(S(fit, c, s))[3] if len(S(fit, c, s)) else None for fit in ('M1', 'S1', 'S2', 'S3')]
        sg = [np.sign(summary(S(fit, c, s))[0]) if len(S(fit, c, s)) else 0 for fit in ('M1', 'S1', 'S2', 'S3')]
        row.append(' → '.join('–' if n is None else f'{"+" if g > 0 else "−"}{n}' for n, g in zip(ns, sg)))
    L.append(f'| {c} | {row[0]} | {row[1]} |')
L += ['', '## 4. The 20 items (panorama; M0 gap and M1 greenery effect)', '',
      '| Item | Gap (M0) | Greenery per +10 pp (M1) |', '|---|---|---|']
items_tab = []
for it in ITEMS:
    g = S('M0', 'gap', it, 'item'); gr = S('M1', 'greenery', it, 'item')
    items_tab.append(dict(item=it, gap=summary(g)[0], green=summary(gr)[0]))
    L.append(f'| {it} | {cell(g)} | {cell(gr)} |')
IT = pd.DataFrame(items_tab).set_index('item')
IT.to_csv(OUT / 'scene_items.csv', float_format='%.6f')
L += ['', 'Largest median gap among PA items: ' + ', '.join(IT.loc[PA_ITEMS].gap.sort_values(ascending=False).index[:3]) +
      '. Largest median greenery effect among PA items: ' +
      ', '.join(IT.loc[PA_ITEMS].green.sort_values(ascending=False).index[:3]) + '.']
L += ['', '## 5. Single photos (view level, 1,784 views; M1 with each view\'s own features)', '',
      '| Term | Unit | PA | NA |', '|---|---|---|---|']
for c in ['outdoors'] + FEATS:
    unit = 'PANAS points' if c == 'outdoors' else UNIT_TXT[c]
    L.append(f'| {c} | {unit} | {cell(VE[(VE.term == c) & (VE.outcome == "PA")])} | {cell(VE[(VE.term == c) & (VE.outcome == "NA")])} |')
L.append(f'| R² | M1 | {VE[(VE.term == "R2") & (VE.outcome == "PA")].est.median():.2f} | '
         f'{VE[(VE.term == "R2") & (VE.outcome == "NA")].est.median():.2f} |')
L += ['', '## 6. Where the models disagree (SD over the 8 models of z-scored scores; one regression)', '',
      '| Term | Unit | PA disagreement | NA disagreement |', '|---|---|---|---|']
DE = E[E.kind == 'disagree']
DE.to_csv(OUT / 'scene_disagreement.csv', index=False, float_format='%.6f')
for c in ['outdoors'] + FEATS:
    unit = 'SD units' if c == 'outdoors' else UNIT_TXT[c]
    cells = []
    for s in ('PA', 'NA'):
        r = DE[(DE.fit == 'M1') & (DE.term == c) & (DE.outcome == s)].iloc[0]
        cells.append(f'{r.est:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})')
    L.append(f'| {c} | {unit} | {cells[0]} | {cells[1]} |')
dm = {s: float(Y[:, ci[("disagree", "all", s)]].mean()) for s in ('PA', 'NA')}
L.append(f'\nMean disagreement: PA {dm["PA"]:.3f}, NA {dm["NA"]:.3f} SD units.')
L += ['', '## 7. The models\' words (simple word count over 24 explanations per point)', '',
      f'- Explanations per point: {int(W.n.min())} to {int(W.n.max())}.',
      f'- Greenery words vs segmented greenery: Spearman rho {rho_g.statistic:.2f} (223 points). Mention rate: '
      f'{zero.green.mean():.0%} of explanations at the {len(zero)} points with no greenery, {top.green.mean():.0%} at the '
      f'{len(top)} points in the top quarter (greenery ≥ {q75:.1%} of view).',
      f'- Sky words vs segmented sky: Spearman rho {rho_s.statistic:.2f}.',
      hand_check_line()]
L += ['', '## 8. Expectations named before the numbers, and what came out (AMENDMENT_1.md)', '',
      'Panorama: M1 cell, then n of 8 in the checks S1 (no ceiling) → S2 (area dummies) → S3 (blocks of ~12). '
      'Single photos: the view-level M1 cell.', '',
      '| Expectation | Panorama (M1) | Panorama checks | Single photos |', '|---|---|---|---|']
for c, s, up in (('greenery', 'PA', True), ('sky', 'PA', True), ('sky', 'NA', False), ('brightness', 'NA', False)):
    seq = []
    for fit in ('S1', 'S2', 'S3'):
        med, _, _, n = summary(S(fit, c, s)); seq.append(f'{"+" if med > 0 else "−"}{n}')
    L.append(f'| {c} → {s} {"up" if up else "down"} | {cell(S("M1", c, s))} | {" → ".join(seq)} | '
             f'{cell(VE[(VE.term == c) & (VE.outcome == s)])} |')
(OUT / 'SCENE_RESULTS.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
