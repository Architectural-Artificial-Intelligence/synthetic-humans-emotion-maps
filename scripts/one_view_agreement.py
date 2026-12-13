"""RQ4, step 2 (2026-12-03): model agreement with ONE single photo per point, the like-for-like comparison.

A single-photo point score averages 8 views x 3 runs = 24 requests; an 8-views or panorama score averages 3 (one
request per run). Here each of the 8 views is taken on its own (its 3-run mean: 3 requests per point, like the
other formats). Agreement among the 8 models over the 223 points is computed for each view, then averaged over
the 8 views:
  W          Kendall's W with tie correction (means rounded to 9 decimals first, as in agreement_by_area.py)
  rho        mean Spearman correlation over the 28 model pairs (= (8W - 1)/7 up to ties)
  ICC(C,1)   consistency; ICC(A,1) absolute agreement (two-way, single rater; rq2_agreement.icc)
95% CIs for the means over views: 2000 bootstraps of points (the same resampled points for all 8 views).
Points resampled one by one: neighbouring points are not independent, so these CIs are somewhat too narrow
(as for the other RQ4 CIs).
W and rho are also given per area, so the area table can be read like for like.

Peer-review additions (F17/F18, 2026-12-04), written to one_view_vs_formats.csv / .txt (the files above are unchanged):
  rho for the 4 level views and the 4 up views apart, next to 8 views, the panorama and the mean of 8 single photos
  paired bootstrap of the rho differences (2000 resamples of points, the same resample for every view and format;
  ranks recomputed in each resample): one view - 8 views, level - 8 views, up - 8 views, and the same against the panorama
  between-point SD of each input (mean over models): agreement on ranks depends on how far the points spread
  relative to the noise, so like for like in ratings is not like for like in what is measured
  eta2: the share of the between-point variance that lies between garden and building (mean over models)

    python scripts/one_view_agreement.py -> output/results/rq4_agreement/one_view_agreement.csv / .txt
                                            + one_view_vs_formats.csv / .txt
"""
from __future__ import annotations
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ4, POINT_POSITIONS  # noqa: E402
from basis import view_means, point_means  # noqa: E402
from map_coherence import MODELS, AREAS  # noqa: E402
from agreement_by_area import kendall_w  # noqa: E402
from rq2_agreement import icc  # noqa: E402

DIRS = ["front", "right", "back", "left", "front-up", "right-up", "back-up", "left-up"]
SCORES = ("PA", "NA")
BOOT = 2000


def pair_rhos(X):
    Xr = np.round(X, 9)
    return np.array([spearmanr(Xr[:, a], Xr[:, b])[0] for a, b in itertools.combinations(range(X.shape[1]), 2)])


def main():
    vm = {short: view_means("v2", m) for m, short in MODELS.items()}
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).set_index("code")
    rows, lines = [], []
    rng = np.random.default_rng(41)
    for s in SCORES:
        V = {}
        for dr in DIRS:
            t = pd.concat({m: vm[m][s].xs(dr, level="direction") for m in vm}, axis=1).dropna()
            V[dr] = t
        pts = sorted(set.intersection(*(set(t.index) for t in V.values())) & set(pos.index))
        M = {dr: V[dr].loc[pts].to_numpy() for dr in DIRS}  # points x models, the same point order in every view
        per = []
        for dr in DIRS:
            X = M[dr]
            w = kendall_w(X); i2, i3 = icc(X); pr = pair_rhos(X)
            per.append(dict(score=s, part="all", view=dr, n=len(pts), W=w, rho=pr.mean(), icc_c1=i3, icc_a1=i2,
                            pair_rho_min=pr.min(), pair_rho_max=pr.max(), _pairs=pr))
        mean_pairs = np.mean([r["_pairs"] for r in per], axis=0)  # each pair's rho, averaged over the 8 views
        bs = []
        n = len(pts)
        for _ in range(BOOT):
            ix = rng.integers(0, n, n)
            vals = [(kendall_w(M[dr][ix]), *icc(M[dr][ix])) for dr in DIRS]
            bs.append(np.mean(vals, axis=0))  # mean over views of W, ICC(A,1), ICC(C,1)
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        mean = dict(score=s, part="all", view="mean over the 8 views", n=n,
                    W=np.mean([r["W"] for r in per]), W_lo=lo[0], W_hi=hi[0],
                    rho=np.mean([r["rho"] for r in per]),
                    icc_c1=np.mean([r["icc_c1"] for r in per]), icc_c1_lo=lo[2], icc_c1_hi=hi[2],
                    icc_a1=np.mean([r["icc_a1"] for r in per]), icc_a1_lo=lo[1], icc_a1_hi=hi[1],
                    pair_rho_min=mean_pairs.min(), pair_rho_max=mean_pairs.max(),
                    W_view_min=min(r["W"] for r in per), W_view_max=max(r["W"] for r in per),
                    rho_view_min=min(r["rho"] for r in per), rho_view_max=max(r["rho"] for r in per))
        rows.append(mean)
        rows += [{k: v for k, v in r.items() if k != "_pairs"} for r in per]
        lines += [f"== {s}: one single photo per point (3-run mean of one view; {n} points)",
                  f"   mean over the 8 views: W {mean['W']:.3f} [{mean['W_lo']:.3f}-{mean['W_hi']:.3f}] (views {mean['W_view_min']:.3f}-{mean['W_view_max']:.3f})"
                  f" | rho {mean['rho']:.3f} (views {mean['rho_view_min']:.3f}-{mean['rho_view_max']:.3f}; (8W-1)/7 = {(8 * mean['W'] - 1) / 7:.3f})"
                  f" | ICC(C,1) {mean['icc_c1']:.3f} [{mean['icc_c1_lo']:.3f}-{mean['icc_c1_hi']:.3f}]"
                  f" | ICC(A,1) {mean['icc_a1']:.3f} [{mean['icc_a1_lo']:.3f}-{mean['icc_a1_hi']:.3f}]"
                  f" | pairs (rho averaged over views) {mean['pair_rho_min']:.2f}-{mean['pair_rho_max']:.2f}"]
        for r in per:
            lines.append(f"   {r['view']:9s} W {r['W']:.3f}  rho {r['rho']:.3f}  ICC(C,1) {r['icc_c1']:.3f}  ICC(A,1) {r['icc_a1']:.3f}")
        # per area: W per view, mean over views
        for a in AREAS:
            sel = np.array([pos.loc[p, "area"] == a for p in pts])
            ws = [kendall_w(M[dr][sel]) for dr in DIRS]
            rh = [pair_rhos(M[dr][sel]).mean() for dr in DIRS]
            rows.append(dict(score=s, part=a, view="mean over the 8 views", n=int(sel.sum()), W=np.mean(ws), rho=np.mean(rh),
                             W_view_min=min(ws), W_view_max=max(ws), rho_view_min=min(rh), rho_view_max=max(rh)))
            lines.append(f"   area {a:25s} n={int(sel.sum()):3d}  W {np.mean(ws):.3f} (views {min(ws):.3f}-{max(ws):.3f})"
                         f"  rho {np.mean(rh):.3f} (views {min(rh):.3f}-{max(rh):.3f})")
        lines.append("")
    pd.DataFrame(rows).to_csv(RQ4 / "one_view_agreement.csv", index=False, float_format="%.6f")
    txt = "\n".join(lines); (RQ4 / "one_view_agreement.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)
    vs_formats(vm, pos)


LEVEL = DIRS[:4]
UP = DIRS[4:]


def rho_bar(X):
    """Mean Spearman rho over the model pairs: Pearson r of the average ranks (values rounded to 9 decimals first)."""
    R = rankdata(np.round(X, 9), axis=0)
    C = np.corrcoef(R.T)
    return C[np.triu_indices(X.shape[1], 1)].mean()


def vs_formats(vm, pos):
    """Peer-review additions F17/F18: one view against the whole-scene formats, with paired bootstrap CIs."""
    LAB = {"spot8": "8 views", "pano": "panorama", "v2": "mean of 8 single photos"}
    pm = {f: {short: point_means(f, m) for m, short in MODELS.items()} for f in LAB}
    rng = np.random.default_rng(43)
    rows, lines = [], []
    keys = {"one view": DIRS, "level views": LEVEL, "up views": UP, "8 views": ["8 views"], "panorama": ["panorama"],
            "mean of 8 single photos": ["mean of 8 single photos"]}
    contrasts = [("one view", "8 views"), ("level views", "8 views"), ("up views", "8 views"),
                 ("one view", "panorama"), ("level views", "panorama"), ("up views", "panorama")]
    for s in SCORES:
        V = {dr: pd.concat({m: vm[m][s].xs(dr, level="direction") for m in vm}, axis=1).dropna() for dr in DIRS}
        F = {LAB[f]: pd.concat({m: pm[f][m][s] for m in vm}, axis=1).dropna() for f in LAB}
        pts = sorted(set.intersection(*(set(t.index) for t in list(V.values()) + list(F.values()))) & set(pos.index))
        M = {**{dr: V[dr].loc[pts].to_numpy() for dr in DIRS}, **{k: t.loc[pts].to_numpy() for k, t in F.items()}}
        garden = np.array([pos.loc[p, "area"] == "Yaakov garden" for p in pts])

        def est_of(r):
            return {k: np.mean([r[v] for v in ks]) for k, ks in keys.items() if all(v in r for v in ks)}

        def sd(ks):  # between-point SD, mean over models (and over the views in ks)
            return np.mean([M[k].std(0, ddof=1).mean() for k in ks])

        def eta2(ks):  # share of the between-point variance between garden and building, mean over models (and views)
            out = []
            for k in ks:
                X = M[k]
                ssb = garden.sum() * (X[garden].mean(0) - X.mean(0)) ** 2 + (~garden).sum() * (X[~garden].mean(0) - X.mean(0)) ** 2
                out.append((ssb / ((X - X.mean(0)) ** 2).sum(0)).mean())
            return np.mean(out)

        est = est_of({k: rho_bar(X) for k, X in M.items()})
        for k, ks in keys.items():
            rows.append(dict(score=s, kind="input", name=k, n=len(pts), estimate=est[k], sd_between=sd(ks), eta2_garden=eta2(ks)))
        boot = {c: [] for c in contrasts}
        n = len(pts)
        for _ in range(BOOT):
            ix = rng.integers(0, n, n)  # one resample of points for every view and format
            e = est_of({k: rho_bar(X[ix]) for k, X in M.items() if k != "mean of 8 single photos"})
            for a, b in contrasts:
                boot[(a, b)].append(e[a] - e[b])
        lines.append(f"== {s}: rho (mean Spearman over the 28 model pairs), {n} points")
        lines.append("   " + " | ".join(f"{k} {est[k]:.3f}" for k in keys))
        lines.append("   between-point SD (mean over models): " + " | ".join(f"{k} {sd(ks):.2f}" for k, ks in keys.items()))
        lines.append("   garden-building share of the between-point variance (eta2): "
                     + " | ".join(f"{k} {eta2(ks):.3f}" for k, ks in keys.items()))
        lines.append("   differences in rho, paired bootstrap 95% CI:")
        for a, b in contrasts:
            lo, hi = np.percentile(boot[(a, b)], [2.5, 97.5])
            rows.append(dict(score=s, kind="difference", name=f"{a} - {b}", n=n, estimate=est[a] - est[b], lo=lo, hi=hi))
            lines.append(f"     {a + ' - ' + b:24s} {est[a] - est[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append("")
    pd.DataFrame(rows).to_csv(RQ4 / "one_view_vs_formats.csv", index=False, float_format="%.6f")
    txt = "\n".join(lines); (RQ4 / "one_view_vs_formats.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
