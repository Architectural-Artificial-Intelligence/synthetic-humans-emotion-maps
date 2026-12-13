"""Q1b - does a point feel different depending on which way you face?

Uses the single-photo format at the points on the plans (step 1, 2026-12-03): every point was rated in 8 views (4 level views
90 degrees apart, and the same 4 looking up), 3 runs each, by 8 models.
Directions are named relative to the camera, not the compass, so this says
"a point feels better facing one way", not which way that is on the plan.

Per model and score (PA, NA):
  direction effect  at each point, a one-way test of the 4 level views
                    (3 runs each): does the view matter more than run noise?
                    -> share of points with p < .05
  spread            best minus worst level view (points on the 10-50 scale)
  noise spread      the same spread expected from run noise alone
                    (mean range of 4 draws of run noise)
  up vs level       looking up minus looking level
Across models:
  same best view    share of model pairs that pick the same best level view
                    at a point (chance = 25%)
  5+ of 8           share of points where at least 5 of the 8 models pick the same view
                    (chance about 11% if the 4 views were equally likely)
  Fleiss' kappa     agreement on the best view beyond chance, where chance uses how often
                    each view is picked overall (Fleiss 1971); 95% CI from 2000 bootstraps of points
  profile r         correlation of the 4-view profile between model pairs

Ties (step 2, 2026-12-03): view means are rounded to 9 decimals first (float noise must not break a
tie). A model that ties for the best view at a point (PA 14, NA 31 of 1,784 model-points) gets one of
its tied views at random; same pick, 5+ of 8 and kappa are the means over 1,000 such draws. The draws
and the bootstrap use their own random generators, so the noise columns do not change.

Retest (step-2 review, 2026-12-04): how far does a model agree with itself? Per model, Cohen's kappa between the
best level view from one run and from the mean of its other two runs, averaged over the 3 choices of the single
run (tied views drawn at random, 200 draws, own generator). One run against a two-run mean, so it is a lower
bound for how stable a 3-run pick is; it puts the between-model kappa in context.

    python scripts/direction_effect.py
"""
from __future__ import annotations
import csv, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ1 as OUT, POINT_POSITIONS  # noqa: E402
from basis import POINT_SET  # noqa: E402  (the points on the plans)
MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
SCORES = {"PA": "positive_affect_score", "NA": "negative_affect_score"}
LEVEL = ["front", "right", "back", "left"]
TIE_DRAWS, BOOT = 1000, 2000
csv.field_size_limit(10**9)


def best_sets(q):
    """points x models x 4 views: True where the view ties for the model's highest mean at the point
    (means rounded to 9 decimals, so float noise does not break a tie). Only points every model rated."""
    models = [m for m in MODELS.values() if m in set(q.model)]
    pts = sorted(set.intersection(*(set(q[q.model == m].point) for m in models)))
    A = np.zeros((len(pts), len(models), 4), bool)
    for j, m in enumerate(models):
        g = np.round(q[q.model == m].set_index("point").loc[pts, LEVEL].to_numpy(float), 9)
        A[:, j, :] = g == g.max(1, keepdims=True)
    return pts, models, A


def draw(A, rng):
    """One pick per point and model: a random view among its tied best views (points x models, 0-3)."""
    return ((rng.random(A.shape) + 1e-12) * A).argmax(2)


def counts(P, k=4):
    return np.stack([(P == c).sum(1) for c in range(k)], 1)  # points x views: how many models pick each view


def fleiss(P, k=4):
    """Fleiss' kappa for points x raters picks. Returns kappa, observed agreement (= share of rater
    pairs that agree, the 'same pick'), expected agreement, and the share of picks per view."""
    n, m = P.shape
    c = counts(P, k)
    pbar = (((c ** 2).sum(1) - m) / (m * (m - 1))).mean()
    pj = c.sum(0) / (n * m)
    pe = (pj ** 2).sum()
    return (pbar - pe) / (1 - pe), pbar, pe, pj


def cohen(a, b, k=4):
    """Cohen's kappa between two vectors of picks (0..k-1)."""
    po = np.mean(a == b)
    pe = float((np.bincount(a, minlength=k) / len(a)) @ (np.bincount(b, minlength=k) / len(b)))
    return (po - pe) / (1 - pe)


def retest_kappa(d, s, pts, rng, draws=200):
    """Per model: kappa between the best level view of one run and of the mean of the other two runs (mean over the
    3 splits; ties drawn at random)."""
    out = {}
    lv = d[d.level]
    for m in MODELS.values():
        t = lv[lv.model == m].pivot_table(index="point", columns=["run", "view"], values=s, aggfunc="mean")
        R = np.stack([t[k][LEVEL].loc[pts].to_numpy(float) for k in (1, 2, 3)])  # runs x points x 4 views
        ks = []
        for k in range(3):
            one, rest = np.round(R[k], 9), np.round(R[[j for j in range(3) if j != k]].mean(0), 9)
            A1, A2 = one == one.max(1, keepdims=True), rest == rest.max(1, keepdims=True)
            ks.append(np.mean([cohen(draw(A1[:, None, :], rng)[:, 0], draw(A2[:, None, :], rng)[:, 0]) for _ in range(draws)]))
        out[m] = float(np.mean(ks))
    return out


def load():
    rows = []
    for m, short in MODELS.items():
        for k, run in enumerate(("", "_run2", "_run3"), 1):
            for r in csv.DictReader(open(ROOT / f"data/runs/results_v2{run}/{m}/all_images_panas.csv", encoding="utf-8-sig")):
                if r.get("error") or not r.get("model") or not r.get(SCORES["PA"]) or r["source_image"] not in POINT_SET: continue
                rows.append(dict(model=short, run=k, point=r["source_image"], view=r["direction"],
                                 PA=float(r[SCORES["PA"]]), NA=float(r[SCORES["NA"]])))
    return pd.DataFrame(rows)


def main():
    d = load()
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    outdoor = set(pos[pos.area == "Yaakov garden"].code)
    indoor = set(pos[pos.area != "Yaakov garden"].code)
    d["level"] = d.view.isin(LEVEL)
    rng = np.random.default_rng(0)
    per_point, summary = [], []
    for (m, s), _ in [((m, s), None) for m in MODELS.values() for s in SCORES]:
        t = d[(d.model == m)]
        lv = t[t.level]
        pvals, spreads, noise = [], [], []
        for p, g in lv.groupby("point"):
            groups = [g[g.view == v][s].to_numpy() for v in LEVEL]
            if any(len(x) < 2 for x in groups): continue
            means = np.array([x.mean() for x in groups])
            spread = means.max() - means.min()
            # run noise: SD of runs around each view's mean, pooled
            sd = np.sqrt(np.mean([x.var(ddof=1) for x in groups]))
            n_runs = np.mean([len(x) for x in groups])
            sim = rng.normal(0, sd / np.sqrt(n_runs), (500, 4))
            noise_spread = float(np.mean(sim.max(1) - sim.min(1)))
            if np.allclose([x.var() for x in groups], 0):
                pv = 0.0 if spread > 0 else 1.0
            else:
                pv = stats.f_oneway(*groups).pvalue
            pvals.append(pv); spreads.append(spread); noise.append(noise_spread)
            mr = np.round(means, 9)  # step 2: equal means tie exactly (float noise broke ties); a tie takes the first view here,
            # and the agreement statistics below draw among the tied views instead
            per_point.append(dict(model=m, score=s, point=p, outdoors=p in outdoor, spread=spread,
                                  noise_spread=noise_spread, p=pv, best=LEVEL[int(np.argmax(mr))],
                                  worst=LEVEL[int(np.argmin(mr))], best_tied=int((mr == mr.max()).sum()),
                                  **{v: means[i] for i, v in enumerate(LEVEL)}))
        pvals, spreads, noise = map(np.array, (pvals, spreads, noise))
        up = t[~t.level].groupby("point")[s].mean(); lev = lv.groupby("point")[s].mean()
        diff = (up - lev).dropna()
        summary.append(dict(model=m, score=s, points=len(pvals), pct_direction_matters=100 * np.mean(pvals < .05),
                            spread_median=np.median(spreads), spread_p90=np.percentile(spreads, 90),
                            noise_spread_median=np.median(noise), up_minus_level=diff.mean(),
                            pct_up_higher=100 * np.mean(diff > 0)))
    pp = pd.DataFrame(per_point); sm = pd.DataFrame(summary)
    pp.to_csv(OUT / "direction_per_point.csv", index=False); sm.to_csv(OUT / "direction_summary.csv", index=False)

    lines = ["Single-photo format, 4 level views per point, 3 runs each.",
             "direction matters = % of points where the view matters more than run noise (p < .05).",
             "spread = best minus worst view (PA/NA run 10-50). noise = spread expected from run noise alone.", ""]
    for _, r in sm.iterrows():
        lines.append(f"{r.model:14s} {r.score}  direction matters {r.pct_direction_matters:4.0f}%  spread median {r.spread_median:4.1f}"
                     f" (top 10% > {r.spread_p90:4.1f})  noise {r.noise_spread_median:4.1f}  up-level {r.up_minus_level:+5.1f}"
                     f" (up higher at {r.pct_up_higher:3.0f}%)")
    # agreement across models on which view is best
    # the view with the HIGHEST mean score: most positive for PA, most negative for NA
    # (fixed 2026-12-03 in the verification: NA used "worst", the lowest NA = the least negative view)
    # step 2 (2026-12-03): tied best views are drawn at random (1,000 draws), and Fleiss' kappa is added
    from scipy.stats import binom
    lines += ["", "Do models agree on the best view at a point? (level views; chance = 25% same best)"]
    rng_tie, rng_boot = np.random.default_rng(11), np.random.default_rng(12)  # own generators: the noise columns stay as they were
    rng_rt = np.random.default_rng(13)  # step-2 review: the retest kappa's tie draws
    agree_rows = []
    for s in SCORES:
        q = pp[pp.score == s]
        prof = {m: g.set_index("point")[LEVEL] for m, g in q.groupby("model")}
        rs = []
        for a, b in combinations(sorted(prof), 2):
            P = prof[a].index.intersection(prof[b].index)
            A, B = prof[a].loc[P].to_numpy(), prof[b].loc[P].to_numpy()
            rr = [np.corrcoef(x, y)[0, 1] for x, y in zip(A, B) if x.std() > 0 and y.std() > 0]
            rs.append(np.mean(rr))
        pts, models, A = best_sets(q)
        parts = {"all": np.arange(len(pts)), "garden": np.array([i for i, p in enumerate(pts) if p in outdoor]),
                 "building": np.array([i for i, p in enumerate(pts) if p in indoor])}
        acc = {k: [] for k in parts}
        for _ in range(TIE_DRAWS):
            P = draw(A, rng_tie)
            for k, ix in parts.items():
                kap, pbar, pe, pj = fleiss(P[ix])
                acc[k].append([kap, pbar, pe, (counts(P[ix]).max(1) >= 5).mean(), *pj])
        n = len(pts)
        boot = [fleiss(draw(A[ix], rng_boot))[0] for ix in (rng_boot.integers(0, n, n) for _ in range(BOOT))]
        rt = retest_kappa(d, s, pts, rng_rt)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        for k, ix in parts.items():
            v = np.array(acc[k]); kap, pbar, pe, five = v[:, :4].mean(0); pj = v[:, 4:].mean(0)
            agree_rows.append(dict(score=s, part=k, n_points=len(ix), same_pick_pct=100 * pbar, five_of_8_pct=100 * five,
                                   kappa=kap, kappa_lo=lo if k == "all" else np.nan, kappa_hi=hi if k == "all" else np.nan,
                                   kappa_min_over_draws=v[:, 0].min(), kappa_max_over_draws=v[:, 0].max(),
                                   expected_agreement_pct=100 * pe,
                                   chance_5of8_equal_views_pct=100 * 4 * binom.sf(4, 8, 0.25),
                                   chance_5of8_observed_shares_pct=100 * sum(binom.sf(4, 8, x) for x in pj),
                                   **{f"share_{LEVEL[i]}": pj[i] for i in range(4)},
                                   tied_model_points=int((A[ix].sum(2) > 1).sum()), tie_draws=TIE_DRAWS, boot=BOOT if k == "all" else 0,
                                   profile_r=np.mean(rs) if k == "all" else np.nan,
                                   retest_kappa_mean=np.mean(list(rt.values())) if k == "all" else np.nan,
                                   retest_kappa_min=min(rt.values()) if k == "all" else np.nan,
                                   retest_kappa_max=max(rt.values()) if k == "all" else np.nan))
        r = {row["part"]: row for row in agree_rows if row["score"] == s}
        what = "most positive" if s == "PA" else "most negative"
        lines.append(f"  {s}: {what} view - same pick in {r['all']['same_pick_pct']:.0f}% of model pairs (chance 25%);"
                     f" 5+ of 8 models pick the same view at {r['all']['five_of_8_pct']:.0f}% of points;"
                     f" mean profile r between models {np.mean(rs):.2f}")
        lines.append(f"      Fleiss' kappa {r['all']['kappa']:.2f} [95% CI {lo:.2f}-{hi:.2f}] (expected agreement "
                     f"{r['all']['expected_agreement_pct']:.1f}%); chance of 5+ of 8: {r['all']['chance_5of8_equal_views_pct']:.1f}% "
                     f"if the views were equally likely, {r['all']['chance_5of8_observed_shares_pct']:.1f}% with the observed shares; "
                     f"tied best views: {r['all']['tied_model_points']} model-points (mean of {TIE_DRAWS} random tie-breaks)")
        lines.append("      within-model retest kappa (best view of 1 run vs the mean of the other 2): "
                     + ", ".join(f"{m} {v:.2f}" for m, v in rt.items()) + f" | mean {np.mean(list(rt.values())):.2f}")
        for part, k in (("outdoors", "garden"), ("indoors", "building")):
            lines.append(f"      {part}: same pick {r[k]['same_pick_pct']:.0f}% of pairs ({r[k]['n_points']} points); "
                         f"5+ of 8 at {r[k]['five_of_8_pct']:.0f}% of points; kappa {r[k]['kappa']:.2f}")
    ag = pd.DataFrame(agree_rows)
    ag.to_csv(OUT / "direction_agreement.csv", index=False, float_format="%.6f")
    txt = "\n".join(lines); (OUT / "direction_summary.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
