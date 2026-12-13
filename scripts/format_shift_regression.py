"""RQ2, step 2 (2026-12-03): why does the format move some points more than others?

The question is asked of the first step of the split, the same 8 images rated together (8 views, one request)
instead of one at a time (single photos, 8 requests), and then of the second step, panorama instead of 8 views.

Outcome    the 8-model mean of the 8-views score at each point (3-run means). The single-photo mean of the
           same 8 images is a covariate. This is the ANCOVA form: the factor coefficients are those of the shift
           at an equal single-photo level, without the regression-to-the-mean artefacts of a difference score
           (Vickers and Altman 2001).
Factors    view heterogeneity  the best minus the mean of the 4 level views, taken from the 8-model mean
                               profile of single photos (for NA the best = the most negative view).
                               Averaging each model's own maximum instead would let run noise inflate it.
           openness            the share of open classes (sky, floor, road, grass, sidewalk, earth, field,
                               path, sand, land, dirt track) against open plus enclosing classes (wall,
                               building, ceiling) in the existing scene segmentation of each photo
                               (rq4_agreement/rq3_segmentation.csv, ADE20K classes; rq3_segment.py is not rerun),
                               mean of the 4 level views. Openness is not taken from the models' own words:
                               those explain the rating itself, so the measure would be circular.
           space type          the plan area (garden = reference; 4 building areas). No per-point space-type
                               coding exists, so areas that mix foyer, circulation and hall stay as they are.
           Heterogeneity and openness are scaled per SD over the 223 points: coefficients are PANAS points per SD.
Models     M0 covariate only; M1 + area; M2 + heterogeneity + openness; M3 all. Area enters every model with
           the factors, so openness is a slope within areas (the garden is far more open than the building).
           M4 = M3 + heterogeneity x building. M4 is EXPLORATORY: it was added after the tercile table suggested
           that heterogeneity acts differently in the garden and the building (step-2 review, 2026-12-04).
Inference  neighbouring points are not independent (Moran's I), so ordinary SEs are too small. 95% CIs come from
           a block bootstrap (2000 draws): blocks = area x plan quadrant (split at the area's median x and y),
           resampled with replacement within each area. Moran's I of the M3 residuals (the weights of
           map_coherence.py) shows how much spatial dependence is left.
           Step-2 review (2026-12-04): with only 4 blocks per area that bootstrap is too optimistic (and its
           draws sit below the estimate), so two few-cluster methods over the same 20 blocks are added:
           cr2_lo/cr2_hi = CR2 cluster-robust CI with Bell-McCaffrey degrees of freedom (Bell and McCaffrey 2002;
           Imbens and Kolesar 2016), and wild_p = wild cluster bootstrap-t p-value (null imposed, Rademacher
           weights per block, CR1 standard errors, 9,999 draws; Cameron, Gelbach and Miller 2008). Both lean
           cautious when a term varies in few blocks. 'verdict' = clear when all three agree that the term
           differs from 0, not clear when none does, and 'depends on the method' otherwise. The M4 slopes are
           tested in the same model written with one heterogeneity slope per setting.
Per model  M3 refitted with each model's own 8-views and single-photo scores (the same heterogeneity and
           openness); how many of the 8 models share the sign of each factor.
Second     the panorama score on the 8-views score (the second step), with the same factors.
Supplement the shift (8 views - single photos, 8-model mean) by garden or building x heterogeneity tercile.

    python scripts/format_shift_regression.py
      -> output/results/rq2_format/format_shift_regression.csv   (coefficients, CIs, R2 per model and score)
         output/results/rq2_format/format_shift_regression_permodel.csv
         output/results/rq2_format/format_shift_by_tercile.csv
         output/results/rq2_format/point_factors.csv            (per point: area, block, factors, 8-model means)
         output/results/rq2_format/format_shift_regression.txt  (printed summary)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ2, RQ4, POINT_POSITIONS  # noqa: E402
from basis import point_means, view_means  # noqa: E402
from map_coherence import MODELS, AREAS, weights, moran_test  # noqa: E402

LEVEL = ["front", "right", "back", "left"]
OPEN = ["sky", "floor", "road", "grass", "sidewalk", "earth", "field", "path", "sand", "land", "dirt track"]
CLOSED = ["wall", "building", "ceiling"]
BOOT = 2000
SCORES = ("PA", "NA")
BUILDING = AREAS[1:]


def load():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).set_index("code")
    per = {}
    for m, short in MODELS.items():
        per[short] = {f: point_means(f, m) for f in ("v2", "spot8", "pano")}
        per[short]["views"] = view_means("v2", m)
    pts = sorted(set.intersection(*(set(per[s][f].index) for s in per for f in ("v2", "spot8", "pano"))) & set(pos.index))
    seg = pd.read_csv(RQ4 / "rq3_segmentation.csv", dtype={"source_image": str})
    seg.columns = [c.strip() for c in seg.columns]
    seg = seg[seg.direction.isin(LEVEL)]
    o, c = seg[OPEN].sum(1), seg[CLOSED].sum(1)
    seg = seg.assign(openness=o / (o + c))
    op = seg.groupby("source_image").openness.mean()
    nimg = seg.groupby("source_image").size()
    assert all(nimg.get(p, 0) == 4 for p in pts), "every point needs its 4 level views segmented"
    d = pd.DataFrame(index=pd.Index(pts, name="point"))
    d["area"] = pos.loc[pts, "area"]; d["x"] = pos.loc[pts, "x"]; d["y"] = pos.loc[pts, "y"]
    d["openness"] = op.loc[pts]
    for s in SCORES:
        for f, lab in (("v2", "single"), ("spot8", "8views"), ("pano", "pano")):
            d[f"{s}_{lab}"] = np.mean([per[m][f].loc[pts, s] for m in per], axis=0)
            for m in per:  # each model's own scores, for the per-model refits
                d[f"{s}_{lab}__{m}"] = per[m][f].loc[pts, s].to_numpy()
        prof = np.mean([per[m]["views"][s].unstack().loc[pts, LEVEL].to_numpy() for m in per], axis=0)  # 8-model mean profile
        d[f"{s}_het"] = prof.max(1) - prof.mean(1)
    # blocks for the bootstrap: area x quadrant of the area's own median x and y
    q = []
    for p, r in d.iterrows():
        a = d[d.area == r.area]
        q.append(f"{r.area}|{int(r.x > a.x.median())}{int(r.y > a.y.median())}")
    d["block"] = q
    return d


def design(d, spec, s, ycol, xcol):
    cols, names = [np.ones(len(d)), d[xcol].to_numpy()], ["intercept", "covariate"]
    if spec in ("M1", "M3", "M4"):
        for a in BUILDING:
            cols.append((d.area == a).to_numpy(float)); names.append(f"area: {a}")
    if spec in ("M2", "M3", "M4"):
        for f in (f"{s}_het_z", "openness_z"):
            cols.append(d[f].to_numpy()); names.append({f"{s}_het_z": "heterogeneity (per SD)", "openness_z": "openness (per SD)"}[f])
    if spec == "M4":  # check: does heterogeneity act alike in the garden and the building? (the tercile table suggests not)
        cols.append(d[f"{s}_het_z"].to_numpy() * (d.area != "Yaakov garden").to_numpy(float))
        names.append("heterogeneity x building (per SD)")
    return np.column_stack(cols), names, d[ycol].to_numpy()


def cr2(X, e, cl):
    """CR2 cluster-robust covariance (Bell and McCaffrey 2002) and the pieces for its degrees of freedom."""
    XtXi = np.linalg.inv(X.T @ X)
    H = X @ XtXi @ X.T
    IH = np.eye(len(e)) - H
    groups = [np.flatnonzero(cl == g) for g in np.unique(cl)]
    meat, A = np.zeros((X.shape[1],) * 2), []
    for ix in groups:
        w, U = np.linalg.eigh(np.eye(len(ix)) - H[np.ix_(ix, ix)])
        Ag = U @ np.diag(np.where(w > 1e-10, 1 / np.sqrt(np.clip(w, 1e-10, None)), 0.0)) @ U.T  # (I - H_gg)^(-1/2)
        A.append(Ag)
        sg = X[ix].T @ Ag @ e[ix]
        meat += np.outer(sg, sg)
    return XtXi @ meat @ XtXi, (XtXi, IH, groups, A)


def cr2_ci(X, e, b, cl, j):
    """95% CI and Bell-McCaffrey df for coefficient j (working model: independent errors; Imbens and Kolesar 2016)."""
    from scipy.stats import t as tdist
    V, (XtXi, IH, groups, A) = cr2(X, e, cl)
    c = np.zeros(X.shape[1]); c[j] = 1.0
    G = np.column_stack([IH[ix].T @ Ag @ X[ix] @ XtXi @ c for ix, Ag in zip(groups, A)])
    M = G.T @ G
    df = np.trace(M) ** 2 / np.trace(M @ M)
    half = tdist.ppf(0.975, df) * np.sqrt(V[j, j])
    return b[j] - half, b[j] + half, df


def wild_p(X, y, j, cl, rng, draws=9999):
    """Wild cluster bootstrap-t p-value for H0: beta_j = 0 (restricted residuals, Rademacher weights per cluster, CR1 SE)."""
    n, k = X.shape
    g = np.unique(cl, return_inverse=True)[1]; G = g.max() + 1
    P = np.linalg.inv(X.T @ X) @ X.T

    def tstat(Y):
        Bt = P @ Y
        E = Y - X @ Bt
        S = np.zeros((G, Y.shape[1])); np.add.at(S, g, P[j][:, None] * E)
        return Bt[j] / np.sqrt(G / (G - 1) * (n - 1) / (n - k) * (S ** 2).sum(0))
    t0 = tstat(y[:, None])[0]
    Xr = np.delete(X, j, axis=1)
    fr = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    V = rng.choice([-1.0, 1.0], size=(G, draws))
    return float(np.mean(np.abs(tstat(fr[:, None] + (y - fr)[:, None] * V[g])) >= abs(t0)))


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return b, 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), e


def vif(X, names, j):
    others = [k for k in range(X.shape[1]) if k != j]
    _, r2, _ = ols(X[:, others], X[:, j])
    return 1 / (1 - r2)


def boot_index(d, rng):
    idx = []
    for a, g in d.groupby("area"):
        blocks = g.block.unique()
        for b in rng.choice(blocks, len(blocks), replace=True):
            idx.extend(np.flatnonzero(d.block.to_numpy() == b))
    return np.array(idx)


def main():
    d = load()
    for c in ("PA_het", "NA_het", "openness"):
        d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std(ddof=1)
    rng = np.random.default_rng(31)
    rng_w = np.random.default_rng(33)  # step-2 review: the wild cluster bootstrap (own generator: the block bootstrap stays as it was)
    cl = d.block.to_numpy()
    B = [boot_index(d, rng) for _ in range(BOOT)]  # one set of block resamples for every model, score and outcome
    rows, per_rows, lines = [], [], []
    second = {"8views": ("8views", "single", "8 views (covariate: single photos, the same 8 images)"),
              "pano": ("pano", "8views", "panorama (covariate: 8 views)")}
    W = weights(d.reset_index())
    for out, (ylab, xlab, title) in second.items():
        for s in SCORES:
            y, x = f"{s}_{ylab}", f"{s}_{xlab}"
            fits = {}
            for spec in ("M0", "M1", "M2", "M3", "M4"):
                X, names, yy = design(d, spec, s, y, x)
                b, r2, e = ols(X, yy)
                fits[spec] = (b, r2, names, e, X)
            bs = {spec: [] for spec in ("M1", "M3", "M4")}
            for ix in B:
                dd = d.iloc[ix]
                for spec in bs:
                    X, _, yy = design(dd, spec, s, y, x)
                    bs[spec].append(ols(X, yy)[0])
            I, pI = moran_test(fits["M3"][3], W, d.area.to_numpy(), np.random.default_rng(32))
            for spec, (b, r2, names, e, X) in fits.items():
                ci = np.percentile(np.array(bs[spec]), [2.5, 97.5], axis=0) if spec in bs else None
                bsa = np.array(bs[spec]) if spec in bs else None
                for k, nm in enumerate(names):
                    extra = {}
                    if spec in ("M1", "M3", "M4") and k >= 2:  # step-2 review: few-cluster inference for the factor terms
                        c_lo, c_hi, c_df = cr2_ci(X, e, b, cl, k)
                        wp = wild_p(X, X @ b + e, k, cl, rng_w)
                        extra = dict(cr2_lo=c_lo, cr2_hi=c_hi, cr2_df=c_df, wild_p=wp,
                                     boot_mean=bsa[:, k].mean(), boot_sd=bsa[:, k].std(ddof=1))
                        n_clear = int(ci[0, k] > 0 or ci[1, k] < 0) + int(c_lo > 0 or c_hi < 0) + int(wp < .05)
                        extra["verdict"] = "clear" if n_clear == 3 else "not clear" if n_clear == 0 else "depends on the method"
                    rows.append(dict(outcome=out, score=s, model_spec=spec, term=nm, estimate=b[k],
                                     ci_lo=ci[0, k] if ci is not None else np.nan, ci_hi=ci[1, k] if ci is not None else np.nan,
                                     vif=vif(X, names, k) if spec == "M3" and k >= 2 else np.nan,
                                     r2=r2, n=len(d), resid_moran_I=I if spec == "M3" else np.nan, resid_moran_p=pI if spec == "M3" else np.nan,
                                     sd_outcome=d[y].std(ddof=1), sd_shift=(d[y] - d[x]).std(ddof=1), **extra))
            # M4: the heterogeneity slope in the garden and in the building, with block-bootstrap CIs
            b4, n4 = fits["M4"][0], fits["M4"][2]
            kh, ki = n4.index("heterogeneity (per SD)"), n4.index("heterogeneity x building (per SD)")
            bb4 = np.array(bs["M4"])
            slopes = {"garden": (b4[kh], bb4[:, kh]), "building": (b4[kh] + b4[ki], bb4[:, kh] + bb4[:, ki])}
            # the same M4 written with one heterogeneity slope per setting, so each slope is one coefficient for the few-cluster tests
            X4 = fits["M4"][4].copy(); y4 = X4 @ b4 + fits["M4"][3]
            garden = (d.area == "Yaakov garden").to_numpy(float)
            X4[:, kh] = X4[:, kh] * garden  # heterogeneity x garden; the column ki is already heterogeneity x building
            b4s, _, e4s = ols(X4, y4)
            for part, (est, dist) in slopes.items():
                lo4, hi4 = np.percentile(dist, [2.5, 97.5])
                j = kh if part == "garden" else ki
                assert abs(b4s[j] - est) < 1e-9
                c_lo, c_hi, c_df = cr2_ci(X4, e4s, b4s, cl, j)
                wp = wild_p(X4, y4, j, cl, rng_w)
                n_clear = int(lo4 > 0 or hi4 < 0) + int(c_lo > 0 or c_hi < 0) + int(wp < .05)
                rows.append(dict(outcome=out, score=s, model_spec="M4", term=f"heterogeneity slope, {part} (per SD)", estimate=est,
                                 ci_lo=lo4, ci_hi=hi4, vif=np.nan, r2=fits["M4"][1], n=len(d), resid_moran_I=np.nan, resid_moran_p=np.nan,
                                 sd_outcome=d[y].std(ddof=1), sd_shift=(d[y] - d[x]).std(ddof=1), cr2_lo=c_lo, cr2_hi=c_hi, cr2_df=c_df,
                                 wild_p=wp, boot_mean=dist.mean(), boot_sd=dist.std(ddof=1),
                                 verdict="clear" if n_clear == 3 else "not clear" if n_clear == 0 else "depends on the method"))
            # per-model refits of M3
            for m in MODELS.values():
                dm = d.copy()
                dm["_y"], dm["_x"] = d[f"{y}__{m}"], d[f"{x}__{m}"]
                X, names, yy = design(dm, "M3", s, "_y", "_x")
                b, r2, _ = ols(X, yy)
                for k, nm in enumerate(names):
                    per_rows.append(dict(outcome=out, score=s, model=m, term=nm, estimate=b[k], r2=r2))
                X, names, yy = design(dm, "M4", s, "_y", "_x")  # the garden and building slopes of heterogeneity
                b, r2, _ = ols(X, yy)
                kh, ki = names.index("heterogeneity (per SD)"), names.index("heterogeneity x building (per SD)")
                per_rows.append(dict(outcome=out, score=s, model=m, term="heterogeneity slope, garden (per SD)", estimate=b[kh], r2=r2))
                per_rows.append(dict(outcome=out, score=s, model=m, term="heterogeneity slope, building (per SD)", estimate=b[kh] + b[ki], r2=r2))
            # printed summary
            b3, r23, n3 = fits["M3"][0], fits["M3"][1], fits["M3"][2]
            ci3 = np.percentile(np.array(bs["M3"]), [2.5, 97.5], axis=0)
            b1, n1 = fits["M1"][0], fits["M1"][2]
            pm = pd.DataFrame([r for r in per_rows if r["outcome"] == out and r["score"] == s])
            lines += [f"== {title}, {s} (n = {len(d)}; SD of the outcome {d[y].std(ddof=1):.2f}, SD of the shift {(d[y] - d[x]).std(ddof=1):.2f} points)",
                      f"   R2: M0 covariate {fits['M0'][1]:.3f} | M1 + area {fits['M1'][1]:.3f} | M2 + heterogeneity + openness {fits['M2'][1]:.3f}"
                      f" | M3 all {r23:.3f}  (M3 - M1 = {r23 - fits['M1'][1]:+.3f})"]
            for k, nm in enumerate(n3):
                if k == 0:
                    continue
                sign = ""
                if k >= 2:
                    e_ = pm[pm.term == nm].estimate
                    sign = f"  models same sign {int((np.sign(e_) == np.sign(b3[k])).sum())}/8"
                vf = f"  VIF {vif(fits['M3'][4], n3, k):.2f}" if k >= 2 else ""
                lines.append(f"   M3 {nm:34s} {b3[k]:+7.3f} [{ci3[0, k]:+.3f} to {ci3[1, k]:+.3f}]{vf}{sign}")
            for a in BUILDING:
                k1, k3 = n1.index(f"area: {a}"), n3.index(f"area: {a}")
                lines.append(f"   area {a:25s} M1 {b1[k1]:+.3f} -> M3 {b3[k3]:+.3f}")
            sl = [r for r in rows if r["outcome"] == out and r["score"] == s and r["term"].startswith("heterogeneity slope")]
            pm = pd.DataFrame([r for r in per_rows if r["outcome"] == out and r["score"] == s])
            same = lambda r: int((np.sign(pm[pm.term == r["term"]].estimate) == np.sign(r["estimate"])).sum())
            lines += [f"   Moran's I of the M3 residuals {I:+.3f} (p = {pI:.3f}, 999 shuffles within area)",
                      f"   M4 (heterogeneity x building; R2 {fits['M4'][1]:.3f}): " + "; ".join(
                          f"{r['term'].split(', ')[1].split(' ')[0]} slope {r['estimate']:+.3f} [{r['ci_lo']:+.3f} to {r['ci_hi']:+.3f}],"
                          f" models same sign {same(r)}/8" for r in sl), ""]
    reg = pd.DataFrame(rows)
    reg.to_csv(RQ2 / "format_shift_regression.csv", index=False, float_format="%.6f")
    pd.DataFrame(per_rows).to_csv(RQ2 / "format_shift_regression_permodel.csv", index=False, float_format="%.6f")
    # supplement: the shift by garden or building x heterogeneity tercile
    tr = []
    for s in SCORES:
        cuts = d[f"{s}_het"].quantile([1 / 3, 2 / 3]).to_numpy()
        terc = np.digitize(d[f"{s}_het"], cuts)  # 0 low, 1 middle, 2 high
        shift = d[f"{s}_8views"] - d[f"{s}_single"]
        for part, sel in (("garden", d.area == "Yaakov garden"), ("building", d.area != "Yaakov garden")):
            for t, lab in enumerate(("low", "middle", "high")):
                ok = sel.to_numpy() & (terc == t)
                tr.append(dict(score=s, part=part, heterogeneity_tercile=lab, cut_low=cuts[0], cut_high=cuts[1], n=int(ok.sum()),
                               mean_shift_8views_minus_single=shift[ok].mean() if ok.any() else np.nan,
                               mean_heterogeneity=d.loc[ok, f"{s}_het"].mean() if ok.any() else np.nan))
    pd.DataFrame(tr).to_csv(RQ2 / "format_shift_by_tercile.csv", index=False, float_format="%.6f")
    keep = ["area", "x", "y", "block", "openness", "PA_het", "NA_het"] + [f"{s}_{f}" for s in SCORES for f in ("single", "8views", "pano")]
    d[keep].to_csv(RQ2 / "point_factors.csv", float_format="%.6f")
    lines += ["Shift (8 views - single photos, 8-model mean) by heterogeneity tercile (cut over all 223 points):"]
    for r in tr:
        lines.append(f"   {r['score']} {r['part']:8s} {r['heterogeneity_tercile']:6s} n={r['n']:3d}  shift {r['mean_shift_8views_minus_single']:+.2f}"
                     f"  heterogeneity {r['mean_heterogeneity']:.2f}")
    lines += ["", f"Openness by area (mean [min-max]): " + "; ".join(
        f"{a} {g.openness.mean():.2f} [{g.openness.min():.2f}-{g.openness.max():.2f}]" for a, g in d.groupby("area")),
        f"Blocks for the bootstrap: {d.block.nunique()} (area x quadrant)"]
    txt = "\n".join(lines); (RQ2 / "format_shift_regression.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
