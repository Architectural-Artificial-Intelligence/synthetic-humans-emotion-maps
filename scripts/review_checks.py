"""Checks for six review points on the chapter (2026-12-11). Reads existing run files only; no new model runs.

    python scripts/review_checks.py  ->  output/results/review_checks_2026-12-11/

Same basis as the chapter: the 223 points on the plans, a model's score at a point is the mean of its
three runs, PA and NA apart; for single photos a run's point score is the mean of its eight views.

1  Map format. Per format: single-run reliability ICC(A,1) of each model; agreement between the eight
   models (mean pairwise Spearman rho, ICC(C,1), ICC(A,1)); reliability of the eight-model map value
   (mean of the models' z-scores, as the maps use it): Cronbach's alpha over models, and how well the
   map repeats from run to run (the map value from each run alone, ICC over the three runs); how alike
   the map values of two formats are (Pearson r, Spearman rho, top-10 overlap).
2  Noise baseline for the top-10 overlap: per model, how many of its ten most positive points one run
   shares with another run of the same format, against one run of single photos with one run of the
   panorama. The chapter's 4.0 compares 3-run means; a 3-run mean is less noisy than one run, so the
   run-against-run overlap within a format is a lower bound for the 3-run-mean overlap.
   Disagreement map from each run alone (SD of the eight models' z-scores at a point): Spearman rho
   between runs, and Spearman-Brown for three runs.
4  Square minus building: mean PA and NA over the 98 square points minus the 125 building points, per
   model and format.
5  NA items: how often each PANAS item sits at the floor of the scale (an item score of 1), panorama.
6  Plan area: share of the map value's variance between points that the five areas explain (R^2), and
   with the building split into points under a ceiling and points in the open (segmentation: ceiling
   share below 0.05 counts as open).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import basis  # noqa: E402
from icc_matrix import icc_a1  # noqa: E402
from paths import POINT_POSITIONS, RESULTS, RQ1  # noqa: E402

OUT = RESULTS / "review_checks_2026-12-11"
FORMATS = {"pano": "panorama", "spot8": "8 views", "v2": "single photos"}
NAMES = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
         "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
         "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
NA_ITEMS = ["distressed", "upset", "guilty", "scared", "hostile", "irritable", "ashamed", "nervous", "jittery", "afraid"]
PA_ITEMS = ["interested", "excited", "strong", "enthusiastic", "proud", "alert", "inspired", "determined", "attentive", "active"]
B, SEED = 2000, 20261211
SQUARE = "Yaakov garden"


def icc_c1(x):
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def sb(r, k):
    return k * r / (1 + (k - 1) * r)


def spearman(a, b):
    a, b = pd.Series(np.round(a, 9)).rank(), pd.Series(np.round(b, 9)).rank()  # ties stay ties
    return float(np.corrcoef(a, b)[0, 1])


def top10(a, b, k=10):  # as format_effect.py
    return len(set(np.argsort(-np.asarray(a))[:k]) & set(np.argsort(-np.asarray(b))[:k]))


def z(x):
    return (x - x.mean(0)) / x.std(0, ddof=1)


def alpha(x):  # Cronbach's alpha over columns
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(0, ddof=1).sum() / x.sum(1).var(ddof=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = json.loads((RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    rep = []

    def say(s=""):
        rep.append(s)
        print(s)

    # runs[(fmt, model, score)] = points x 3 runs; long rows kept for the item check
    runs, longs = {}, {}
    for f in FORMATS:
        for m in models:
            L = basis.long(f, m)
            longs[(f, m)] = L
            for s in ("PA", "NA"):
                runs[(f, m, s)] = L.pivot_table(index="point", columns="run", values=s, aggfunc="mean")
    pts = sorted(set.intersection(*[set(runs[(f, m, s)].dropna().index) for f in FORMATS for m in models
                                    for s in ("PA", "NA")]))
    assert len(pts) == 223, len(pts)
    area = pos.set_index("code").loc[pts, "area"].to_numpy()
    sq = area == SQUARE
    R = {k: v.loc[pts].to_numpy() for k, v in runs.items()}           # points x runs
    M = {k: v.mean(1) for k, v in R.items()}                           # 3-run means
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(pts), size=(B, len(pts)))

    # ---------- 1 map format ----------
    say("== 1  Which format for the maps: reliability, agreement, and the eight-model map value ==")
    rows = []
    for s in ("PA", "NA"):
        for f, fn in FORMATS.items():
            X = np.column_stack([M[(f, m, s)] for m in models])          # points x models
            rel1 = [icc_a1(R[(f, m, s)]) for m in models]
            rho = np.mean([spearman(X[:, i], X[:, j]) for i, j in combinations(range(8), 2)])
            Z = z(X)
            a = alpha(Z)
            a_boot = np.array([alpha(z(X[i])) for i in idx])
            # map value from each run alone, then how well it repeats over the three runs
            runmaps = np.column_stack([z(np.column_stack([R[(f, m, s)][:, r] for m in models])).mean(1)
                                       for r in range(3)])
            map_rel1 = icc_a1(runmaps)
            map_r = np.mean([np.corrcoef(runmaps[:, i], runmaps[:, j])[0, 1] for i, j in combinations(range(3), 2)])
            rows.append(dict(score=s, format=fn, rel1_median=np.median(rel1), rel1_min=min(rel1), rel1_max=max(rel1),
                             rel3_median=np.median([sb(r, 3) for r in rel1]), rho_pairs=rho,
                             icc_c1=icc_c1(X), icc_a1=icc_a1(X), map_alpha=a, map_alpha_lo=np.percentile(a_boot, 2.5),
                             map_alpha_hi=np.percentile(a_boot, 97.5), map_run_r=map_r, map_run_icc1=map_rel1,
                             map_3run_rel=sb(map_rel1, 3)))
    T1 = pd.DataFrame(rows)
    T1.round(4).to_csv(OUT / "format_for_maps.csv", index=False)
    say(T1.round(3).to_string(index=False))

    say("\nHow alike the eight-model map values are between formats (mean of z-scores, 223 points)")
    rows = []
    for s in ("PA", "NA"):
        mv = {f: z(np.column_stack([M[(f, m, s)] for m in models])).mean(1) for f in FORMATS}
        for a_, b_ in (("pano", "v2"), ("pano", "spot8"), ("spot8", "v2")):
            rows.append(dict(score=s, pair=f"{FORMATS[a_]} vs {FORMATS[b_]}", r=np.corrcoef(mv[a_], mv[b_])[0, 1],
                             rho=spearman(mv[a_], mv[b_]), top10=top10(mv[a_], mv[b_]),
                             r_within_square=np.corrcoef(mv[a_][sq], mv[b_][sq])[0, 1],
                             r_within_building=np.corrcoef(mv[a_][~sq], mv[b_][~sq])[0, 1]))
    T1b = pd.DataFrame(rows)
    T1b.round(4).to_csv(OUT / "format_map_similarity.csv", index=False)
    say(T1b.round(3).to_string(index=False))

    # ---------- 2 noise baselines ----------
    say("\n== 2  Top-10 overlap: run against run within a format, and across formats ==")
    rows = []
    for s in ("PA", "NA"):
        for m in models:
            within = {f: np.mean([top10(R[(f, m, s)][:, i], R[(f, m, s)][:, j]) for i, j in combinations(range(3), 2)])
                      for f in FORMATS}
            cross_run = np.mean([top10(R[("v2", m, s)][:, i], R[("pano", m, s)][:, j]) for i in range(3) for j in range(3)])
            cross_mean = top10(M[("v2", m, s)], M[("pano", m, s)])
            rows.append(dict(score=s, model=NAMES[m], within_pano=within["pano"], within_8views=within["spot8"],
                             within_single=within["v2"], single_vs_pano_run=cross_run, single_vs_pano_3run=cross_mean))
    T2 = pd.DataFrame(rows)
    T2.round(3).to_csv(OUT / "top10_noise_baseline.csv", index=False)
    say(T2.round(2).to_string(index=False))
    say(T2.groupby("score")[["within_pano", "within_8views", "within_single", "single_vs_pano_run",
                             "single_vs_pano_3run"]].mean().round(2).to_string())

    say("\nDisagreement from each run alone (SD of the eight models' z at a point), panorama")
    rows = []
    for f in FORMATS:
        for s in ("PA", "NA"):
            D = [z(np.column_stack([R[(f, m, s)][:, r] for m in models])).std(1, ddof=1) for r in range(3)]
            rr = np.mean([spearman(D[i], D[j]) for i, j in combinations(range(3), 2)])
            rows.append(dict(format=FORMATS[f], score=s, rho_between_runs=rr, rho_3runs=sb(rr, 3)))
    T2b = pd.DataFrame(rows)
    T2b.round(4).to_csv(OUT / "disagreement_repeat.csv", index=False)
    say(T2b.round(3).to_string(index=False))

    # ---------- 4 square minus building ----------
    say("\n== 4  Square minus building (mean over 98 square points minus 125 building points) ==")
    rows = []
    for s in ("PA", "NA"):
        for f, fn in FORMATS.items():
            for m in models:
                x = M[(f, m, s)]
                rows.append(dict(score=s, format=fn, model=NAMES[m], gap=x[sq].mean() - x[~sq].mean()))
    T4 = pd.DataFrame(rows)
    T4.round(4).to_csv(OUT / "square_minus_building.csv", index=False)
    say(T4.pivot_table(index="model", columns=["score", "format"], values="gap").round(2).to_string())
    say(T4.groupby(["score", "format"]).gap.agg(["mean", "min", "max"]).round(2).to_string())

    # ---------- 5 NA items ----------
    say("\n== 5  PANAS items at the floor (item score 1), panorama, all ratings of the 223 points ==")
    rows = []
    for m in models:
        f = "pano"
        raw = []
        for run in basis.RUNS:
            d = pd.read_csv(ROOT / f"data/runs/results_{f}{run}/{m}/all_images_panas.csv", encoding="utf-8-sig",
                            dtype={"source_image": str})
            d = d[d.source_image.isin(pts) & d.error.isna() & d.model.notna()]
            raw.append(d)
        d = pd.concat(raw)
        for it in NA_ITEMS + PA_ITEMS:
            v = pd.to_numeric(d[it], errors="coerce").dropna()
            rows.append(dict(model=NAMES[m], item=it, scale="NA" if it in NA_ITEMS else "PA", n=len(v),
                             mean=v.mean(), at_floor=(v <= 1.0).mean(), below_1_5=(v < 1.5).mean(), sd=v.std()))
    T5 = pd.DataFrame(rows)
    T5.round(4).to_csv(OUT / "item_floor.csv", index=False)
    g = T5.groupby(["scale", "item"]).agg(mean=("mean", "mean"), at_floor=("at_floor", "mean"),
                                          below_1_5=("below_1_5", "mean"), floor_min=("at_floor", "min"),
                                          floor_max=("at_floor", "max")).sort_values(["scale", "at_floor"])
    say(g.round(3).to_string())

    # ---------- 6 area ----------
    say("\n== 6  Share of the map value's variance that the plan areas explain (R^2) ==")
    seg = pd.read_csv(RESULTS / "creative_qs" / "scene_features_pano.csv", dtype={"point": str}).set_index("point")
    open_ = (seg.loc[pts, "ceiling"].to_numpy() < 0.05)
    group2 = np.where(sq, "square", np.where(open_, "building, open", area + ", roofed"))
    rows = []

    def r2(y, g):
        y = np.asarray(y, float)
        fit = pd.Series(y).groupby(pd.Series(g)).transform("mean").to_numpy()
        return 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    for f, fn in FORMATS.items():
        for s in ("PA", "NA"):
            X = np.column_stack([M[(f, m, s)] for m in models])
            mv = z(X).mean(1)
            per_model = [r2(X[:, j], area) for j in range(8)]
            rows.append(dict(format=fn, score=s, r2_area_map=r2(mv, area), r2_area_model_median=np.median(per_model),
                             r2_area_model_min=min(per_model), r2_area_model_max=max(per_model),
                             r2_square_vs_building=r2(mv, sq), r2_area_open_roofed=r2(mv, group2)))
    T6 = pd.DataFrame(rows)
    T6.round(4).to_csv(OUT / "area_r2.csv", index=False)
    say(T6.round(3).to_string(index=False))
    say("open building points: " + str(int((~sq & open_).sum())) + " of " + str(int((~sq).sum())))
    (OUT / "REPORT.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
