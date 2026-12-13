"""Numbers the chapter needs when the maps switch from the eight-model z mean to Gemini Carbon (2026-12-11).

    python scripts/carbon_switch_numbers.py
        -> output/results/rq1_maps_direction/carbon_switch_2026-12-11/NUMBERS.txt, top_points.csv, check_carbon.csv

Why: the authors switch Figs. 3 to 7 to one model, Gemini Carbon (gemini-4-carbon), its 3-run panorama mean on
the 10 to 50 PANAS scale, as the authors decided on 12-10. The text quotes numbers that were computed for the eight-model
map; this script recomputes each of them for Carbon from the existing run files. No model is called, nothing is re-run.

1  Run to run: the map value from each run alone (Carbon's point score in that run), mean Pearson r over the 3 pairs
   of runs, and ICC(A,1) of the runs (as review_checks.py does for the eight-model map value).
2  Formats: Pearson r (and Spearman rho) between Carbon's 3-run means in the panorama and in 8 views / single photos
   (single photos: a run's point score is the mean of its eight views, as in review_checks.py).
3  Colour scale: Carbon's lowest and highest 3-run panorama mean over the 223 points (rounded outward to 0.1, as
   affect_maps_best.py does).
4  Hide-one-point check for Carbon: map_check.predictions() and gain() on the 12-09 walking distances (Ofir's glass,
   map_check_ofir_2026-12-09/distances.npz), read only; must reproduce that folder's check_gains.csv rows for Carbon.
   Also, for information: the gain with squared and with median misses, and how often a bootstrap resample of the
   area's spots keeps the gain at or above the margin (the 12-05 review used these to call the eight-model NA pass
   in the square narrow).
5  Darkest points: the top 3 PA and NA points per area for Carbon and for the eight-model mean z (map_points.csv), with
   the space type read from the panoramas (review_checks_2026-12-11/space_types.csv).
map_check.geometry() is not called; heatmap and make_check_assets are not imported; no earlier output is written.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import basis  # noqa: E402
import map_check as mc  # noqa: E402
from icc_matrix import icc_a1  # noqa: E402
from paths import POINT_POSITIONS, RESULTS, RQ1  # noqa: E402

CARBON = "gemini-4-carbon"
FORMATS = {"pano": "panorama", "spot8": "8 views", "v2": "single photos"}
OUT = RQ1 / "carbon_switch_2026-12-11"
OFIR = RQ1 / "map_check_ofir_2026-12-09"
B, SEED = 5000, 20261211


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = []

    def say(s=""):
        rep.append(s)
        print(s, flush=True)

    say(mc.fingerprints())
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str})
    runs = {}
    for f in FORMATS:
        L = basis.long(f, CARBON)
        for s in ("PA", "NA"):
            runs[(f, s)] = L.pivot_table(index="point", columns="run", values=s, aggfunc="mean")
    pts = sorted(set.intersection(*[set(v.dropna().index) for v in runs.values()]))
    assert len(pts) == 223, len(pts)
    R = {k: v.loc[pts].to_numpy() for k, v in runs.items()}
    M = {k: v.mean(1) for k, v in R.items()}
    pm = basis.point_means("pano", CARBON)
    for s in ("PA", "NA"):
        assert np.allclose(pm.loc[pts, s].to_numpy(), M[("pano", s)]), "3-run mean differs from basis.point_means"

    say("\n== 1  Carbon panorama map, run to run (223 points)")
    for s in ("PA", "NA"):
        X = R[("pano", s)]
        r = np.mean([np.corrcoef(X[:, i], X[:, j])[0, 1] for i, j in combinations(range(3), 2)])
        say(f"  {s}: mean Pearson r over the 3 pairs of runs {r:.4f}; ICC(A,1) of the runs {icc_a1(X):.4f}")

    say("\n== 2  Carbon panorama map against Carbon's other formats (3-run means)")
    for s in ("PA", "NA"):
        for f in ("spot8", "v2"):
            a, b = M[("pano", s)], M[(f, s)]
            say(f"  {s} panorama vs {FORMATS[f]}: Pearson r {np.corrcoef(a, b)[0, 1]:.4f}; "
                f"Spearman rho {spearmanr(a, b).correlation:.4f}")

    say("\n== 3  Colour scale: Carbon's lowest and highest panorama 3-run mean over the 223 points")
    for s in ("PA", "NA"):
        v = M[("pano", s)]
        lo, hi = np.floor(v.min() * 10) / 10, np.ceil(v.max() * 10) / 10
        say(f"  {s}: {v.min():.3f} to {v.max():.3f} -> bar {lo:.1f} to {hi:.1f}; median {np.median(v):.2f}; "
            f"lowest at {pts[int(np.argmin(v))]}, highest at {pts[int(np.argmax(v))]}")

    say("\n== 4  Hide-one-point check for Carbon (12-09 walking distances with Ofir's glass; rules unchanged)")
    dist = np.load(OFIR / "distances.npz")
    old = pd.read_csv(OFIR / "check_gains.csv", keep_default_na=False, na_values=[""])  # "NA" is a score, not missing
    margin = mc.RULES["margin_gain"]
    rng = np.random.default_rng(SEED)
    rows = []
    for s in ("PA", "NA"):
        for area in mc.RULES["check_areas"]:
            codes = dist[f"{area}|codes"].tolist()
            D = dist[f"{area}|{mc.DRAWN}"]
            groups = mc.hide_groups(dist[f"{area}|xy"])
            v = pm[s].reindex(codes).to_numpy(float)
            assert not np.isnan(v).any()
            pr = mc.predictions(v, D, groups)
            mw, mm = np.abs(pr[mc.DRAWN] - v), np.abs(pr["mean"] - v)
            g = mc.gain(mw, mm)
            o = old[(old.score == s) & (old.area == area) & (old.target == CARBON)].gain.item()
            assert abs(g - o) < 1e-12, (s, area, g, o)
            k = int(((old.score == s) & (old.area == area) & (old.target.isin(mc.RULES["models"]))
                     & (old.gain >= margin)).sum())
            g_sq = 1 - np.mean(mw ** 2) / np.mean(mm ** 2)
            g_med = 1 - np.median(mw) / np.median(mm)
            idx = rng.integers(0, len(v), size=(B, len(v)))
            boot = 1 - mw[idx].mean(1) / mm[idx].mean(1)
            rows.append(dict(score=s, area=area, spots=len(v), gain=g, passes=g >= margin, models_reaching_margin_of_8=k,
                             gain_squared_miss=g_sq, gain_median_miss=g_med, boot_share_at_or_above_margin=(boot >= margin).mean(),
                             boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5)))
            say(f"  {s} {area} ({len(v)} spots): gain {g:+.3f} -> {'PASS' if g >= margin else 'fail'} "
                f"(8-model rule: {k}/8 reach {margin:.0%}); squared miss {g_sq:+.3f}, median miss {g_med:+.3f}; "
                f"resamples at or above the margin {(boot >= margin).mean():.0%} (95% {np.percentile(boot, 2.5):+.3f} "
                f"to {np.percentile(boot, 97.5):+.3f})")
    pd.DataFrame(rows).round(4).to_csv(OUT / "check_carbon.csv", index=False)

    say("\n== 5  Darkest points per area: Carbon 3-run mean against the eight-model mean z")
    mp = pd.read_csv(RQ1 / "map_points.csv", dtype={"code": str}).set_index("code")
    st = pd.read_csv(RESULTS / "review_checks_2026-12-11" / "space_types.csv", dtype={"code": str}).set_index("code")
    T = pos.set_index("code").loc[pts, ["area"]].copy()
    T["type"] = st.type.reindex(T.index)
    for s in ("PA", "NA"):
        T[f"{s}_carbon"] = M[("pano", s)]
        T[f"{s}_z8"] = mp[f"{s}_pano_z"].reindex(T.index)
        T[f"{s}_carbon_rank_in_area"] = T.groupby("area")[f"{s}_carbon"].rank(ascending=False)
        T[f"{s}_z8_rank_in_area"] = T.groupby("area")[f"{s}_z8"].rank(ascending=False)
    T.round(3).to_csv(OUT / "top_points.csv")
    for s in ("PA", "NA"):
        say(f"  {s}")
        for area, g in T.groupby("area", sort=False):
            c = g.sort_values(f"{s}_carbon", ascending=False).head(3)
            z = g.sort_values(f"{s}_z8", ascending=False).head(3)
            say(f"    {area}: Carbon top 3 " + ", ".join(f"{i} ({r.type}, {r[f'{s}_carbon']:.1f})" for i, r in c.iterrows())
                + " | eight-model top 3 " + ", ".join(f"{i} ({r.type})" for i, r in z.iterrows()))
        for area, g in T.groupby("area", sort=False):
            rho = spearmanr(g[f"{s}_carbon"], g[f"{s}_z8"]).correlation
            say(f"    {area}: Spearman rho, Carbon against the eight-model map, {rho:.3f}")
    say("\n  Mean by space type (Carbon 3-run mean), building areas only")
    bt = T[T.area != "Yaakov garden"].groupby(["area", "type"])[["PA_carbon", "NA_carbon"]].agg(["mean", "count"]).round(2)
    say(bt.to_string())

    say("\n== 6  Carbon's agreement with the mean of the other seven (Fig. 11 data)")
    for p in sorted((RESULTS / "rq4_agreement").rglob("model_agreement_2026-12-11/agreement_dots.csv")):
        say(f"  {p.relative_to(ROOT)}")
        say("  " + pd.read_csv(p, keep_default_na=False).to_string().replace("\n", "\n  "))
        break
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "NUMBERS.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
