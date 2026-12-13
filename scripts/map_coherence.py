"""Q1 - do the point ratings form coherent maps?

A map is coherent if nearby points get similar scores. For each model, image
format and score (PA, NA) we take the mean of the 3 runs per point and compute
Moran's I with each point's 4 nearest neighbours on the same plan (same area,
same floor). I > 0 means neighbours are alike; the p-value comes from 999
random shuffles of the scores within each area.

Reported for outdoors (Yaakov garden) and indoors (all building areas, each
point's neighbours taken from its own plan), and for everything together.
Indoors and all together are centred on one mean, so their I also counts the
level differences between areas (the p-values shuffle within areas, so they test
past them). morans_I_area_centred (added 2026-12-03) centres each area on its own
mean: the coherence inside areas only. Step 2 (2026-12-03) gives it its own test,
p_area_centred: the area-centred scores shuffled 999 times within each area, with
its own random generator, so the existing p-values do not change. The garden is
one area, so there its centred I equals I and p_area_centred = p.
map_coherence_by_area.csv (step 2) gives I and p for each of the 5 areas on its own
(Sela hall has 9 points, so its test is weak). Its I_crit_95 is the 95th percentile of the shuffled I: roughly the
value I must exceed to reach p < .05 (step-2 review: shows how weak the tests on 9 and 19 points are).

Ties (step-2 review, 2026-12-04): points tied at the 4th-nearest distance share the remaining weight equally, so the
weights no longer depend on the sort order. This matters only where L9 and N4 share one position (Second floor):
they tie as the 4th and 5th neighbours of L7 and N3.

Positions are read from the plans once and cached in
output/results/rq1_maps_direction/point_positions.csv (code, area, x, y in cm).

    python scripts/map_coherence.py
"""
from __future__ import annotations
import csv, sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ1 as OUT, POINT_POSITIONS as POS, HEADING  # noqa: E402
K = 4
NPERM = 999
MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
FORMATS = {"single photos": "v2", "8 views": "spot8", "panorama": "pano"}
SCORES = {"PA": "positive_affect_score", "NA": "negative_affect_score"}
AREAS = ["Yaakov garden", "Louis hall, ground floor", "Second floor", "Louis balcony", "Sela hall"]
csv.field_size_limit(10**9)


def positions() -> pd.DataFrame:
    if POS.exists():
        return pd.read_csv(POS, dtype={"code": str})
    sys.path.insert(0, str(ROOT / "scripts/heading")); sys.path.insert(0, str(ROOT))
    import make_check_assets as mca, heatmap
    pts = json.load(open(HEADING / "check_page/points.json", encoding="utf-8"))
    rows, cache = [], {}
    for p in pts:
        plan = p["plan"]
        if plan not in cache:
            cache[plan] = mca.load_garden()[1] if plan.startswith("merged") else heatmap.parse_dxf(str(mca.DXF / plan))[1]
        x, y = cache[plan][p["code"]]
        rows.append(dict(code=p["code"], area=p["area"], x=float(x), y=float(y)))
    d = pd.DataFrame(rows); d.to_csv(POS, index=False, encoding="utf-8")
    return d


def place_means(fmt, model, col):
    acc = {}
    for run in ("", "_run2", "_run3"):
        for r in csv.DictReader(open(ROOT / f"data/runs/results_{fmt}{run}/{model}/all_images_panas.csv", encoding="utf-8-sig")):
            if not r.get("error") and r.get(col) and r.get("model"):
                acc.setdefault(r["source_image"], []).append(float(r[col]))
    return {p: float(np.mean(v)) for p, v in acc.items()}


def weights(pos: pd.DataFrame) -> np.ndarray:
    """Row-standardised k-nearest-neighbour weights, neighbours only within the same area.
    Points tied at the k-th distance share the remaining weight equally (step-2 review, 2026-12-04): before, the
    sort order picked one of them."""
    n = len(pos); W = np.zeros((n, n))
    xy = pos[["x", "y"]].to_numpy(); area = pos["area"].to_numpy()
    for i in range(n):
        same = np.where((area == area[i]) & (np.arange(n) != i))[0]
        d = np.round(np.hypot(*(xy[same] - xy[i]).T), 6)  # cm; rounding makes equal distances compare equal
        k = min(K, len(same))
        dk = np.sort(d)[k - 1]
        inner, tied = same[d < dk], same[d == dk]
        W[i, inner] = 1.0 / k
        W[i, tied] = (k - len(inner)) / (k * len(tied))
    return W


def moran(z, W):
    z = z - z.mean()
    return float(len(z) * (z @ W @ z) / (W.sum() * (z @ z)))


def moran_test(v, W, groups, rng, crit=False):
    """Moran's I with a permutation p-value (shuffle within each area). crit=True also returns the 95th percentile
    of the shuffled I (it draws nothing extra, so p stays the same)."""
    I = moran(v, W)
    idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    null = np.empty(NPERM)
    for k in range(NPERM):
        w = v.copy()
        for ix in idx: w[ix] = v[rng.permutation(ix)]
        null[k] = moran(w, W)
    p = (1 + np.sum(null >= I)) / (NPERM + 1)
    return (I, p, float(np.percentile(null, 95))) if crit else (I, p)


def main():
    pos = positions()
    rng = np.random.default_rng(0)
    rng_c = np.random.default_rng(1)  # step 2: the area-centred test draws from its own generator (rng's sequence, and so p, stay as before)
    rng_a = np.random.default_rng(2)  # step 2: the per-area tests
    rows, area_rows = [], []
    for fname, fmt in FORMATS.items():
        for m, short in MODELS.items():
            for s, col in SCORES.items():
                pm = place_means(fmt, m, col)
                d = pos[pos.code.isin(pm)].reset_index(drop=True)
                d["v"] = d.code.map(pm)
                for part, sel in (("outdoors", d.area == "Yaakov garden"), ("indoors", d.area != "Yaakov garden"), ("all", d.area == d.area)):
                    t = d[sel].reset_index(drop=True)
                    I, p, q95 = moran_test(t.v.to_numpy(), weights(t), t.area.to_numpy(), rng, crit=True)
                    if part == "outdoors": garden_q95 = q95
                    # plain version: correlation of each point with the mean of its 4 neighbours
                    W = weights(t); r = float(np.corrcoef(t.v, W @ t.v.to_numpy())[0, 1])
                    # the same I with each area centred on its own mean: coherence inside areas only, without the level
                    # differences between areas (12-03 verification). Step 2: its own within-area permutation test. Shuffling
                    # within areas keeps every area's mean, so the shuffled centred scores are centred too.
                    vc = (t.v - t.groupby("area").v.transform("mean")).to_numpy()
                    if t.area.nunique() == 1:  # one area: the centred I is I itself, with the same null
                        Ic, pc = moran(vc, W), p
                    else:
                        Ic, pc = moran_test(vc, W, t.area.to_numpy(), rng_c)
                    rows.append(dict(format=fname, model=short, score=s, part=part, n=len(t),
                                     morans_I=round(I, 6), p=round(p, 3), r_neighbours=round(r, 6), morans_I_area_centred=round(Ic, 6),
                                     p_area_centred=round(pc, 3)))  # 6 decimals (12-03)
                garden = rows[-3]  # this cell's outdoors row: the garden alone, the same statistic and null as below
                assert garden["part"] == "outdoors"
                for a in AREAS:  # step 2: each area on its own (centred on its own mean by moran())
                    t = d[d.area == a].reset_index(drop=True)
                    if a == "Yaakov garden":  # reuse the outdoors test, so one test never shows two p-values
                        Ia, pa, qa = garden["morans_I"], garden["p"], garden_q95
                    else:
                        Ia, pa, qa = moran_test(t.v.to_numpy(), weights(t), t.area.to_numpy(), rng_a, crit=True)
                    area_rows.append(dict(format=fname, model=short, score=s, area=a, n=len(t), morans_I=round(Ia, 6), p=round(pa, 3),
                                          I_crit_95=round(qa, 6)))
            print(fname, short, flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "map_coherence.csv", index=False)
    pd.DataFrame(area_rows).to_csv(OUT / "map_coherence_by_area.csv", index=False)

    lines = ["Moran's I (4 nearest neighbours on the same plan; 999 shuffles within area). Median over 8 models [min-max];",
             "'sig' = models with p < .05. r = correlation of a point with the mean of its 4 neighbours.", ""]
    for (fmt, s, part), g in res.groupby(["format", "score", "part"], sort=False):
        lines.append(f"{fmt:13s} {s}  {part:8s} n={g.n.iloc[0]:3d}  I {g.morans_I.median():.2f} [{g.morans_I.min():.2f}-{g.morans_I.max():.2f}]"
                     f"  r {g.r_neighbours.median():.2f}  sig {int((g.p < .05).sum())}/8  area-centred I {g.morans_I_area_centred.median():.2f}"
                     f" [{g.morans_I_area_centred.min():.2f}-{g.morans_I_area_centred.max():.2f}] sig {int((g.p_area_centred < .05).sum())}/8")
    lines += ["", "Each area on its own (step 2): median I over 8 models [min-max], models with p < .05"]
    ar = pd.DataFrame(area_rows)
    for (fmt, s, a), g in ar.groupby(["format", "score", "area"], sort=False):
        lines.append(f"{fmt:13s} {s}  {a:25s} n={g.n.iloc[0]:3d}  I {g.morans_I.median():.2f} [{g.morans_I.min():.2f}-{g.morans_I.max():.2f}]"
                     f"  sig {int((g.p < .05).sum())}/8")
    # indoors vs outdoors level
    lines += ["", "Mean score outdoors vs indoors (single photos, mean of 8 views and 3 runs):"]
    for m, short in MODELS.items():
        for s, col in SCORES.items():
            pm = place_means("v2", m, col); d = pos[pos.code.isin(pm)].copy(); d["v"] = d.code.map(pm)
            o, i = d[d.area == "Yaakov garden"].v, d[d.area != "Yaakov garden"].v
            lines.append(f"  {short:14s} {s}  outdoors {o.mean():5.1f}  indoors {i.mean():5.1f}  diff {o.mean() - i.mean():+5.1f}")
    txt = "\n".join(lines); (OUT / "map_coherence.txt").write_text(txt + "\n", encoding="utf-8"); print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
