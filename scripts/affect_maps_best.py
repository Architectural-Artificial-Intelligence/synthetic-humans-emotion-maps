"""PA and NA maps of every area (12-10 later: all areas) from ONE model, drawn like affect_maps_raw.py (mock-up, 2026-12-10).

    python scripts/affect_maps_best.py
        -> output/results/rq1_maps_direction/affect_maps_best_2026-12-10/<Area>.png and .pdf (one per plan; names as in the doc),
           model_choice.csv, qa.txt

Why: the authors (12-10) asked for the best single model (its 3-run mean) instead of the eight-model mean.
Which model, by a rule fixed before any number was seen (authors agreed 12-10):
  1. all 3 runs valid at all 223 points;
  2. stability = ICC(A,1) of the 3 runs over the 223 points, PA and NA;
  3. closeness = Spearman rho between the model's 3-run means and the mean of the other 7 models, PA and NA;
  4. rank on the 4 numbers (1 = best), best mean rank wins; a tie goes to the higher NA stability.
The script recomputes the rule and draws the winner. Each colour scale runs from that model's lowest to its highest
3-run mean over all 223 points (as affect_maps_raw.py does for the eight-model mean). Everything else (walking-distance
IDW, plan, glass, L9 out of the colour, shared bar with 0 at its centre) is affect_maps_raw.py, imported unchanged.
Reads existing run files only; the 12-10 eight-model maps are not touched.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_raw as ar  # noqa: E402
import basis  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402

am, em, mc, plt = ar.am, ar.em, ar.mc, ar.plt
OUT = em.RQ1 / "affect_maps_best_2026-12-10"
STEP = {"PA": 5, "NA": 1}  # inner tick spacing on the bar


def icc_a1(x):
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def choose(models):
    longs = {m: basis.long("pano", m) for m in models}
    means = {m: longs[m].groupby("point")[["PA", "NA"]].mean() for m in models}
    rows = []
    for m in models:
        r = {"model": m}
        for s in ("PA", "NA"):
            w = longs[m].pivot_table(index="point", columns="run", values=s, aggfunc="mean").dropna()
            r[f"points_3_runs_{s}"] = len(w)
            r[f"stability_{s}"] = icc_a1(w.to_numpy())
            others = pd.concat([means[o][s] for o in models if o != m], axis=1).mean(1)
            j = pd.concat([means[m][s], others], axis=1).dropna()
            r[f"closeness_{s}"] = spearmanr(j.iloc[:, 0], j.iloc[:, 1]).correlation
        rows.append(r)
    T = pd.DataFrame(rows).set_index("model")
    T = T[(T.points_3_runs_PA == 223) & (T.points_3_runs_NA == 223)]
    cols = ["stability_PA", "stability_NA", "closeness_PA", "closeness_NA"]
    T["mean_rank"] = T[cols].rank(ascending=False).mean(1)
    T = T.sort_values(["mean_rank", "stability_NA"], ascending=[True, False])
    return T.index[0], T, means


def main():
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints(), "decision.json was not made under the fixed rules"
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    best, T, means = choose(models)
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    for s in ("PA", "NA"):  # one scale for every area: the model's lowest to highest over all 223 points
        A = allc.map(means[best][s]).astype(float).dropna()
        assert len(A) == 223
        lo, hi = np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10
        ar.RANGE[s] = (lo, hi)
        st = STEP[s]
        ar.TICKS[s] = [float(t) for t in np.arange(np.ceil(lo / st) * st, hi, st) if t - lo > 0.15 * (hi - lo) and hi - t > 0.1 * (hi - lo)]
    OUT.mkdir(parents=True, exist_ok=True)
    T.round(4).to_csv(OUT / "model_choice.csv")
    areas = sys.argv[1:] or list(mc.PLANS)
    qa = [mc.fingerprints(), f"model {best}", "ticks " + json.dumps(ar.TICKS)]
    for area in areas:
        qa.append(json.dumps(draw_area(area, mp, dec, means[best]), ensure_ascii=False))
        print(qa[-1], flush=True)
    sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
    qa.insert(1, f"affect_maps_raw.py sha256 {sha(ROOT / 'scripts/affect_maps_raw.py')} (imported; not changed)")
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print(T.round(3).to_string())


def draw_area(area, mp, dec, mb):
    d, G, _, info = am.prepare(area, mp, dec, {})
    info = {k: info[k] for k in ("area", "points") if k in info}
    for s in ("PA", "NA"):
        info[f"{s}_scale_all_223"] = [float(v) for v in ar.RANGE[s]]
        d[f"{s}_raw"] = d.code.map(mb[s]).astype(float)
        assert d[f"{s}_raw"].notna().all()
        info[f"{s}_area_min_max"] = [round(float(d[f"{s}_raw"].min()), 2), round(float(d[f"{s}_raw"].max()), 2)]
    x0, x1, y0, y1 = G["box"]
    M, GAP, LAB, LEG = 0.03, 0.12, 0.15, 0.42
    pw = (ar.FIG_W - 2 * M - GAP) / 2
    ph = pw * (y1 - y0) / (x1 - x0)
    H = LAB + ph + 0.04 + LEG
    r = ar.DOT_MM * (x1 - x0) / (pw * 25.4)
    fig = plt.figure(figsize=(ar.FIG_W, H), dpi=em.DPI)
    for c, (s, letter) in enumerate((("PA", "a"), ("NA", "b"))):
        left = M + c * (pw + GAP)
        val, ok = ar.surface(G, d, s)
        ax = fig.add_axes([left / ar.FIG_W, LEG / H + 0.04 / H, pw / ar.FIG_W, ph / H])
        ar.draw(ax, d, G, s, val, ok, r)
        fig.text(left / ar.FIG_W, (H - LAB + 0.02) / H, letter, fontsize=ar.FS, fontweight="bold", color=am.INK,
                 va="bottom", ha="left")
    ar.legend(fig, H, M, 0.0, ar.FIG_W - 2 * M, LEG)
    info["height_cm"] = round(H * 2.54, 2)
    p = OUT / f"{am.NAME[area].replace(',', '').replace(' ', '_')}.png"
    fig.savefig(p, dpi=em.DPI, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    info["file"] = p.name
    return info


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
