"""Figs. 3 to 7 with a unit on the colour bar (2026-12-11, the authors: "add units in figures").

    python scripts/affect_maps_carbon_units.py
        -> output/results/rq1_maps_direction/affect_maps_carbon_units_2026-12-11/<Area>.png and .pdf, qa.txt

Same maps as affect_maps_carbon_2026-12-11 (affect_maps_best.py drawing, Gemini Carbon, 3-run panorama mean, scale =
Carbon's lowest to highest score over the 223 points); the only change is one line under the bar naming the unit,
"PANAS score (10 to 50 scale)", so the legend strip is 0.14 in taller. draw_area_units() is reused by
supplement_carbon.py for the 8-view and single-photo maps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_best as amb  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402

ar, am, em, mc, plt = amb.ar, amb.am, amb.em, amb.mc, amb.plt
OUT = em.RQ1 / "affect_maps_carbon_units_2026-12-11"
UNIT = "PANAS score (10 to 50 scale)"
EXTRA = 0.14  # inches added under the bar for the unit line


def draw_area_units(area, mp, dec, mb, out):
    d, G, _, info = am.prepare(area, mp, dec, {})
    info = {k: info[k] for k in ("area", "points") if k in info}
    for s in ("PA", "NA"):
        d[f"{s}_raw"] = d.code.map(mb[s]).astype(float)
        assert d[f"{s}_raw"].notna().all()
        info[f"{s}_scale_all_223"] = [float(v) for v in ar.RANGE[s]]
    x0, x1, y0, y1 = G["box"]
    M, GAP, LAB, LEG = 0.03, 0.12, 0.15, 0.42 + EXTRA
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
    ar.legend(fig, H, M, EXTRA, ar.FIG_W - 2 * M, LEG - EXTRA)
    fig.text(0.5, 0.05 / H, UNIT, fontsize=ar.FS, color=am.INK, ha="center", va="bottom")
    info["height_cm"] = round(H * 2.54, 2)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{am.NAME[area].replace(',', '').replace(' ', '_')}.png"
    fig.savefig(p, dpi=em.DPI, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    info["file"] = p.name
    return info


def main():
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints()
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    best, _, means = amb.choose(models)
    assert best == "gemini-4-carbon", best
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    for s in ("PA", "NA"):
        A = allc.map(means[best][s]).astype(float).dropna()
        lo, hi = np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10
        ar.RANGE[s] = (lo, hi)
        st = amb.STEP[s]
        ar.TICKS[s] = [float(t) for t in np.arange(np.ceil(lo / st) * st, hi, st)
                       if t - lo > 0.15 * (hi - lo) and hi - t > 0.1 * (hi - lo)]
    qa = [mc.fingerprints(), f"model {best}", "unit line: " + UNIT]
    for area in mc.PLANS:
        qa.append(json.dumps(draw_area_units(area, mp, dec, means[best], OUT), ensure_ascii=False))
        print(qa[-1], flush=True)
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
