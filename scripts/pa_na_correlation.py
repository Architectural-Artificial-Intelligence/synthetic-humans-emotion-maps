"""How PA and NA relate across the points (2026-12-05).

The Background (Vision-Language Models and PANAS, ¶3) says PANAS treats PA and NA as two largely
independent dimensions, so the maps draw a separate layer for each, and that researchers still debate
whether they are independent. Its promise ledger (round 2) asks the Results for the PA–NA correlation.

    python scripts/pa_na_correlation.py
        -> output/results/rq1_maps_direction/pa_na_correlation.csv         (per model and format)
           output/results/rq1_maps_direction/pa_na_correlation_layers.csv  (the two map layers, per format)
           output/results/rq1_maps_direction/pa_na_correlation.txt         (the same, printed)

Fixed before any number was seen:
  basis     basis.point_means: each model's 3-run mean at the 223 rated plan points (single photos:
            mean of 8 views x 3 runs); no new model runs, nothing else recomputed
  main      Pearson r between a point's PA and its NA over the 223 points, for each model and format;
            summary = median over the 8 models (lowest to highest model)
  CI        95% percentile bootstrap over points (2,000 resamples, seed 20261205), per model; neighbouring
            points are not independent, so these CIs are somewhat too narrow (as everywhere in the chapter)
  checks    (1) Spearman rho, because NA sits near the floor of the scale
            (2) within areas: PA and NA centred on their own area's mean, so the garden-building step does not count
            (3) the two map layers: consensus z of PA against consensus z of NA (map_points.csv)
            (4) corrected for run noise: r / sqrt(rel_PA * rel_NA), rel = reliability of a 3-run mean
                = 3 r1 / (1 + 2 r1), r1 = single-run ICC from rq3_runs/runs_needed.csv (Spearman-Brown)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RQ1, RQ3, POINT_POSITIONS  # noqa: E402
import basis  # noqa: E402

RULES = json.loads((RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))
NAMES = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
         "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
         "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
FORMATS = {"v2": ("single photos", "single photo (mean of 8)"), "spot8": ("8 views", "8 views"),
           "pano": ("panorama", "panorama")}
SEED, B = 20261205, 2000


def boot_ci(pa: np.ndarray, na: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(pa)
    idx = rng.integers(0, n, size=(B, n))
    x, y = pa[idx], na[idx]
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    r = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    pos = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).set_index("code")
    rel = pd.read_csv(RQ3 / "runs_needed.csv", keep_default_na=False)
    layers = pd.read_csv(RQ1 / "map_points.csv", dtype={"code": str})
    rng = np.random.default_rng(SEED)
    rows = []
    for fmt, (fname, rel_input) in FORMATS.items():
        for m in RULES["models"]:
            pm = basis.point_means(fmt, m)[["PA", "NA"]].join(pos["area"], how="inner").dropna()
            assert len(pm) == 223, (fmt, m, len(pm))
            pa, na = pm["PA"].to_numpy(), pm["NA"].to_numpy()
            r = float(np.corrcoef(pa, na)[0, 1])
            rho = float(pm["PA"].rank().corr(pm["NA"].rank()))
            c = pm.groupby("area")[["PA", "NA"]].transform(lambda s: s - s.mean())
            r_within = float(np.corrcoef(c["PA"], c["NA"])[0, 1])
            lo, hi = boot_ci(pa, na, rng)
            r1 = {s: float(rel[(rel.model == NAMES[m]) & (rel.score == s) & (rel.input == rel_input)].rel1.iloc[0])
                  for s in ("PA", "NA")}
            rel3 = {s: 3 * v / (1 + 2 * v) for s, v in r1.items()}
            rows.append(dict(format=fname, model=NAMES[m], n=len(pm), r=r, r_lo=lo, r_hi=hi, rho=rho,
                             r_within_area=r_within, rel3_PA=rel3["PA"], rel3_NA=rel3["NA"],
                             r_corrected=r / np.sqrt(rel3["PA"] * rel3["NA"]), shared_variance=r * r))
    df = pd.DataFrame(rows)
    df.to_csv(RQ1 / "pa_na_correlation.csv", index=False, encoding="utf-8", float_format="%.6f")

    lines = ["PA-NA correlation over the 223 points (3-run means; Pearson r unless named)", ""]
    lay = []
    for fname, g in df.groupby("format", sort=False):
        fmt = [k for k, v in FORMATS.items() if v[0] == fname][0]
        L = layers.dropna(subset=[f"PA_{fmt}_z", f"NA_{fmt}_z"])
        r_layers = float(np.corrcoef(L[f"PA_{fmt}_z"], L[f"NA_{fmt}_z"])[0, 1])
        lay.append(dict(format=fname, n=len(L), r_layers=r_layers))

        def summ(col):
            return f"{g[col].median():+.2f} ({g[col].min():+.2f} to {g[col].max():+.2f})"
        neg = int((g.r_hi < 0).sum())
        lines += [f"== {fname}",
                  f"  r                {summ('r')}   models with the 95% CI below 0: {neg}/8",
                  f"  Spearman rho     {summ('rho')}",
                  f"  within areas     {summ('r_within_area')}",
                  f"  corrected        {summ('r_corrected')}",
                  f"  shared variance  {summ('shared_variance')}",
                  f"  map layers (consensus z, {len(L)} points): r {r_layers:+.2f}", ""]
    lines.append("Per model: r [95% CI] | rho | within areas | corrected (rel of 3-run means PA, NA)")
    for _, x in df.iterrows():
        lines.append(f"  {x.format:13s} {x.model:13s} {x.r:+.2f} [{x.r_lo:+.2f}, {x.r_hi:+.2f}] | {x.rho:+.2f} | "
                     f"{x.r_within_area:+.2f} | {x.r_corrected:+.2f} ({x.rel3_PA:.2f}, {x.rel3_NA:.2f})")
    pd.DataFrame(lay).to_csv(RQ1 / "pa_na_correlation_layers.csv", index=False, encoding="utf-8", float_format="%.6f")
    txt = "\n".join(lines)
    (RQ1 / "pa_na_correlation.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
