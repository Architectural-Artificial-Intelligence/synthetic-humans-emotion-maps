# RQ1: Do point ratings form coherent maps, and does the view direction matter?


**Basis:** each model's score is the mean of its 3 runs; only the 223 points on the plans count (garden 98, Louis hall ground floor 58, second floor 39, Louis balcony 19, Sela hall 9); PA and NA are reported separately. For single photos a point's score is the mean of its 8 views. Scores run from 10 to 50 (7 of Qwen3.5's NA ratings fall just below 10, the lowest 6.5; they are kept). **The data is final:** no new model runs of any kind.

## 1. The maps hold together inside areas (Moran's I)

Each point is compared with its 4 nearest points on the same plan. Scores are centred on their own area's mean, so I counts only how alike neighbours are inside an area, and not that, say, the garden scores higher than the building. p: 999 shuffles of the centred scores within each area. Cell: median Moran's I over the 8 models (lowest–highest model), then how many models have p < .05. Where two points tie for 4th-nearest (L9 and N4 share one plan position; see the data question in the index), they share that neighbour's weight (peer review, 12-04; before, the sort order picked one). This moved I by at most 0.005 here and 0.014 in the per-area table (where only the second floor rows change), and p by at most 0.057; no model's result crosses p = .05.

| Format | Score | All points (223) | Garden (98) | Building (125) |
|---|---|---|---|---|
| single photos | PA | 0.37 (0.34–0.43), 8/8 | 0.36 (0.29–0.45), 8/8 | 0.37 (0.34–0.45), 8/8 |
| single photos | NA | 0.21 (0.15–0.29), 8/8 | 0.26 (0.10–0.49), 7/8 | 0.19 (0.17–0.31), 8/8 |
| 8 views | PA | 0.38 (0.34–0.42), 8/8 | 0.47 (0.39–0.55), 8/8 | 0.33 (0.26–0.42), 8/8 |
| 8 views | NA | 0.19 (0.10–0.29), 8/8 | 0.29 (0.16–0.34), 8/8 | 0.15 (0.03–0.28), 7/8 |
| panorama | PA | 0.33 (0.30–0.35), 8/8 | 0.41 (0.30–0.48), 8/8 | 0.29 (0.25–0.33), 8/8 |
| panorama | NA | 0.16 (0.10–0.31), 8/8 | 0.15 (0.04–0.40), 6/8 | 0.20 (0.01–0.37), 7/8 |

- Inside areas, neighbouring points score alike in every format, for PA and NA (median I above 0 in every cell). The weakest: panorama NA garden, where 6 of 8 models reach p < .05; counts near the .05 line can shift by one with a new set of shuffles. The 8 models rate the same images, so '8/8 models' counts consistent results, not 8 independent tests.
- PA maps hold together more than NA maps: single photos PA 0.37 vs NA 0.21; 8 views PA 0.38 vs NA 0.19; panorama PA 0.33 vs NA 0.16. NA is the noisier score, so the gap was also checked after dividing each model's I by the within-area reliability of its 3-run means (peer review, 12-04; median over models): single photos PA 0.37 vs NA 0.22; 8 views PA 0.41 vs NA 0.24; panorama PA 0.35 vs NA 0.20. The gap holds. For NA the order of the formats changes after the adjustment (0.16–0.21 before, 0.20–0.24 after). The division assumes run errors that neighbouring points do not share. Neighbouring views look alike, so a model may misjudge them alike, and the adjusted values may then be off in either direction. Since 12-09 the chapter reports the raw I next to the reliability and does not use the adjusted values.
- Before step 2 the main numbers were centred on one overall mean, so they also counted the level differences between areas: all points PA 0.40–0.56, NA 0.22–0.36; building PA 0.35–0.43, NA 0.20–0.23. Centred within areas: all points PA 0.33–0.38, NA 0.16–0.21; building PA 0.29–0.37, NA 0.15–0.20. The garden is one area, so its column does not change. The test hardly changes: the largest change in p is 0.069, and no model's result crosses p = .05.

**Each area on its own**. Cell: median I over the 8 models, then how many models have p < .05. Last column: the I a model needs for p < .05, the 95th percentile of its shuffled I, median over models, formats and scores.

| Area | Points | PA single photos | PA 8 views | PA panorama | NA single photos | NA 8 views | NA panorama | I needed for p < .05 |
|---|---|---|---|---|---|---|---|---|
| Yaakov garden | 98 | 0.36, 8/8 | 0.47, 8/8 | 0.41, 8/8 | 0.26, 7/8 | 0.29, 8/8 | 0.15, 6/8 | 0.10 |
| Louis hall, ground floor | 58 | 0.52, 8/8 | 0.47, 8/8 | 0.41, 8/8 | 0.28, 8/8 | 0.27, 7/8 | 0.29, 7/8 | 0.12 |
| Second floor | 39 | 0.19, 8/8 | 0.16, 5/8 | 0.19, 6/8 | 0.11, 3/8 | 0.10, 3/8 | 0.09, 1/8 | 0.14 |
| Louis balcony | 19 | 0.10, 1/8 | 0.28, 6/8 | -0.04, 2/8 | 0.06, 2/8 | -0.10, 0/8 | -0.09, 0/8 | 0.18 |
| Sela hall | 9 | -0.03, 0/8 | -0.03, 0/8 | -0.03, 1/8 | 0.02, 4/8 | -0.01, 3/8 | -0.03, 1/8 | 0.09 |

- Most of the coherence sits in the two large areas, the garden and the Louis hall ground floor: PA 0.36–0.52, with p < .05 for all 8 models in every format (NA 0.15–0.29).
- The second floor is weaker (PA 0.16–0.19), and the two small areas show little (Louis balcony, 19 points: PA -0.04 to 0.28; Sela hall, 9 points: PA -0.03). With so few points the test has little power: I's chance level lies below 0 (−1/(n − 1): -0.056 for the balcony, -0.125 for Sela hall), and the shuffled I spreads so widely that p < .05 needs I above 0.18 on the balcony and 0.09 in Sela hall. In Sela hall each point's 4 neighbours are half of the other 8 points, so its I is close to a statistic over the whole area. Read these two rows as description only; a median near 0 says little either way.

## 2. Garden vs building (single photos, mean over points)

| Model | PA garden | PA building | PA difference | NA garden | NA building | NA difference |
|---|---|---|---|---|---|---|
| GPT-5.4 | 28.4 | 24.8 | +3.5 | 12.5 | 12.5 | +0.0 |
| GPT Sol | 29.2 | 25.1 | +4.1 | 12.8 | 13.2 | -0.3 |
| Gemini 3.1 | 25.0 | 20.7 | +4.3 | 12.3 | 13.0 | -0.7 |
| Gemini Carbon | 25.4 | 21.6 | +3.7 | 12.8 | 13.4 | -0.6 |
| Qwen3.5 | 27.9 | 24.3 | +3.7 | 12.7 | 14.7 | -1.9 |
| Qwen3.8 | 21.8 | 19.9 | +1.8 | 13.6 | 14.7 | -1.1 |
| Kimi K2.6 | 26.5 | 23.9 | +2.6 | 12.6 | 13.5 | -0.8 |
| Kimi K3.1 | 26.4 | 23.0 | +3.5 | 12.9 | 14.0 | -1.0 |

- Every model feels more positive in the garden: PA +1.8 to +4.3 points higher than in the building.
- NA is about the same, or slightly higher indoors: garden minus building -1.9 to +0.0.

## 2b. PA and NA across the points (added 2026-12-05)

The Background says PANAS treats PA and NA as largely independent, which is why the maps draw a separate layer for each, and its promise ledger asks the Results for the PA–NA correlation. r = Pearson correlation between a point's PA and its NA over the 223 points, for each model; cell: median over the 8 models (lowest–highest model). 95% CI: bootstrap over points (2,000 resamples), per model. Fixed before the numbers were seen, as checks: Spearman ρ (NA sits near the floor of the scale); within areas (PA and NA centred on their own area's mean, so the garden–building step does not count); the two map layers (the consensus z of the 8 models, `map_points.csv`); and r corrected for run noise, r / √(rel PA × rel NA), with rel the reliability of a 3-run mean from the single-run ICC in `rq3_runs/runs_needed.csv` (Spearman–Brown).

| Format | r | Models with the CI below 0 | Spearman ρ | Within areas | Corrected for run noise | Shared variance (r²) | Map layers |
|---|---|---|---|---|---|---|---|
| single photos | -0.45 (-0.81 to -0.24) | 8/8 | -0.50 (-0.83 to -0.07) | -0.42 (-0.74 to -0.25) | -0.46 (-0.83 to -0.24) | 0.21 (0.06–0.65) | -0.53 |
| 8 views | -0.48 (-0.66 to -0.18) | 8/8 | -0.38 (-0.62 to -0.16) | -0.47 (-0.64 to -0.18) | -0.52 (-0.81 to -0.26) | 0.24 (0.03–0.43) | -0.59 |
| panorama | -0.43 (-0.54 to -0.16) | 8/8 | -0.34 (-0.47 to -0.14) | -0.46 (-0.56 to -0.14) | -0.49 (-0.64 to -0.23) | 0.18 (0.03–0.29) | -0.58 |

- Higher PA goes with lower NA for every model in every format (24 of 24 CIs below 0). The median r is -0.48 to -0.43 by format, so the two scores share 18–24% of their variance (median r² by format).
- The link holds within areas (median -0.47 to -0.42), so it does not come from the garden–building step alone.
- Corrected for run noise, the median is -0.52 to -0.46. The correction assumes that the run errors in PA and NA are independent. Both scores come from the same answer, so a run that leans positive can raise PA and lower NA together, and the corrected values may then overstate the link; the chapter text does not use them.
- The two map layers correlate more strongly (-0.59 to -0.53), likely because averaging the 8 models removes part of each model's own noise and reactions.
- Single models differ: Qwen3.5 (single photos) reaches r -0.81 (r² 0.65), while the weakest link is Qwen3.8 (panorama, r -0.16).
- Spearman ρ is weaker than r for some models (most for GPT-5.4, panorama: ρ -0.15 against r -0.36): many points sit near the NA floor, where small differences reorder them.
- The CIs resample points; neighbouring points are not independent, so they are somewhat too narrow.

## 3. Direction: a point feels better facing one way (single photos)

Each point has 4 level views 90° apart (plus the same 4 looking up). 'View matters' = % of points where the 4 level views differ by more than run noise (p < .05; about 5% of points would pass by chance alone). 'Best − worst' = median gap between a point's best and worst level view (10% of points exceed the second number). 'Noise' = the gap run noise alone would give. 'Up − level' = up views minus level views.

| Model | PA view matters | PA best − worst | PA noise | PA up − level | NA view matters | NA best − worst | NA noise | NA up − level |
|---|---|---|---|---|---|---|---|---|
| GPT-5.4 | 90% | 5.4 (> 10.3) | 1.2 | +0.6 | 60% | 1.4 (> 3.5) | 0.6 | -0.3 |
| GPT Sol | 93% | 5.0 (> 9.6) | 0.8 | +0.4 | 67% | 1.1 (> 3.4) | 0.4 | -0.1 |
| Gemini 3.1 | 69% | 6.4 (> 11.1) | 2.2 | -0.0 | 36% | 1.8 (> 6.0) | 1.0 | -0.2 |
| Gemini Carbon | 96% | 5.3 (> 9.6) | 0.7 | -0.9 | 87% | 1.4 (> 4.1) | 0.3 | -0.1 |
| Qwen3.5 | 50% | 5.5 (> 9.8) | 2.6 | +0.1 | 29% | 3.5 (> 6.6) | 2.1 | -0.4 |
| Qwen3.8 | 38% | 4.1 (> 6.8) | 2.3 | +0.4 | 23% | 2.6 (> 4.4) | 1.8 | -0.3 |
| Kimi K2.6 | 60% | 4.5 (> 8.5) | 1.9 | +0.6 | 26% | 1.6 (> 3.3) | 1.0 | +0.0 |
| Kimi K3.1 | 76% | 5.0 (> 8.9) | 1.4 | +0.1 | 58% | 1.5 (> 4.6) | 0.6 | -0.2 |

**Do the models agree on the best view?** (level views)

| Score | Mean profile r between models | Same pick, share of model pairs | Fleiss' kappa [95% CI] | Same model, other runs: Cohen's kappa (lowest–highest model) | 5+ of 8 models agree, share of points | Garden: same pick, kappa | Building: same pick, kappa |
|---|---|---|---|---|---|---|---|
| PA (most positive view) | 0.67 | 57% (chance 25%) | 0.42 [0.38–0.46] | 0.50 (0.28–0.73) | 71% (chance 12%) | 53%, 0.37 | 59%, 0.45 |
| NA (most negative view) | 0.49 | 53% (chance 25%) | 0.37 [0.33–0.42] | 0.41 (0.16–0.69) | 70% (chance 11%) | 52%, 0.35 | 55%, 0.39 |

- The profile r comes first. At each point it correlates two models' scores for the 4 level views, so it uses the size of the gaps as well as which view comes first; the table gives its mean over points and the 28 model pairs. Kappa reads only the top pick.
- Fleiss' kappa (Fleiss 1971) corrects the same-pick share for chance, using how often each view is picked overall (expected agreement 25.4% for PA and 25.2% for NA, close to the 25% of equally likely views). Kappa is 0.42 for PA and 0.37 for NA: well above chance and far from unanimous. Both CIs include 0.40, the line between 'fair' and 'moderate' on the common Landis and Koch scale, so both are 'about 0.4' (fair to moderate), and the scale does not separate PA from NA.
- Part of the disagreement is each model disagreeing with itself. A model's best view in one run matches its best view in the mean of its other two runs at Cohen's kappa 0.50 for PA (0.28–0.73 over models) and 0.41 for NA (0.16–0.69); mean over the 3 ways to split the runs, ties drawn at random. One run is noisier than a 3-run mean, so a 3-run pick repeats better than this, but for the least steady models even a 3-run best view stays noisy, which caps how far the models can agree.
- 5+ of 8 models agree at 71% (PA) and 70% (NA) of points; by chance it would happen at 10.9% with equally likely views, or 12.0% (PA) and 11.5% (NA) with the observed shares.
- Ties: a model that ties for its best view at a point (PA 14, NA 31 of 1,784 model-points) gets one of its tied views at random; the numbers are means over 1,000 draws (kappa varies by at most 0.015 between draws). Before, the first-listed view won a tie (PA: same pick 57% → 57%, 5+ of 8 70% → 71%; NA: same pick 53% → 53%, 5+ of 8 71% → 70%).
- The kappa CI resamples points; neighbouring points are not independent, so it is somewhat too narrow.
- NA uses each model's most negative view (its highest NA). Until the 12-03 check the script took the lowest NA, the least negative view (then 45% of pairs and 58% of points).
- The view changes PA by more than run noise at 38–96% of points, depending on the model.
- 'View matters' depends on each model's run noise as well as on the view: a model with steadier runs passes more points for the same gap. So it is a test count and not an effect size; compare models on best − worst.
- Looking up changes little: PA -0.9 to +0.6, NA -0.4 to +0.0 points.
- Compass direction is left out (12-04/05): the camera headings cannot be mapped reliably, so the view results above stay heading-free.

## 4. Map figure and other outputs

- **Hot and cold spots** (`hotspots.py`, Getis-Ord Gi*; `hotspots.txt`, `hotspots_points.csv` are from before step 1): taken off the maps in step 3; a corrected table only if time allows.
- **Per-point best and worst view tables** (`direction_table.md`): cut from the chapter (12-03).

## 5. Step 2 changes (2026-12-03)

- Moran's I is now centred within each area and has its own within-area test (`p_area_centred`); each area is also tested on its own.
- The best-view agreement gains Fleiss' kappa with a 95% CI and the chance level of 5+ of 8; tied best views are drawn at random.

## Files behind these numbers

- `output/results/rq1_maps_direction/map_coherence.csv` (Moran's I per format, model, score and part, centred within area and on one mean; `scripts/map_coherence.py`)
- `output/results/rq1_maps_direction/map_coherence_by_area.csv` (Moran's I for each area on its own, with the I needed for p < .05)
- `output/results/rq1_maps_direction/map_coherence_reliability.csv` (Moran's I divided by the within-area reliability of the 3-run means; `scripts/moran_reliability.py`)
- `output/results/rq1_maps_direction/map_coherence.txt` (the same, printed, with garden vs building means)
- `output/results/rq1_maps_direction/pa_na_correlation.csv` (PA–NA correlation per model and format, with its checks; `scripts/pa_na_correlation.py` (12-05))
- `output/results/rq1_maps_direction/pa_na_correlation_layers.csv` (PA–NA correlation of the two map layers, per format)
- `output/results/rq1_maps_direction/direction_summary.csv` (direction per model and score; `scripts/direction_effect.py`)
- `output/results/rq1_maps_direction/direction_agreement.csv` (agreement on the best view: profile r, same pick, 5+ of 8, Fleiss' kappa, chance levels, retest kappa)
- `output/results/rq1_maps_direction/direction_summary.txt` (the same, printed)
- `output/results/rq1_maps_direction/direction_per_point.csv` (per point: spread, noise, best and worst view)
- `output/results/rq1_maps_direction/point_positions.csv` (plan position and area of every point)
