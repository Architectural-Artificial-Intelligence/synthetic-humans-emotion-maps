# RQ2: Does image format change ratings and rankings?


**Basis:** each model's score is the mean of its 3 runs; only the 223 points on the plans count (garden 98, Louis hall ground floor 58, second floor 39, Louis balcony 19, Sela hall 9); PA and NA are reported separately. For single photos a point's score is the mean of its 8 views. Scores run from 10 to 50 (7 of Qwen3.5's NA ratings fall just below 10, the lowest 6.5; they are kept). **The data is final:** no new model runs of any kind.

## 1. Mean level per format

Mean over the 223 points of each model's 3-run mean.

| Model | PA single photos | PA 8 views | PA panorama | NA single photos | NA 8 views | NA panorama |
|---|---|---|---|---|---|---|
| GPT-5.4 | 26.38 | 28.87 | 29.41 | 12.50 | 12.82 | 12.29 |
| GPT Sol | 26.87 | 28.29 | 29.18 | 13.01 | 12.86 | 12.60 |
| Gemini 3.1 | 22.56 | 26.72 | 26.74 | 12.70 | 11.93 | 11.82 |
| Gemini Carbon | 23.28 | 26.88 | 27.18 | 13.16 | 12.67 | 12.45 |
| Qwen3.5 | 25.87 | 28.24 | 28.33 | 13.83 | 13.48 | 13.08 |
| Qwen3.8 | 20.74 | 22.82 | 21.93 | 14.19 | 14.04 | 13.63 |
| Kimi K2.6 | 25.06 | 28.25 | 28.68 | 13.11 | 13.33 | 12.90 |
| Kimi K3.1 | 24.48 | 26.86 | 27.07 | 13.51 | 13.30 | 12.88 |

## 2. Two steps: the same views rated together, then the panorama

The 8 views and the single photos show the same 8 images: every request is built from the same image files, and the stored GPT and Gemini requests match byte for byte (step 2 check). So **together − separately** (8 views − single photos) is the effect of rating the 8 views in one request, framed as one place, instead of averaging 8 separate ratings, and **panorama − 8 views** is the effect of one stitched panorama instead of the 8 separate views. The two steps add up to panorama − single photos.

The first step changes more than whether the views are seen together: the 8-views prompt tells the model the images show one place and asks for one rating of the place, while a single-photo point score is the mean of 8 separate ratings. One rating of a whole place need not equal the mean of 8 ratings of its parts; it may, for instance, lean on the best view. Separating these parts would need new requests, so the step is reported as one contrast.

| Model | PA together − separately | PA panorama − 8 views | PA total | NA together − separately | NA panorama − 8 views | NA total |
|---|---|---|---|---|---|---|
| GPT-5.4 | +2.49 | +0.54 | +3.02 | +0.31 | -0.53 | -0.22 |
| GPT Sol | +1.41 | +0.89 | +2.30 | -0.15 | -0.26 | -0.42 |
| Gemini 3.1 | +4.16 | +0.02 | +4.18 | -0.77 | -0.11 | -0.88 |
| Gemini Carbon | +3.60 | +0.30 | +3.90 | -0.49 | -0.22 | -0.70 |
| Qwen3.5 | +2.37 | +0.09 | +2.46 | -0.35 | -0.40 | -0.75 |
| Qwen3.8 | +2.08 | -0.89 | +1.19 | -0.15 | -0.41 | -0.56 |
| Kimi K2.6 | +3.18 | +0.44 | +3.62 | +0.22 | -0.44 | -0.21 |
| Kimi K3.1 | +2.38 | +0.21 | +2.59 | -0.21 | -0.41 | -0.62 |

Mean over the 8 models (lowest to highest model). d = d_z: the mean change over points divided by the SD of that change (Cohen's d for paired data). 'Same direction' = % of points that move the same way. 'Same points' = mean correlation between models of the per-point shift: do the models shift the same points?

| Step | Score | Shift (points) | Models up | d | Same direction (%) | Same points (r between models) |
|---|---|---|---|---|---|---|
| together − separately (8 views − single photos) | PA | +2.71 (+1.41 to +4.16) | 8/8 | +1.40 (+1.00 to +1.84) | 92 (86–99) | 0.55 (0.37–0.78) |
| panorama − 8 views | PA | +0.20 (-0.89 to +0.89) | 7/8 | +0.18 (-0.48 to +0.84) | 61 (48–80) | 0.23 (0.07–0.43) |
| total: panorama − single photos | PA | +2.91 (+1.19 to +4.18) | 8/8 | +1.46 (+0.68 to +1.95) | 92 (76–98) | 0.55 (0.32–0.81) |
| together − separately (8 views − single photos) | NA | -0.20 (-0.77 to +0.31) | 2/8 | -0.21 (-0.88 to +0.54) | 66 (54–89) | 0.44 (0.23–0.69) |
| panorama − 8 views | NA | -0.35 (-0.53 to -0.11) | 0/8 | -0.46 (-0.80 to -0.16) | 69 (55–82) | 0.20 (0.01–0.51) |
| total: panorama − single photos | NA | -0.55 (-0.88 to -0.21) | 0/8 | -0.57 (-0.91 to -0.28) | 74 (61–90) | 0.53 (0.33–0.78) |

- For PA, rating the views together carries most of the rise: +2.71 of +2.91 on average (93%), with 8 of 8 models up; the panorama adds +0.20 (-0.89 to +0.89 by model), and only 61% of points move the same way. So for PA most of the gap between single photos and whole scenes comes at the first step, rating the 8 views in one request as one place; the panorama image adds little.
- For NA, rating together changes little (-0.20; 6 of 8 models down), and the panorama lowers NA a little further (-0.35; 8 of 8 models down). The total drop is small but steady: all 8 models move down, d -0.57, and 74% of points move the same way.
- The together step is a property of the point: the models shift the same points (r between models PA 0.55, NA 0.44). The panorama step less so (PA 0.23, NA 0.20). Part of that gap is run noise: the panorama shift is small, and per model only 0.49 (PA) and 0.49 (NA) of its variance over points is more than run noise, against 0.73 and 0.68 for the together step (mean over models). Corrected for that noise, the r between models is PA 0.76 vs 0.50 and NA 0.66 vs 0.46 (together vs panorama step): the panorama step is still less shared, by less than the raw values suggest.
- For comparison, the largest gap between a model's 3 run means of PA is 0.05–0.39 points, by model.
- NA sits near the floor of the scale (model means 11.8–14.2 on 10–50), so part of why NA moves little is that it has little room to fall.

## 3. Do the formats order the points the same way?

r = Pearson correlation between two formats over points; Spearman = the same on ranks. Ceiling = the r expected if the two formats measured the same thing and only run noise differed (it applies to Pearson r); r / ceiling = 1 means the format only adds noise. Top-10 / bottom-10 = how many of a format's 10 highest / lowest points are also in the other format's 10. All: mean over models (lowest–highest).

| Formats | Score | r | Ceiling | r / ceiling | Spearman | Top-10 shared | Bottom-10 shared |
|---|---|---|---|---|---|---|---|
| single photos vs 8 views (together vs separately) | PA | 0.87 (0.82–0.93) | 0.96 (0.90–0.99) | 0.91 (0.85–0.94) | 0.86 (0.77–0.92) | 5.4 (3–8) | 6.8 (5–9) |
| 8 views vs panorama | PA | 0.89 (0.80–0.96) | 0.93 (0.83–0.99) | 0.96 (0.94–0.97) | 0.87 (0.79–0.95) | 5.0 (3–7) | 7.6 (6–9) |
| total: single photos vs panorama | PA | 0.84 (0.77–0.92) | 0.96 (0.89–0.99) | 0.88 (0.83–0.93) | 0.83 (0.73–0.92) | 4.0 (1–6) | 6.0 (4–8) |
| single photos vs 8 views (together vs separately) | NA | 0.73 (0.54–0.89) | 0.91 (0.73–0.98) | 0.81 (0.70–0.92) | 0.65 (0.47–0.79) | 4.9 (2–6) | 3.0 (2–5) |
| 8 views vs panorama | NA | 0.76 (0.50–0.90) | 0.84 (0.58–0.97) | 0.90 (0.87–0.94) | 0.66 (0.44–0.86) | 5.8 (1–8) | 2.9 (0–6) |
| total: single photos vs panorama | NA | 0.63 (0.39–0.75) | 0.89 (0.73–0.98) | 0.71 (0.53–0.80) | 0.54 (0.40–0.67) | 4.1 (1–6) | 3.2 (1–6) |

- Spearman sits below r by 0.079–0.095 for NA and by 0.009–0.017 for PA (mean over models; the rounded table values can differ by 0.01 more). For single models the NA gap runs from -0.03 to +0.25. Many NA points sit close together near the floor of 10, where small differences reorder them, while r leans more on the few clearly negative points; that is the likely reason.
- Points tied at 10th place can count either way, which moves a mean by up to 0.5 (most for NA bottom-10, where many points sit near the floor of 10; 12-03 check).

## 4. Where the format matters most (garden, building, areas)

Mean over the 8 models (lowest to highest). Rank r = Spearman between formats inside the part, median over models.

| Area | Score | Points | Together − separately | Panorama − 8 views | Rank r single~8 views | Rank r 8 views~panorama |
|---|---|---|---|---|---|---|
| Garden (all outdoors) | PA | 98 | +1.86 (+0.59 to +3.34) | +0.07 (-1.07 to +0.72) | 0.71 | 0.71 |
| Building (all indoors) | PA | 125 | +3.37 (+2.06 to +4.81) | +0.31 (-0.75 to +1.02) | 0.88 | 0.88 |
| Louis hall, ground floor | PA | 58 | +2.85 (+1.72 to +4.36) | +0.36 (-0.98 to +1.05) | 0.91 | 0.89 |
| Second floor | PA | 39 | +3.45 (+1.98 to +5.26) | +0.37 (-0.34 to +0.94) | 0.86 | 0.88 |
| Louis balcony | PA | 19 | +4.32 (+2.86 to +5.96) | +0.37 (-0.85 to +1.31) | 0.71 | 0.50 |
| Sela hall | PA | 9 | +4.37 (+2.64 to +7.33) | -0.43 (-1.43 to +0.59) | 0.76 | 0.81 |
| Garden (all outdoors) | NA | 98 | +0.15 (-0.36 to +0.48) | -0.31 (-0.52 to -0.15) | 0.72 | 0.56 |
| Building (all indoors) | NA | 125 | -0.47 (-1.08 to +0.19) | -0.38 (-0.54 to -0.08) | 0.67 | 0.65 |
| Louis hall, ground floor | NA | 58 | -0.34 (-0.98 to +0.27) | -0.36 (-0.68 to -0.12) | 0.72 | 0.78 |
| Second floor | NA | 39 | -0.61 (-1.32 to -0.04) | -0.42 (-0.87 to -0.05) | 0.61 | 0.62 |
| Louis balcony | NA | 19 | -0.47 (-0.97 to +0.19) | -0.43 (-0.69 to -0.04) | 0.42 | 0.36 |
| Sela hall | NA | 9 | -0.62 (-1.40 to +0.58) | -0.24 (-0.83 to +0.19) | 0.78 | 0.47 |

- Rating together raises PA more in the building (+3.37) than in the garden (+1.86); by area: Sela hall +4.37, Louis balcony +4.32, Second floor +3.45, Louis hall ground floor +2.85.
- For PA the formats order the points more alike inside the two large building areas (rank r for the together step: Louis hall ground floor 0.91, second floor 0.86) than in the garden (0.71). The pooled building value (0.88) also counts the level differences between building areas. The two small areas are lower (Louis balcony 0.71, Sela hall 0.76). NA shows no such pattern (garden 0.72, Louis hall ground floor 0.72, second floor 0.61). A rank r inside a part also depends on how much its points differ, so these comparisons are rough.

## 5. Why some points shift more (regression, step 2)

For each point, the 8-model mean of the 8-views score is regressed on the single-photo mean of the same 8 images (a covariate, so the factors explain the shift at an equal single-photo level and avoid regression to the mean), the plan area (garden = reference), view heterogeneity (the best minus the mean of the 4 level views, from the 8-model mean profile of single photos; for NA the most negative view) and openness (the share of sky, floor, ground and road against wall, building and ceiling in the existing scene segmentation of the 4 level views). Heterogeneity and openness are per SD over the points, in PANAS points. The panorama step uses the same factors with the 8-views score as the covariate. 95% CIs: a block bootstrap over area × plan quadrant (20 blocks, 2,000 draws), because neighbouring points are not independent.

With only 20 blocks, about 4 per area, the block bootstrap can be too narrow, so the peer review (12-04) added two checks built for few clusters: a CR2 cluster-robust CI with Bell–McCaffrey degrees of freedom, and a wild cluster bootstrap p (Rademacher weights by block, 9,999 draws, null imposed). Verdict: 'clear' when the block-bootstrap CI, the CR2 CI and the wild p (< .05) all exclude 0; 'not clear' when none does; 'depends' when they disagree. Cell: estimate [block-bootstrap CI], how many of the 8 models, each refitted alone, share its sign (M3 and the split slopes), then the verdict. The sign counts show that the models are consistent; they are not separate replications, since all 8 models rate the same images. The split of heterogeneity into a garden and a building slope (M4) was chosen after seeing the tercile table below, so it is exploratory.

| Term | PA: together − separately | NA: together − separately | PA: panorama − 8 views | NA: panorama − 8 views |
|---|---|---|---|---|
| Area: Louis hall, ground floor (vs garden), area only | +1.24 [+0.52 to +1.72], clear | -0.40 [-0.52 to -0.19], clear | -0.13 [-0.66 to +0.41], not clear | +0.06 [-0.15 to +0.28], not clear |
| Area: Second floor (vs garden), area only | +1.74 [+1.14 to +2.28], clear | -0.68 [-0.85 to -0.47], clear | +0.20 [-0.22 to +0.66], not clear | -0.09 [-0.23 to +0.02], not clear |
| Area: Louis balcony (vs garden), area only | +2.85 [+1.77 to +3.52], clear | -0.56 [-0.76 to -0.27], clear | -0.20 [-0.57 to +0.26], not clear | -0.11 [-0.25 to +0.03], not clear |
| Area: Sela hall (vs garden), area only | +2.73 [+1.74 to +3.54], clear | -0.72 [-0.96 to -0.47], clear | -0.61 [-0.98 to -0.24], depends | -0.01 [-0.26 to +0.21], not clear |
| Area: Louis hall, ground floor (vs garden), with both factors | +1.35 [+0.10 to +1.87], 8/8, depends | -0.24 [-0.45 to +0.14], 7/8, not clear | -0.16 [-0.84 to +0.63], 6/8, not clear | +0.12 [-0.17 to +0.39], 6/8, not clear |
| Area: Second floor (vs garden), with both factors | +1.69 [+0.12 to +2.42], 8/8, depends | -0.40 [-0.68 to +0.04], 7/8, not clear | +0.18 [-0.31 to +1.03], 5/8, not clear | +0.02 [-0.24 to +0.22], 3/8, not clear |
| Area: Louis balcony (vs garden), with both factors | +2.93 [+1.16 to +3.70], 8/8, clear | -0.28 [-0.55 to +0.17], 7/8, not clear | -0.23 [-0.61 to +0.53], 5/8, not clear | -0.01 [-0.25 to +0.18], 3/8, not clear |
| Area: Sela hall (vs garden), with both factors | +2.50 [+0.73 to +3.57], 8/8, depends | -0.40 [-0.73 to +0.05], 6/8, not clear | -0.61 [-1.06 to +0.27], 6/8, not clear | +0.11 [-0.24 to +0.40], 4/8, not clear |
| View heterogeneity (per SD) | +0.25 [-0.08 to +0.54], 8/8, not clear | -0.01 [-0.15 to +0.11], 4/8, not clear | -0.03 [-0.15 to +0.05], 5/8, not clear | -0.05 [-0.10 to +0.01], 5/8, not clear |
| Openness (per SD) | +0.04 [-0.43 to +0.22], 4/8, not clear | +0.18 [+0.07 to +0.34], 7/8, depends | -0.02 [-0.18 to +0.22], 3/8, not clear | +0.05 [-0.05 to +0.14], 4/8, not clear |
| Heterogeneity in the garden only (per SD; exploratory) | -0.44 [-0.74 to -0.05], 8/8, depends | +0.18 [-0.07 to +0.46], 8/8, depends | +0.10 [-0.04 to +0.29], 4/8, not clear | -0.08 [-0.18 to +0.03], 5/8, not clear |
| Heterogeneity in the building only (per SD; exploratory) | +0.58 [+0.24 to +0.80], 8/8, clear | -0.14 [-0.25 to +0.04], 7/8, not clear | -0.09 [-0.25 to +0.05], 6/8, not clear | -0.04 [-0.10 to +0.02], 4/8, not clear |
| Building minus garden slope (exploratory) | +1.02 [+0.51 to +1.32], clear | -0.33 [-0.57 to -0.01], clear | -0.19 [-0.43 to +0.02], not clear | +0.04 [-0.08 to +0.14], not clear |
| R²: covariate → + area → + both factors | 0.844 → 0.899 → 0.903 | 0.677 → 0.742 → 0.751 | 0.941 → 0.943 → 0.943 | 0.813 → 0.818 → 0.823 |
| Moran's I of the residuals (p) | 0.26 (0.001) | 0.15 (0.001) | 0.11 (0.002) | 0.14 (0.001) |
| SD of the shift (points) | 1.48 | 0.63 | 0.98 | 0.46 |

**The three checks for the together step**: block-bootstrap CI, CR2 CI with its Bell–McCaffrey degrees of freedom, and the wild cluster bootstrap p.

| Term | PA estimate | PA block CI | PA CR2 CI (df) | PA wild p | PA verdict | NA estimate | NA block CI | NA CR2 CI (df) | NA wild p | NA verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| Area: Louis hall, ground floor, area only | +1.24 | +0.52 to +1.72 | +0.32 to +2.16 (5.8) | 0.015 | clear | -0.40 | -0.52 to -0.19 | -0.64 to -0.16 (5.8) | 0.015 | clear |
| Area: Second floor, area only | +1.74 | +1.14 to +2.28 | +0.84 to +2.63 (5.2) | 0.020 | clear | -0.68 | -0.85 to -0.47 | -0.97 to -0.39 (5.4) | 0.006 | clear |
| Area: Louis balcony, area only | +2.85 | +1.77 to +3.52 | +1.61 to +4.08 (5.6) | 0.005 | clear | -0.56 | -0.76 to -0.27 | -0.97 to -0.14 (4.3) | 0.018 | clear |
| Area: Sela hall, area only | +2.73 | +1.74 to +3.54 | +1.01 to +4.45 (3.2) | 0.034 | clear | -0.72 | -0.96 to -0.47 | -1.17 to -0.27 (3.0) | 0.008 | clear |
| Area: Louis hall, ground floor, with both factors | +1.35 | +0.10 to +1.87 | -0.25 to +2.95 (6.5) | 0.057 | depends | -0.24 | -0.45 to +0.14 | -0.68 to +0.21 (6.7) | 0.368 | not clear |
| Area: Second floor, with both factors | +1.69 | +0.12 to +2.42 | -0.49 to +3.87 (5.7) | 0.178 | depends | -0.40 | -0.68 to +0.04 | -0.95 to +0.14 (6.2) | 0.140 | not clear |
| Area: Louis balcony, with both factors | +2.93 | +1.16 to +3.70 | +0.89 to +4.98 (7.1) | 0.018 | clear | -0.28 | -0.55 to +0.17 | -0.86 to +0.30 (7.3) | 0.295 | not clear |
| Area: Sela hall, with both factors | +2.50 | +0.73 to +3.57 | -0.28 to +5.28 (4.9) | 0.065 | depends | -0.40 | -0.73 to +0.05 | -1.03 to +0.23 (5.6) | 0.130 | not clear |
| View heterogeneity | +0.25 | -0.08 to +0.54 | -0.20 to +0.71 (12.0) | 0.261 | not clear | -0.01 | -0.15 to +0.11 | -0.21 to +0.19 (6.1) | 0.920 | not clear |
| Openness | +0.04 | -0.43 to +0.22 | -0.53 to +0.62 (9.6) | 0.917 | not clear | +0.18 | +0.07 to +0.34 | -0.03 to +0.39 (10.6) | 0.071 | depends |
| Heterogeneity, garden (exploratory) | -0.44 | -0.74 to -0.05 | -1.29 to +0.41 (2.3) | 0.126 | depends | +0.18 | -0.07 to +0.46 | -0.03 to +0.39 (2.0) | 0.008 | depends |
| Heterogeneity, building (exploratory) | +0.58 | +0.24 to +0.80 | +0.24 to +0.92 (10.3) | 0.006 | clear | -0.14 | -0.25 to +0.04 | -0.33 to +0.04 (5.9) | 0.171 | not clear |
| Building minus garden slope (exploratory) | +1.02 | +0.51 to +1.32 | +0.36 to +1.68 (4.6) | 0.003 | clear | -0.33 | -0.57 to -0.01 | -0.51 to -0.14 (3.6) | 0.032 | clear |

- PA, together step: the plan area carries the shift. With area alone, the building areas rise +1.24 to +2.85 points more than the garden at an equal single-photo level, clear by all three methods for 4 of 4 areas. Adding heterogeneity and openness changes these estimates by -8 to +9% and R² from 0.899 to 0.903, but widens the CIs: with both factors in, the Louis balcony stays clear by all three methods, while for the Louis hall ground floor, the second floor, and Sela hall the verdict depends on the method. In the per-model refits all 8 models give each area effect the same sign, which shows consistency, not extra evidence.
- PA, together step: openness has no clear effect (+0.04 per SD [-0.43 to +0.22]; not clear by any method), and one common heterogeneity slope is not clear (+0.25 [-0.08 to +0.54]; not clear by any method). The exploratory split gives +0.58 per SD in the building (clear by all three methods) and -0.44 in the garden (the block-bootstrap CI excludes 0, the CR2 CI and the wild p do not); the two slopes differ by +1.02 (clear by all three methods). So in the building the rise grows with heterogeneity, while in the garden it shrinks, if at all. By tercile of heterogeneity, the building's rise goes +2.8 → +3.2 → +3.9 and the garden's +2.1 → +2.2 → +1.1.
- NA, together step: openness and plan area overlap (the garden is the open part of the site), so the data cannot fully separate them. With openness and heterogeneity in, the area effects shrink by 40–49% (clear by all three methods for 4 of 4 areas before, 0 after). Openness has a positive but uncertain slope (+0.18 per SD [+0.07 to +0.34]; the block-bootstrap CI excludes 0, the CR2 CI and the wild p do not). In the per-model refits 7 of 8 models share its sign.
- NA, together step: the shrinkage of the area effects assumes that the openness slope inside areas also holds between areas, which these data cannot check, so read it as how far openness could account for the area effects.
- Panorama step: no term in the full model is clear by any method, and R² hardly moves (0.941 → 0.943 for PA, 0.813 → 0.823 for NA), in line with the models shifting different points at this step (section 2).
- R² is for the score itself, so the covariate carries most of it; the gain from the area and the factors is the part of interest.
- The residuals still cohere in space (Moran's I 0.11–0.26), so neighbouring points share something the factors miss. The block bootstrap allows for this only partly (about 4 blocks per area), which is why the CR2 and wild bootstrap checks were added.
- Limits: the plan areas mix space types (foyer, circulation, hall), and no per-point space-type coding exists. Openness comes from the scene segmentation that already exists (`rq3_segmentation.csv`); the models' own mentions of openness were not used, because they explain the rating itself. Heterogeneity comes from the same single-photo ratings as the covariate; averaged over 3 runs and 8 models, their shared noise is small.

**The together step by heterogeneity tercile** (8-model mean shift, points; terciles cut over all 223 points; exploratory, since this table suggested the garden and building split above).

| Score | Part | Low heterogeneity | Middle | High |
|---|---|---|---|---|
| PA | garden | +2.08 (n = 40) | +2.19 (n = 33) | +1.09 (n = 25) |
| PA | building | +2.78 (n = 34) | +3.17 (n = 41) | +3.93 (n = 50) |
| NA | garden | +0.13 (n = 42) | +0.17 (n = 31) | +0.15 (n = 25) |
| NA | building | -0.49 (n = 32) | -0.43 (n = 43) | -0.48 (n = 50) |

## 6. Single photos vs whole scenes

Mean over the 8 models (lowest–highest); r = Pearson correlation; from `rq5_stats.csv`, which also holds each model's 95% CI.

| Statistic | PA | NA |
|---|---|---|
| r: 8 views vs single-photo mean | 0.87 (0.82–0.93) | 0.73 (0.54–0.89) |
| r: panorama vs single-photo mean | 0.84 (0.77–0.92) | 0.63 (0.39–0.75) |
| r: 8 views vs panorama | 0.89 (0.80–0.96) | 0.76 (0.50–0.90) |
| r: 8 views vs one single photo (average) | 0.71 (0.65–0.78) | 0.51 (0.35–0.65) |
| r: panorama vs one single photo (average) | 0.69 (0.62–0.77) | 0.44 (0.25–0.56) |
| Agreement among a point's 8 views, ICC(1) | 0.60 (0.55–0.65) | 0.41 (0.27–0.51) |
| SD between a point's views (points) | 2.85 (2.26–3.45) | 1.28 (0.96–1.91) |
| SD between points (points) | 3.69 (2.61–4.61) | 1.16 (0.90–1.81) |
| Up views minus level views (points) | +0.17 (-0.86 to +0.62) | -0.20 (-0.44 to +0.03) |

- A whole-scene rating tracks the mean of the 8 single photos much better than any one photo does. Part of this is reliability: the mean of 8 photos is steadier than one photo, and a point's views agree only moderately (ICC(1) PA 0.60, NA 0.41).

## 7. Points that move most with the panorama (PA, panorama − single photos, mean over models)

- Largest rise: J6 (Second floor, +6.9, 8/8), I2 (Louis balcony, +6.8, 8/8), O4 (Sela hall, +6.7, 8/8), J5 (Second floor, +6.6, 8/8), I6 (Louis balcony, +6.0, 8/8).
- Smallest change or fall: 66 (Yaakov garden, -0.7, 5/8), 64 (Yaakov garden, -0.5, 3/8), 97 (Yaakov garden, -0.1, 6/8), ג1 (Louis hall ground floor, 0.0, 4/8), 65 (Yaakov garden, +0.2, 5/8).
- In brackets: area, shift, and how many of the 8 models move the same way.

## 8. Step 2 changes (2026-12-03)

- The format question is split in two steps: the same 8 views rated together vs one at a time, then the panorama vs the 8 views.
- New: a regression of the shift on view heterogeneity, openness and plan area (section 5).
- Spearman is reported next to Pearson in section 3.

## Files behind these numbers

- `output/results/rq2_format/format_effect/level.csv` (levels and shifts per model; `scripts/format_effect.py`)
- `output/results/rq2_format/format_effect/ranking.csv` (ranking r, Spearman, ceiling, top/bottom-10 per model)
- `output/results/rq2_format/format_effect/place_shift_consistency.csv` (do the models shift the same points, per step; shift reliability and noise-corrected r)
- `output/results/rq2_format/format_effect/places_by_pano_shift.csv` (per-point panorama shift, PA, NA and net)
- `output/results/rq2_format/format_by_space.csv` (shifts and rank r by garden, building and area; `scripts/format_by_space.py`)
- `output/results/rq2_format/format_shift_regression.csv` (the regression: coefficients, block-bootstrap CIs, CR2 CIs, wild bootstrap p, verdicts, R²; `scripts/format_shift_regression.py`)
- `output/results/rq2_format/format_shift_regression_permodel.csv` (the same model refitted for each model)
- `output/results/rq2_format/format_shift_by_tercile.csv` (the together step by garden or building and heterogeneity tercile)
- `output/results/rq2_format/point_factors.csv` (per point: area, block, heterogeneity, openness, 8-model means)
- `output/results/rq2_format/rq5_means.csv` (per-model means per format; `scripts/rq5_presentation.py`)
- `output/results/rq2_format/rq5_stats.csv` (single photos vs whole scenes, with 95% CIs)
