# Scene features and attributed affect: rules (fixed 2026-12-07, before any rating was related to a feature)

**Question.** What in a point's view goes with the PA and NA the models give it? How much of the garden's PA lead over the building goes with greenery, sky, ceiling, light, and people?

**What was known before these rules (said openly).**
- A Nov-30 analysis (scripts/rq3_features.py) related ratings to pixel-rule features and to 8-view segmentation groups. Its meeting-note headline was known: the 8 models respond to the same features, and features explain 63–79% of PA spread in single photos. It was cut from the chapter on 12-03.
- The published single-photo garden–building gap (RQ1 §2) was known.
- Before these rules, only these were looked at:
  - feature diagnostics, which use no ratings (below);
  - an anchor check that reproduced the RQ1 §2 table exactly (48 of 48 numbers) with this analysis's loader.

## Data (the chapter's basis, scripts/basis.py)

- **Points:** the 223 mapped points with ratings, joined 1:1 on code across the ratings, point_positions.csv, and the panorama segmentation. J4 has no rating and no panorama under its own code; variant folders such as "J4 SITTING" are not used.
- **Areas:** outdoors = Yaakov garden (98 points). Building = Louis hall ground floor (58), Second floor (39), Louis balcony (19), and Sela hall (9).
- **Ratings:** each model's point score in the panorama format is the mean of its 3 runs (`basis.point_means('pano', model)`). PA and NA are kept separate, and each of the 8 models is analysed on its own.

## Features (per point, from the panorama the models rated)

From pano_segmentation.csv, where shares are weighted by true area on the sphere:
- **greenery** = tree + grass + plant + flower + palm + field. This is the earlier ADE20K "vegetation" group. Field and palm are 0 at every point (diagnostic), so greenery is in practice tree, plant, grass, and flower.
- **sky**, **ceiling**, and **people** (the person class).
- **brightness** = mean Rec. 709 luma (0.2126 R + 0.7152 G + 0.0722 B on 0–1 sRGB values) of the full 2048×1024 panorama, weighted by cos(latitude).
  - The view-level version matches the Nov-30 file to 7.4e-7.
  - Caveat: the camera's auto-exposure partly evens out brightness, so this is image brightness, not measured light.

**Diagnostics (no ratings).**
- VIF in M1: outdoors 3.3, greenery 2.1, sky 6.6, ceiling 5.2, brightness 2.3, people 1.1. Without ceiling, every VIF is ≤ 3.3.
- Correlations: sky–ceiling −0.84, outdoors–sky 0.74, outdoors–ceiling −0.73.
- Indoor greenery has a median of 0, so greenery's slope comes almost entirely from the 98 garden points.
- People has a mean of 0.1–0.3% of view and a maximum of 2.3%.

## Core models (per model, per score; OLS on 223 points)

- **M0:** score ~ outdoors. This gives the raw garden–building gap, the difference of means.
- **M1:** score ~ outdoors + greenery + sky + ceiling + brightness + people.
- **Units**, all inside the observed range:
  - PANAS points per +10 percentage points of view, for greenery, sky, and ceiling;
  - per +0.1 luma, for brightness;
  - per +0.1 percentage point of view, for people.
- **Gap split** (Gelbach 2016): gap_M0 − gap_M1 = Σ_k β_k(M1) · δ_k, where δ_k is the garden mean minus the building mean of feature k. This is an exact OLS identity.
  - Report the raw gap, the remaining gap, the share explained, and each feature's part.
  - Report R² of M0 and M1.
  - Read it as statistical association, not cause.
- **Sensitivity S1:** M1 without ceiling, because sky and ceiling overlap.
- **Sensitivity S2:** the M1 features with 5 area dummies instead of outdoors, for the feature effects only, because "building" covers four different halls.
- For each sensitivity, report whether any "n of 8" count changes.

## Uncertainty

- **Spatial block bootstrap**, because neighbouring points score alike (RQ1 Moran's I).
  - Within each area, points are grouped into blocks by k-means on plan x and y (scikit-learn, random_state 0, n_init 50). Exact k: garden 16, Louis hall ground floor 10, Second floor 7, Louis balcony 3, Sela hall 2 (38 blocks, about 6 points each).
  - Blocks are resampled with replacement within each area.
  - 2,000 resamples (seed 20261207), the same resamples for every model and score.
  - Percentile 95% CI.
  - A resample whose design matrix is rank-deficient is skipped, and the count is reported.
- **Sensitivity S3:** blocks of about 12 points, with k of garden 8, Louis hall ground floor 5, Second floor 3, Louis balcony 2, and Sela hall 1 (Sela hall becomes one block).
- **Reporting:**
  - The median over the 8 models (lowest–highest), and how many of 8 have a 95% CI clear of zero on the median's side.
  - The 8 models rate the same images, so 8 of 8 means consistent results, not 8 independent tests.
- **Expectations named before the numbers:**
  - greenery → PA up;
  - sky → PA up and NA down;
  - brightness → NA down.
  - Ceiling and people are controls, reported descriptively.

## Checks (same models, one sentence each in the text)

- **Q6 items:** M0 gap and M1 greenery effect for each of the 20 PANAS items (mean of 3 runs), with the same bootstrap. Report the 3 PA items with the largest median gap and the 3 with the largest greenery effect. Check: the 10 PA items of each rating sum to its PA score, and the same for NA.
- **Q7 single photos:** M1 at view level, using 1,784 views (223 × 8), each view's rating being the mean of 3 runs.
  - Each view gets its own features: shares from rq3_segmentation.csv, and brightness as the plain luma mean of the view image.
  - Same blocks; a block carries all its views.
  - Compare the greenery effect (points per +10 pp) with the panorama result.
- **Q10 disagreement:** for each point, the SD over the 8 models of each model's z-scored score (z taken over the 223 points), separately for PA and NA.
  - One regression of disagreement on the M1 predictors, with the block bootstrap.
  - Caveat: the measure includes run noise.
- **Q9 words.** This is a simple word count, not reasoning coding. Each point has 24 explanations (8 models × 3 runs, the "reasoning" plus "brief_description" fields).
  - Greenery words (whole words, any case): tree, trees, greenery, plant, plants, planted, planting, plantings, foliage, leaf, leaves, leafy, vegetation, grass, grassy, lawn, shrub, shrubs, bush, bushes, palm, palms.
  - Sky words: sky, skies.
  - Report Spearman ρ between the mention share and the segmented share over the 223 points. Also report the mention rate at points with zero greenery against the top quarter.
  - A hand check of 40 random greenery hits, reporting the precision.
- **Q5 trees:** set aside. It needs tree outlines from the garden CAD plan, which only scripts/heading/make_check_assets.py reads, and that module is not to be imported. Ask the user at the end.
- **Dropped:** Q4 doorways (few door pairs, and some positions are unsure). Q8 floor level (each floor is a different hall, so floor and room can't be separated).

## Accuracy

- A second, independent script (scripts/scene_recheck.py) recomputes everything without basis.py or statsmodels:
  - it reads the rating CSVs directly;
  - it recomputes shares from the label maps (pixel value − 1 = class, cos-latitude row weights);
  - it recomputes brightness;
  - it recomputes the raw gaps as plain differences of means;
  - it recomputes the M1 coefficients with numpy lstsq;
  - it checks the Gelbach identity to 1e-10;
  - it checks the item sums.
- Every reported number must match to its printed precision.
- These rules get a sha256 before the first number is computed. Any later change is an amendment with its reason.
