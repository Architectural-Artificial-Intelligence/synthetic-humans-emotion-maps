# RQ4: Do the models agree on levels, rankings and drivers?


**Basis:** each model's score is the mean of its 3 runs; only the 223 points on the plans count (garden 98, Louis hall ground floor 58, second floor 39, Louis balcony 19, Sela hall 9); PA and NA are reported separately. For single photos a point's score is the mean of its 8 views. Scores run from 10 to 50 (7 of Qwen3.5's NA ratings fall just below 10, the lowest 6.5; they are kept). **The data is final:** no new model runs of any kind.

## 1. Rankings agree; levels differ

ρ̄ = mean Spearman correlation over the 28 model pairs [95% CI], then the lowest–highest pair. Kendall's W carries the same information (W = (7ρ̄ + 1)/8, exact without ties; here the two agree within 0.0003), so only ρ̄ is reported (step 2; chosen on 12-04). ρ̄ reads as the typical correlation between two models, on the same scale as the other correlations here, and its lowest–highest pair shows how far single pairs differ, which W cannot. With 8 models W sits closer to 1 (panorama NA W 0.56 against ρ̄ 0.50), and its test against no agreement gives p < 0.0001 in every cell, so it adds nothing here. The CI comes from the bootstrap of W (2,000 resamples of points) through that identity. ICC(C,1) = consistency: the same pattern over points, while each model may sit higher or lower overall; ICC(A,1) = absolute agreement: the same values [95% CI]. The gap between the two ICCs is the level difference between models.

Single photos appear twice: as the usual point score, the mean of 8 views (8 views × 3 runs = 24 ratings per point), and one view at a time (3 ratings per point, like 8 views and panorama; mean over the 8 views), the like-for-like comparison.

| Format | Score | ρ̄ [CI] | Pairs, lowest–highest | ICC(C,1) [CI] | ICC(A,1) [CI] |
|---|---|---|---|---|---|
| single photos, mean of 8 views | PA | 0.95 [0.93–0.96] | 0.92–0.98 | 0.93 [0.92–0.94] | 0.71 [0.67–0.74] |
| single photos, mean of 8 views | NA | 0.68 [0.63–0.73] | 0.20–0.87 | 0.76 [0.67–0.82] | 0.62 [0.50–0.70] |
| single photos, one view | PA | 0.86 [0.84–0.88] | 0.81–0.92 | 0.86 [0.85–0.87] | 0.70 [0.68–0.73] |
| single photos, one view | NA | 0.57 [0.53–0.60] | 0.28–0.73 | 0.64 [0.57–0.69] | 0.58 [0.50–0.63] |
| 8 views | PA | 0.85 [0.81–0.88] | 0.76–0.93 | 0.84 [0.82–0.87] | 0.69 [0.64–0.73] |
| 8 views | NA | 0.52 [0.45–0.58] | 0.28–0.83 | 0.58 [0.48–0.66] | 0.47 [0.37–0.56] |
| panorama | PA | 0.82 [0.78–0.85] | 0.74–0.94 | 0.82 [0.78–0.84] | 0.56 [0.50–0.61] |
| panorama | NA | 0.50 [0.43–0.56] | 0.27–0.83 | 0.52 [0.43–0.60] | 0.42 [0.32–0.50] |

- Like for like (3 ratings per point; differences in ρ̄ with a paired bootstrap of points): for PA one view agrees about as much as 8 views (0.86 vs 0.85; +0.01 [-0.01, +0.03]) and more than the panorama (0.82; +0.04 [+0.02, +0.07]). The level views alone agree about as much as 8 views (0.83; -0.02 [-0.04, +0.00]; the CI just reaches 0), the up views more than 8 views (0.89; +0.04 [+0.01, +0.07]). Looking up separates the garden from the building more than any other input does: the garden–building share of the between-point variance is 0.22 for the up views, against 0.07 for the level views and 0.06 for 8 views, and a large split between two groups of points is easy to agree on.
- For NA one view agrees more than the panorama (0.57 vs 0.50; +0.07 [+0.01, +0.12]) and about as much as 8 views (0.52; +0.05 [-0.00, +0.10]; the CI just reaches 0).
- Like for like in ratings is not like for like in what is measured (the same caveat as in RQ3): agreement on ranks rises with how far the points spread relative to the noise. For NA one view spreads more over points than 8 views (between-point SD, mean over models, 1.66 vs 1.27); for PA the up views do (5.12 vs 3.93), the level views do not (3.88).
- The mean of 8 single photos agrees most (0.95 and 0.68) because it averages 8 views and 3 runs, which removes both run noise and each model's own reactions to single views; it also changes the target from one view to the point.
- PA rankings agree strongly, NA less: NA sits near the floor of the scale, where small differences reorder points.
- Agreement is measured on 3-run means. Most of the rise from the old run-1 figures comes from averaging the runs (see `step1_before_after.md`).
- The CIs resample points; neighbouring points are not independent, so they are somewhat too narrow.

## 2. Same company, same view?

Mean ρ for pairs from the same company (the two GPT, two Gemini, two Qwen and two Kimi models) vs pairs from different companies [95% CI of the difference].

| Format | Score | Same company | Different companies | Difference [CI] |
|---|---|---|---|---|
| single photos | PA | 0.95 | 0.95 | +0.00 [+0.00 to +0.01] |
| single photos | NA | 0.80 | 0.66 | +0.14 [+0.10 to +0.18] |
| 8 views | PA | 0.87 | 0.85 | +0.02 [+0.01 to +0.04] |
| 8 views | NA | 0.64 | 0.50 | +0.13 [+0.09 to +0.18] |
| panorama | PA | 0.85 | 0.81 | +0.03 [+0.02 to +0.05] |
| panorama | NA | 0.62 | 0.48 | +0.14 [+0.09 to +0.18] |

- The CI resamples points only. With 4 same-company pairs it does not speak for companies in general.
- Single photos here use the mean of 8 views.

## 3. Levels: each model's mean

Mean over the 223 points of the 3-run means.

| Format | Score | GPT-5.4 | GPT Sol | Gemini 3.1 | Gemini Carbon | Qwen3.5 | Qwen3.8 | Kimi K2.6 | Kimi K3.1 | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| single photos | PA | 26.38 | 26.87 | 22.56 | 23.28 | 25.87 | 20.74 | 25.06 | 24.48 | 6.13 |
| single photos | NA | 12.50 | 13.01 | 12.70 | 13.16 | 13.83 | 14.19 | 13.11 | 13.51 | 1.69 |
| 8 views | PA | 28.87 | 28.29 | 26.72 | 26.88 | 28.24 | 22.82 | 28.25 | 26.86 | 6.05 |
| 8 views | NA | 12.82 | 12.86 | 11.93 | 12.67 | 13.48 | 14.04 | 13.33 | 13.30 | 2.11 |
| panorama | PA | 29.41 | 29.18 | 26.74 | 27.18 | 28.33 | 21.93 | 28.68 | 27.07 | 7.48 |
| panorama | NA | 12.29 | 12.60 | 11.82 | 12.45 | 13.08 | 13.63 | 12.90 | 12.88 | 1.81 |

- The largest PA gap is 7.48 points (panorama: GPT-5.4 highest, Qwen3.8 lowest). For single photos it is 6.13.
- NA levels are close: gaps of 1.69–2.11 points.

## 4. Do two models share their highest and lowest points?

How many of one model's 10 highest (and 10 lowest) points are also in another model's 10; mean over the 28 pairs (lowest–highest pair). For NA, 'highest' means the most negative points.

| Format | Score | 10 highest shared | 10 lowest shared |
|---|---|---|---|
| single photos | PA | 4.2 (0–9) | 6.4 (4–8) |
| single photos | NA | 7.9 (5–10) | 3.9 (0–9) |
| 8 views | PA | 4.4 (0–8) | 6.4 (5–9) |
| 8 views | NA | 4.5 (2–7) | 1.6 (0–4) |
| panorama | PA | 3.2 (0–6) | 7.0 (5–9) |
| panorama | NA | 4.5 (0–7) | 1.7 (0–4) |

- Points tied at 10th place can count either way, which moves a mean by up to 0.5 (most for NA 10 lowest; 12-03 check).
- Single photos here use the mean of 8 views.

## 5. Agreement by area (ρ̄)

Mean Spearman correlation over the 28 model pairs inside each area. For single photos: the mean of 8 views / one view at a time (mean over the 8 views; like for like with 8 views and panorama).

| Area | Points | PA single photos (8 / 1 view) | PA 8 views | PA panorama | NA single photos (8 / 1 view) | NA 8 views | NA panorama |
|---|---|---|---|---|---|---|---|
| Yaakov garden | 98 | 0.81 / 0.71 | 0.66 | 0.64 | 0.65 / 0.54 | 0.54 | 0.54 |
| Louis hall, ground floor | 58 | 0.96 / 0.89 | 0.88 | 0.83 | 0.67 / 0.57 | 0.64 | 0.64 |
| Second floor | 39 | 0.96 / 0.88 | 0.87 | 0.86 | 0.72 / 0.60 | 0.43 | 0.38 |
| Louis balcony | 19 | 0.74 / 0.73 | 0.60 | 0.56 | 0.51 / 0.44 | 0.42 | 0.26 |
| Sela hall | 9 | 0.89 / 0.83 | 0.62 | 0.74 | 0.55 / 0.50 | 0.51 | 0.46 |
| All areas | 223 | 0.95 / 0.86 | 0.85 | 0.82 | 0.68 / 0.57 | 0.52 | 0.50 |

- Inside the garden, PA agreement is lower than over all points (one view 0.71 vs 0.86; 8 views 0.66 vs 0.85): over all points it also counts that every model rates the garden higher than the building.

## 6. The reasons the models give (cited features)

A keyword dictionary records whether each theme is mentioned in every model's own explanation text (dictionary-coded themes; all 8 models, 3 runs, 3 formats). A word counts only at the start of a word, so 'rest' does not count 'interest' or 'interested' (a PANAS item) and 'comfort' does not count 'discomfort' (fixed in the 12-03 check). For each model, each theme gets a correlation with the score (mentioned or not vs PA, and vs NA), **within each format**, averaged over the 3 formats so each format counts once. Pooled, the texts would be 80% single photos (42,816 of 53,520), and pooling also mixes the formats' level differences into the links. Profile agreement = mean correlation between two models' 15-theme profiles (28 pairs).

| Score | Within format (lowest–highest pair) | Single photos only | 8 views only | Panorama only | Pooled (before step 2) |
|---|---|---|---|---|---|
| PA | 0.87 (0.78–0.95) | 0.89 (0.81–0.99) | 0.84 (0.66–0.92) | 0.84 (0.71–0.93) | 0.89 |
| NA | 0.81 (0.63–0.94) | 0.88 (0.79–0.97) | 0.77 (0.55–0.94) | 0.72 (0.36–0.93) | 0.87 |
| net | 0.88 (0.76–0.97) | 0.90 (0.82–0.98) | 0.85 (0.67–0.94) | 0.83 (0.71–0.94) | 0.90 |

Per theme, within format (sorted by the link with PA): share of explanation texts that mention it (mean over the 3 formats), mean r with PA and with NA over the 8 models, and how many models have r > 0.

| Theme | Mentioned in | r with PA | Models r > 0 (PA) | r with NA | Models r > 0 (NA) |
|---|---|---|---|---|---|
| scale | 33% | +0.28 | 8/8 | -0.04 | 1/8 |
| heat/glare | 24% | +0.18 | 7/8 | +0.04 | 6/8 |
| aesthetic | 61% | +0.17 | 8/8 | -0.10 | 0/8 |
| openness | 74% | +0.14 | 8/8 | -0.22 | 0/8 |
| comfort | 29% | +0.13 | 8/8 | -0.07 | 1/8 |
| people | 52% | +0.11 | 8/8 | -0.11 | 0/8 |
| nature | 46% | +0.08 | 6/8 | -0.08 | 2/8 |
| materials | 56% | +0.08 | 7/8 | +0.01 | 5/8 |
| shade/dark | 25% | +0.04 | 5/8 | +0.20 | 8/8 |
| safety | 74% | +0.04 | 6/8 | -0.16 | 0/8 |
| light | 90% | +0.02 | 5/8 | -0.07 | 1/8 |
| traffic | 12% | -0.08 | 0/8 | +0.09 | 7/8 |
| decay | 11% | -0.18 | 0/8 | +0.23 | 8/8 |
| enclosure | 9% | -0.20 | 0/8 | +0.31 | 8/8 |
| monotony | 32% | -0.50 | 0/8 | +0.28 | 8/8 |

- All 8 models link these themes to higher PA: scale, aesthetic, openness, comfort, and people.
- All 8 link these to higher NA: shade/dark, decay, enclosure, and monotony.
- By format, profile agreement is single photos PA 0.89, NA 0.88; 8 views PA 0.84, NA 0.77; panorama PA 0.84, NA 0.72. Single photos give 8 texts per point and run, 8 views and panorama 1 (669 per model). With one random single-photo text per point and run, as many texts as the whole scenes have, single photos give PA 0.87 [0.85, 0.89] and NA 0.85 [0.83, 0.88] (200 draws; peer review, 12-04). Equal numbers of texts close about 36% of the PA gap to the better whole-scene format and 26% of the NA gap. So the number of texts explains part of the gap, and most of it remains, for NA clearly so (0.85 against 0.77 and 0.72). The rest may come from the mix of 8 different views behind the single-photo texts of a point, which these checks do not separate.
- 'Comfort' covers benches, seating, shelter, amenities, rest, and relaxation. The seating words alone (bench, seat, seating) appear in 20% of texts and go with higher PA in 8/8 models (r +0.11 to +0.21) and with lower NA in 8/8 (r -0.21 to -0.01), within format.
- Some theme words are judgements as much as features ('dull' and 'bleak' in monotony, 'beautiful' and 'attractive' in aesthetic, 'relax' in comfort), so part of their link with the score may be the model restating its own rating.
- The PA value leans on one such theme. Monotony has by far the strongest link with PA (mean r -0.50, against -0.20 to +0.28 for the other 14 themes), so it weighs heavily in a correlation over 15 themes. Without monotony the profile agreement is PA 0.76 and NA 0.78; leaving out each theme in turn gives PA 0.76–0.89 and NA 0.78–0.84; on ranks (Spearman) it is PA 0.76 and NA 0.77.
- For scale: one model's profile in one format correlates with its own profile in another at PA 0.84 and NA 0.85 (mean over models and format pairs), about as high as two models within a format (0.87 and 0.81), and all 8 models share the sign on 9 of 15 themes for PA and 8 for NA. So the shared profile looks like a common association between theme words and affect, largely at the level of words; it does not show that the models attend to the same features of the scene.

## 7. Not on the new basis (cut from the slim chapter, 12-03)

- Image-feature drivers (`rq3_*.csv`, `rq3_log.txt`): the feature-weight pattern correlated 0.94 between models for PA and 0.86 for NA (11-30, old basis).
- AI-coded reasoning (`reasoning_codes.csv`, `rq3r_*`): GPT and Gemini only; adding Qwen and Kimi would need paid calls, which the final-data rule excludes.

## 8. Step 2 changes (2026-12-03)

- ρ̄ is kept and W dropped (W = (7ρ̄ + 1)/8 carries the same information).
- Single photos with one view per point, the like-for-like comparison, sit next to the mean of 8 views (section 1 and section 5).
- Explanation themes are compared within each format; the pooled values stay for reference.

## Files behind these numbers

- `output/results/rq4_agreement/rq2_view_pairs.csv` (single photos: every model pair; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_view_summary.csv` (single photos: ICCs and same-company test; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_view_descriptives.csv` (single photos: model means; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_spot8_pairs.csv` (8 views: every model pair; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_spot8_summary.csv` (8 views: ICCs and same-company test; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_spot8_descriptives.csv` (8 views: model means; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_pano_pairs.csv` (panorama: every model pair; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_pano_summary.csv` (panorama: ICCs and same-company test; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/rq2_pano_descriptives.csv` (panorama: model means; `scripts/rq2_agreement.py`)
- `output/results/rq4_agreement/one_view_agreement.csv` (one view at a time: ρ̄, W, ICCs per view, mean over views, by area; `scripts/one_view_agreement.py`)
- `output/results/rq4_agreement/one_view_vs_formats.csv` (one view, level views and up views against 8 views and the panorama: ρ̄, paired bootstrap CIs, between-point SD; `scripts/one_view_agreement.py`)
- `output/results/rq4_agreement/model_reasoning/theme_profile_robustness.csv` (robustness of the theme profile agreement; `scripts/model_reasoning.py`)
- `output/results/rq4_agreement/agreement_by_area.csv` (ρ̄ and W by area, with W's bootstrap CI; `scripts/agreement_by_area.py`)
- `output/results/rq4_agreement/model_agreement_log.txt` (top/bottom-10 sharing; `scripts/model_agreement.py`)
- `output/results/rq4_agreement/model_reasoning/summary_log.txt` (themes, printed; `scripts/model_reasoning.py`)
- `output/results/rq4_agreement/model_reasoning/theme_profile_agreement_by_format.csv` (profile agreement within format and per format)
- `output/results/rq4_agreement/model_reasoning/theme_vs_PA_r_within_format.csv` (theme vs PA per model, within format; also the NA, by-format and pooled files)
