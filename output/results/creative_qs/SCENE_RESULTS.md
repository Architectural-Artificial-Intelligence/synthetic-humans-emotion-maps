# Scene features and attributed affect: results

Rules: RULES.md (sha256 5558d0f1e2b0…, fixed before the numbers). Panorama ratings, 223 points, each model the mean of its 3 runs. Cell: median over the 8 models (lowest to highest model), then how many of 8 have a 95% CI clear of zero on the median's side. CI: spatial block bootstrap, 2,000 resamples.

Checks: item sums vs PA/NA max error 0.0e+00; missing values 0; point scores equal basis.py; Gelbach identity max error 1.6e-14; skipped resamples M0 0, M1 0, S1 0, S2 0, S3 0, views 0.

## 1. Garden vs building in the panorama, and what goes with it (M0, M1)

| Term | Unit | PA | NA |
|---|---|---|---|
| Garden minus building, raw (M0) | PANAS points | +1.49 (+0.67 to +2.73), 7/8 | -0.12 (-1.13 to +0.37), 1/8 |
| Garden minus building, with features (M1) | PANAS points | +0.29 (-0.64 to +0.94), 0/8 | +0.56 (+0.15 to +0.75), 2/8 |
| greenery | per +10 pp of view | -0.09 (-0.50 to +0.47), 1/8 | -0.29 (-0.44 to -0.23), 7/8 |
| sky | per +10 pp of view | +1.29 (+0.88 to +1.78), 7/8 | -0.19 (-0.24 to +0.24), 3/8 |
| ceiling | per +10 pp of view | -0.37 (-0.65 to -0.15), 0/8 | -0.06 (-0.23 to +0.23), 2/8 |
| brightness | per +0.1 luma | -1.80 (-3.07 to -1.55), 8/8 | -0.01 (-0.17 to +0.06), 1/8 |
| people | per +0.1 pp of view | +0.06 (+0.04 to +0.10), 0/8 | +0.00 (-0.02 to +0.02), 0/8 |
| R² | M0 / M1 | 0.05 / 0.31 | 0.01 / 0.11 |

## 2. Splitting the raw gap (Gelbach)

Part of the raw gap that goes with each feature: beta(M1) x (garden mean - building mean of the feature). The parts and the remaining gap add up to the raw gap exactly.

| Part | PA | NA |
|---|---|---|
| greenery | -0.11 (-0.59 to +0.56), 1/8 | -0.34 (-0.53 to -0.27), 7/8 |
| sky | +2.78 (+1.89 to +3.85), 7/8 | -0.41 (-0.53 to +0.52), 3/8 |
| ceiling | +0.96 (+0.39 to +1.67), 0/8 | +0.15 (-0.59 to +0.59), 2/8 |
| brightness | -2.25 (-3.82 to -1.93), 8/8 | -0.01 (-0.21 to +0.08), 1/8 |
| people | +0.10 (+0.07 to +0.16), 0/8 | +0.00 (-0.03 to +0.03), 0/8 |
| explained | +1.40 (+0.22 to +2.29), 3/8 | -0.53 (-1.28 to -0.23), 3/8 |

PA: share of the raw gap explained, per model: GPT-5.4 81%, GPT Sol 97%, Gemini 3.1 61%, Gemini Carbon 111%, Qwen3.5 77%, Qwen3.8 24%, Kimi K2.6 67%, Kimi K3.1 145%; median 79%.

NA: no share is given. The raw NA gap is about zero (see section 1), so a share of it means nothing (AMENDMENT_1.md). The NA parts above stay, in PANAS points.

## 3. Sensitivities (n of 8 for each feature: M1 → S1 no ceiling, S2 area dummies, S3 blocks of ~12)

| Feature | PA | NA |
|---|---|---|
| greenery | −1 → +0 → +0 → −1 | −7 → −6 → −8 → −7 |
| sky | +7 → +8 → +8 → +7 | −3 → −0 → −5 → −0 |
| ceiling | −0 → – → −0 → −1 | −2 → – → −2 → −2 |
| brightness | −8 → −8 → −8 → −8 | −1 → −2 → −2 → −2 |
| people | +0 → +0 → +2 → +0 | +0 → +0 → −0 → +0 |

## 4. The 20 items (panorama; M0 gap and M1 greenery effect)

| Item | Gap (M0) | Greenery per +10 pp (M1) |
|---|---|---|
| interested | +0.06 (-0.02 to +0.23), 1/8 | +0.01 (-0.05 to +0.05), 0/8 |
| excited | +0.16 (-0.00 to +0.28), 3/8 | -0.04 (-0.08 to +0.02), 2/8 |
| strong | +0.15 (+0.10 to +0.26), 7/8 | -0.01 (-0.05 to +0.07), 2/8 |
| enthusiastic | +0.25 (+0.13 to +0.36), 7/8 | +0.03 (-0.05 to +0.08), 0/8 |
| proud | +0.11 (+0.01 to +0.32), 3/8 | -0.04 (-0.11 to +0.02), 3/8 |
| alert | +0.15 (+0.09 to +0.31), 7/8 | -0.04 (-0.08 to +0.00), 4/8 |
| inspired | +0.09 (-0.12 to +0.27), 0/8 | +0.01 (-0.04 to +0.06), 0/8 |
| determined | +0.13 (-0.01 to +0.23), 6/8 | -0.01 (-0.05 to +0.05), 2/8 |
| attentive | +0.02 (-0.08 to +0.09), 0/8 | -0.03 (-0.09 to -0.00), 2/8 |
| active | +0.54 (+0.30 to +0.65), 8/8 | +0.06 (-0.03 to +0.12), 5/8 |
| distressed | -0.00 (-0.08 to +0.08), 1/8 | -0.04 (-0.08 to -0.03), 5/8 |
| upset | +0.00 (-0.06 to +0.04), 3/8 | -0.02 (-0.05 to -0.01), 1/8 |
| guilty | -0.00 (-0.05 to +0.02), 1/8 | -0.00 (-0.02 to +0.00), 2/8 |
| scared | -0.05 (-0.19 to -0.00), 6/8 | -0.03 (-0.06 to -0.03), 8/8 |
| hostile | +0.02 (-0.05 to +0.05), 4/8 | -0.01 (-0.03 to -0.00), 3/8 |
| irritable | +0.12 (-0.00 to +0.27), 7/8 | -0.05 (-0.07 to -0.03), 5/8 |
| ashamed | -0.00 (-0.05 to +0.02), 2/8 | -0.00 (-0.02 to -0.00), 2/8 |
| nervous | -0.12 (-0.32 to -0.07), 8/8 | -0.07 (-0.10 to -0.05), 8/8 |
| jittery | -0.02 (-0.17 to +0.06), 2/8 | -0.04 (-0.05 to -0.03), 7/8 |
| afraid | -0.03 (-0.16 to -0.00), 5/8 | -0.03 (-0.04 to -0.01), 7/8 |

Largest median gap among PA items: active, enthusiastic, excited. Largest median greenery effect among PA items: active, enthusiastic, inspired.

## 5. Single photos (view level, 1,784 views; M1 with each view's own features)

| Term | Unit | PA | NA |
|---|---|---|---|
| outdoors | PANAS points | +0.18 (-0.43 to +0.95), 0/8 | +0.57 (+0.34 to +0.77), 6/8 |
| greenery | per +10 pp of view | +0.61 (+0.25 to +0.99), 6/8 | -0.31 (-0.46 to -0.11), 8/8 |
| sky | per +10 pp of view | +0.59 (+0.35 to +0.68), 8/8 | -0.11 (-0.31 to -0.07), 8/8 |
| ceiling | per +10 pp of view | -0.32 (-0.49 to -0.16), 8/8 | +0.02 (-0.07 to +0.07), 2/8 |
| brightness | per +0.1 luma | -0.53 (-1.08 to -0.36), 3/8 | -0.39 (-0.64 to -0.31), 8/8 |
| people | per +0.1 pp of view | +0.03 (+0.01 to +0.05), 6/8 | -0.01 (-0.02 to -0.00), 2/8 |
| R² | M1 | 0.33 | 0.23 |

## 6. Where the models disagree (SD over the 8 models of z-scored scores; one regression)

| Term | Unit | PA disagreement | NA disagreement |
|---|---|---|---|
| outdoors | SD units | -0.022 (-0.083 to +0.039) | +0.257 (+0.084 to +0.425) |
| greenery | per +10 pp of view | +0.036 (+0.007 to +0.051) | -0.085 (-0.132 to -0.027) |
| sky | per +10 pp of view | -0.011 (-0.033 to +0.010) | -0.066 (-0.141 to +0.008) |
| ceiling | per +10 pp of view | +0.013 (-0.003 to +0.029) | -0.011 (-0.071 to +0.045) |
| brightness | per +0.1 luma | +0.004 (-0.014 to +0.029) | -0.005 (-0.058 to +0.036) |
| people | per +0.1 pp of view | -0.003 (-0.006 to +0.001) | -0.002 (-0.014 to +0.015) |

Mean disagreement: PA 0.381, NA 0.566 SD units.

## 7. The models' words (simple word count over 24 explanations per point)

- Explanations per point: 24 to 24.
- Greenery words vs segmented greenery: Spearman rho 0.86 (223 points). Mention rate: 9% of explanations at the 71 points with no greenery, 86% at the 56 points in the top quarter (greenery ≥ 6.8% of view).
- Sky words vs segmented sky: Spearman rho 0.89.
- Hand check of 40 random greenery hits (words_check_judged.csv, read 2026-12-07): 40 of 40 refer to vegetation (precision 100%); 6 of them name it as missing (3) or scarce (3), so a mention is a reference to greenery, not always to its presence.

## 8. Expectations named before the numbers, and what came out (AMENDMENT_1.md)

Panorama: M1 cell, then n of 8 in the checks S1 (no ceiling) → S2 (area dummies) → S3 (blocks of ~12). Single photos: the view-level M1 cell.

| Expectation | Panorama (M1) | Panorama checks | Single photos |
|---|---|---|---|
| greenery → PA up | -0.09 (-0.50 to +0.47), 1/8 | +0 → +0 → −1 | +0.61 (+0.25 to +0.99), 6/8 |
| sky → PA up | +1.29 (+0.88 to +1.78), 7/8 | +8 → +8 → +7 | +0.59 (+0.35 to +0.68), 8/8 |
| sky → NA down | -0.19 (-0.24 to +0.24), 3/8 | −0 → −5 → −0 | -0.11 (-0.31 to -0.07), 8/8 |
| brightness → NA down | -0.01 (-0.17 to +0.06), 1/8 | −2 → −2 → −2 | -0.39 (-0.64 to -0.31), 8/8 |
