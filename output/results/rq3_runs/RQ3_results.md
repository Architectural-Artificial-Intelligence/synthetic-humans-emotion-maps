# RQ3: How many runs does each model need?


**Basis:** each model's score is the mean of its 3 runs; only the 223 points on the plans count (garden 98, Louis hall ground floor 58, second floor 39, Louis balcony 19, Sela hall 9); PA and NA are reported separately. For single photos a point's score is the mean of its 8 views. Scores run from 10 to 50 (7 of Qwen3.5's NA ratings fall just below 10, the lowest 6.5; they are kept). **The data is final:** no new model runs of any kind.

One request = one image set rated once. A run of single photos is 8 requests per point (one per view); a run of 8 views or of the panorama is 1. Since step 2 everything here is counted per request. From the 3 runs we estimate how reliable one run is (ICC(A,1), absolute agreement over points and runs) and project with the Spearman–Brown formula, assuming exchangeable runs, how many runs reach ICC 0.90. Counts above 3 runs are projections. Runs for ICC 0.80 are in `runs_needed.csv`.

Requests are the right unit for rate limits and the number of calls. They are not a fixed amount of tokens: one 8-views request carries all 8 images. Tokens, the unit that sets the money cost, are compared in the section 'In tokens'. Every reliability here is a test–retest reliability of the format's own point score (reproducibility); it says nothing about agreement with people or between formats.

## PA: reliability of one run, and requests needed

Cell: single-run ICC · requests per point for ICC 0.90 [95% bootstrap range].

| Model | one view (1 request per run) | 8 views (1 request per run) | panorama (1 request per run) | mean of 8 single photos (8 requests per run) |
|---|---|---|---|---|
| GPT-5.4 | 0.95 · 1 [1–1] | 0.94 · 1 [1–1] | 0.94 · 1 [1–1] | 0.99 · 8 [8–8] |
| GPT Sol | 0.98 · 1 [1–1] | 0.97 · 1 [1–1] | 0.96 · 1 [1–1] | 1.00 · 8 [8–8] |
| Gemini 3.1 | 0.87 · 2 [2–2] | 0.84 · 2 [2–3] | 0.79 · 3 [2–4] | 0.98 · 8 [8–8] |
| Gemini Carbon | 0.97 · 1 [1–1] | 0.96 · 1 [1–1] | 0.95 · 1 [1–1] | 1.00 · 8 [8–8] |
| Qwen3.5 | 0.77 · 3 [3–3] | 0.71 · 4 [3–5] | 0.65 · 5 [4–7] | 0.96 · 8 [8–8] |
| Qwen3.8 | 0.68 · 5 [4–5] | 0.63 · 6 [5–7] | 0.61 · 6 [5–8] | 0.92 · 8 [8–16] |
| Kimi K2.6 | 0.83 · 2 [2–3] | 0.76 · 3 [3–4] | 0.71 · 4 [3–5] | 0.96 · 8 [8–8] |
| Kimi K3.1 | 0.91 · 1 [1–2] | 0.92 · 1 [1–1] | 0.87 · 2 [2–2] | 0.98 · 8 [8–8] |

- Requests per point for ICC 0.90, the larger of 8 views and panorama: GPT-5.4 1, GPT Sol 1, Gemini 3.1 3, Gemini Carbon 1, Qwen3.5 5, Qwen3.8 6, Kimi K2.6 4, Kimi K3.1 2.
- A single-photo point score takes 8 requests per run. One run (8 requests) reaches 0.90 for all 8 models.
- The one-view column is one request per run too (single-run ICC, mean over models, 0.87; 8 views and panorama 0.83). But a view's score is not the point's score: it also carries what is particular to that view, so it varies more over points, which raises its ICC. So this column is not ranked against the whole-scene formats; RQ4 section 1 carries the same caveat for agreement between models.
- Single-run ICC ranges over models and inputs from 0.61 to 0.996.

## NA: reliability of one run, and requests needed

Cell: single-run ICC · requests per point for ICC 0.90 [95% bootstrap range].

| Model | one view (1 request per run) | 8 views (1 request per run) | panorama (1 request per run) | mean of 8 single photos (8 requests per run) |
|---|---|---|---|---|
| GPT-5.4 | 0.88 · 2 [1–2] | 0.87 · 2 [1–3] | 0.81 · 3 [2–4] | 0.97 · 8 [8–8] |
| GPT Sol | 0.91 · 1 [1–2] | 0.89 · 2 [1–2] | 0.86 · 2 [2–3] | 0.98 · 8 [8–8] |
| Gemini 3.1 | 0.60 · 7 [6–8] | 0.65 · 5 [4–9] | 0.51 · 9 [6–16] | 0.82 · 16 [16–32] |
| Gemini Carbon | 0.94 · 1 [1–1] | 0.91 · 1 [1–2] | 0.93 · 1 [1–2] | 0.98 · 8 [8–8] |
| Qwen3.5 | 0.60 · 7 [6–8] | 0.51 · 9 [7–13] | 0.49 · 10 [7–14] | 0.88 · 16 [8–16] |
| Qwen3.8 | 0.41 · 14 [11–17] | 0.32 · 20 [13–32] | 0.31 · 20 [15–30] | 0.77 · 24 [16–32] |
| Kimi K2.6 | 0.60 · 6 [5–8] | 0.59 · 7 [5–11] | 0.46 · 11 [7–21] | 0.87 · 16 [8–16] |
| Kimi K3.1 | 0.86 · 2 [2–2] | 0.86 · 2 [1–3] | 0.84 · 2 [2–4] | 0.97 · 8 [8–8] |

- Requests per point for ICC 0.90, the larger of 8 views and panorama: GPT-5.4 3, GPT Sol 2, Gemini 3.1 9, Gemini Carbon 1, Qwen3.5 10, Qwen3.8 20, Kimi K2.6 11, Kimi K3.1 2.
- A single-photo point score takes 8 requests per run. One run (8 requests) reaches 0.90 for GPT-5.4, GPT Sol, Gemini Carbon, and Kimi K3.1; the others need Gemini 3.1 16, Qwen3.5 16, Qwen3.8 24, and Kimi K2.6 16 requests.
- The one-view column is one request per run too (single-run ICC, mean over models, 0.73; 8 views and panorama 0.67). But a view's score is not the point's score: it also carries what is particular to that view, so it varies more over points, which raises its ICC. So this column is not ranked against the whole-scene formats; RQ4 section 1 carries the same caveat for agreement between models.
- Single-run ICC ranges over models and inputs from 0.31 to 0.985.

## At an equal number of requests: 8 per point

Reliability of a point score that takes 8 requests: one run of the 8 single photos (its single-run ICC, estimated from the 3 runs), or 8 runs of the 8 views or of the panorama (projected with Spearman–Brown, 8r / (1 + 7r), beyond the 3 observed runs).

| Model | PA single photos | PA 8 views (projected) | PA panorama (projected) | NA single photos | NA 8 views (projected) | NA panorama (projected) |
|---|---|---|---|---|---|---|
| GPT-5.4 | 0.99 | 0.99 | 0.99 | 0.97 | 0.98 | 0.97 |
| GPT Sol | 1.00 | 1.00 | 1.00 | 0.98 | 0.98 | 0.98 |
| Gemini 3.1 | 0.98 | 0.98 | 0.97 | 0.82 | 0.94 | 0.89 |
| Gemini Carbon | 1.00 | 0.99 | 0.99 | 0.98 | 0.99 | 0.99 |
| Qwen3.5 | 0.96 | 0.95 | 0.94 | 0.88 | 0.89 | 0.89 |
| Qwen3.8 | 0.92 | 0.93 | 0.93 | 0.77 | 0.79 | 0.78 |
| Kimi K2.6 | 0.96 | 0.96 | 0.95 | 0.87 | 0.92 | 0.87 |
| Kimi K3.1 | 0.98 | 0.99 | 0.98 | 0.97 | 0.98 | 0.98 |

- For PA the three formats are within 0.02 of each other for every model at 8 requests.
- For NA, at 8 requests, single photos fall behind the better whole-scene format for Gemini 3.1 (0.82 vs 0.94 with 8 views; difference -0.12 [-0.18, -0.07]) and Kimi K2.6 (0.87 vs 0.92 with 8 views; difference -0.04 [-0.09, -0.01]); both CIs lie below 0 (single photos minus the format, 95% paired bootstrap CI over points). For the other models the three formats are within 0.02 of each other.

## In tokens: what a point score costs

Mean tokens per point and run, from the token counts stored with every rating (a single-photo run = its 8 requests). Reasoning tokens are counted inside the output tokens.

| Model | Input: single photos | Input: 8 views | Input: panorama | Output: single photos | Output: 8 views | Output: panorama |
|---|---|---|---|---|---|---|
| GPT-5.4 | 12,504 | 10,253 | 2,837 | 4,466 | 697 | 624 |
| GPT Sol | 12,504 | 10,253 | 2,837 | 3,385 | 454 | 423 |
| Gemini 3.1 | 11,472 | 9,149 | 1,473 | 9,453 | 1,388 | 1,425 |
| Gemini Carbon | 11,712 | 9,193 | 1,502 | 19,694 | 2,812 | 2,622 |
| Qwen3.5 | 10,616 | 8,156 | 1,382 | 11,611 | 1,584 | 1,523 |
| Qwen3.8 | 11,456 | 8,702 | 2,504 | 8,411 | 1,247 | 1,152 |
| Kimi K2.6 | 13,688 | 11,424 | 3,125 | 16,310 | 2,241 | 2,129 |
| Kimi K3.1 | 14,376 | 11,537 | 3,211 | 4,701 | 635 | 602 |

- One single-photo run costs 1.20–1.32 times one 8-views run in input tokens, because the one 8-views request carries all 8 images, but 6.4–7.4 times in output tokens (8 answers against 1). Against the panorama the input ratio is 4.4–7.8: one panorama request costs 1.0–1.8 times the input of one single-photo request, so for the panorama the request count is roughly fair.

**Reliability for the money of one single-photo run.** The budget buys a fractional number of runs of 8 views or panorama (input tokens of one single-photo run / input tokens of one run of the format, or the same for input + output tokens counted alike), projected with Spearman–Brown. Cell: single photos minus the format [95% paired bootstrap CI over points]. 'Catches up': the output/input price ratio from which the format, bought with the same money, is at least as reliable as single photos.

*PA*

| Model | vs 8 views, equal input tokens | vs 8 views, equal input + output | 8 views catch up | vs panorama, equal input tokens | vs panorama, equal input + output | Panorama catches up |
|---|---|---|---|---|---|---|
| GPT-5.4 | +0.04 [+0.03, +0.05] | +0.03 [+0.02, +0.04] | above 132.1 | +0.00 [+0.00, +0.01] | +0.00 [-0.00, +0.00] | above 4.6 |
| GPT Sol | +0.02 [+0.02, +0.03] | +0.02 [+0.01, +0.02] | never | +0.00 [+0.00, +0.01] | +0.00 [+0.00, +0.01] | never |
| Gemini 3.1 | +0.11 [+0.08, +0.15] | +0.07 [+0.05, +0.09] | never | +0.01 [+0.00, +0.02] | +0.01 [+0.00, +0.02] | never |
| Gemini Carbon | +0.03 [+0.02, +0.04] | +0.01 [+0.01, +0.02] | never | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | never |
| Qwen3.5 | +0.19 [+0.16, +0.24] | +0.11 [+0.08, +0.14] | never | +0.02 [+0.01, +0.04] | +0.02 [+0.01, +0.04] | never |
| Qwen3.8 | +0.23 [+0.18, +0.28] | +0.14 [+0.11, +0.19] | above 195.0 | +0.04 [+0.02, +0.07] | +0.02 [+0.00, +0.05] | above 68.4 |
| Kimi K2.6 | +0.17 [+0.13, +0.22] | +0.09 [+0.06, +0.12] | never | +0.05 [+0.03, +0.07] | +0.03 [+0.01, +0.05] | never |
| Kimi K3.1 | +0.05 [+0.04, +0.06] | +0.04 [+0.03, +0.05] | above 29.3 | +0.01 [+0.01, +0.02] | +0.01 [+0.01, +0.02] | never |

*NA*

| Model | vs 8 views, equal input tokens | vs 8 views, equal input + output | 8 views catch up | vs panorama, equal input tokens | vs panorama, equal input + output | Panorama catches up |
|---|---|---|---|---|---|---|
| GPT-5.4 | +0.08 [+0.05, +0.13] | +0.06 [+0.04, +0.10] | above 43.1 | +0.02 [+0.01, +0.04] | +0.02 [+0.01, +0.03] | never |
| GPT Sol | +0.07 [+0.05, +0.11] | +0.06 [+0.04, +0.09] | above 233.2 | +0.02 [+0.01, +0.03] | +0.02 [+0.00, +0.03] | never |
| Gemini 3.1 | +0.12 [+0.04, +0.23] | +0.04 [-0.04, +0.12] | above 1.9 | -0.07 [-0.14, +0.01] | -0.06 [-0.14, +0.02] | at any ratio |
| Gemini Carbon | +0.06 [+0.04, +0.08] | +0.02 [+0.01, +0.03] | above 19.8 | -0.01 [-0.01, -0.00] | -0.01 [-0.01, -0.00] | at any ratio |
| Qwen3.5 | +0.31 [+0.24, +0.39] | +0.18 [+0.12, +0.25] | above 91.0 | -0.00 [-0.05, +0.04] | -0.00 [-0.05, +0.04] | at any ratio |
| Qwen3.8 | +0.39 [+0.29, +0.49] | +0.29 [+0.19, +0.39] | never | +0.10 [+0.01, +0.19] | +0.06 [-0.03, +0.15] | never |
| Kimi K2.6 | +0.24 [+0.17, +0.34] | +0.12 [+0.06, +0.19] | above 8.0 | +0.08 [+0.03, +0.18] | +0.04 [+0.00, +0.13] | never |
| Kimi K3.1 | +0.09 [+0.05, +0.15] | +0.07 [+0.04, +0.12] | above 31.9 | +0.01 [-0.00, +0.04] | +0.01 [-0.01, +0.03] | above 4.7 |

- At equal input tokens single photos are the more reliable against 8 views for every model: PA by +0.02 to +0.23 (CI above 0 for 8/8 models), NA by +0.06 to +0.39 (8/8). With output tokens counted alike, the lead shrinks but holds: PA +0.01 to +0.14 (8/8 CIs above 0), NA +0.02 to +0.29 (7/8).
- Money lies between the two and depends on each provider's output/input price ratio, which the repo does not hold; the 'catches up' columns let a reader plug in a provider's own ratio. PA: 8 views never catch up for 5 of 8 models, and for the others only above a ratio of 29.3–195.0; NA: 8 views never catch up for 1 of 8 models, and for the others only above a ratio of 1.9–233.2 (lowest: Gemini 3.1 1.9 and Kimi K2.6 8.0).
- Panorama: for PA single photos are the more reliable at equal input tokens for 8/8 models, by small margins (+0.002 to +0.046; CI above 0 for 8/8). For NA the order depends on the model: the panorama is ahead at any price ratio for Gemini 3.1, Gemini Carbon, and Qwen3.5; single photos at any ratio for GPT-5.4, GPT Sol, Qwen3.8, and Kimi K2.6; the panorama catches up for Kimi K3.1 (above 4.7). These orders follow the estimates; at equal input tokens the paired CI includes 0 for Gemini 3.1, Qwen3.5, and Kimi K3.1, so for them the order is open.
- So the comparison depends on the unit. Counted in requests, the formats are within 0.02 of each other for PA; counted in tokens, single photos are the more reliable against 8 views, because one 8-views request costs almost as much input as 8 single-photo requests. Requests are the right unit for rate limits and the number of calls; tokens, for money.

## Do the runs behave as the projection assumes?

For one run against the mean of the other two, the observed correlation matches the Spearman–Brown prediction within 0.007 in all 96 model × score × input cases (PA, NA and net; mean difference 0.001). So the 3 runs behave as interchangeable measurements, which the projection assumes. Whether this holds beyond 3 runs cannot be tested: the data is final, so RQ3 rests on the 3 runs plus this projection.

- The 95% range for 'one view' resamples the same points for all 8 directions together (12-03 check; before, each direction drew its own sample, which made some ranges too narrow).

## How much one point moves between runs

Run-to-run SD of a point's score (mean over points), and the share of points whose score moves by 3+ points between runs.

| Model | PA single photo | PA 8 views | PA panorama | NA single photo | NA 8 views | NA panorama |
|---|---|---|---|---|---|---|
| GPT-5.4 | 0.38 (0%) | 0.95 (14%) | 0.88 (11%) | 0.17 (0%) | 0.43 (0%) | 0.39 (0%) |
| GPT Sol | 0.22 (0%) | 0.58 (2%) | 0.60 (2%) | 0.11 (0%) | 0.29 (0%) | 0.27 (0%) |
| Gemini 3.1 | 0.64 (0%) | 1.96 (57%) | 2.00 (57%) | 0.39 (0%) | 0.49 (3%) | 0.52 (3%) |
| Gemini Carbon | 0.22 (0%) | 0.62 (1%) | 0.62 (2%) | 0.11 (0%) | 0.23 (0%) | 0.21 (0%) |
| Qwen3.5 | 0.70 (2%) | 2.10 (64%) | 1.94 (60%) | 0.57 (1%) | 1.46 (37%) | 1.28 (30%) |
| Qwen3.8 | 0.68 (2%) | 1.86 (59%) | 1.76 (54%) | 0.48 (0%) | 1.38 (37%) | 1.34 (34%) |
| Kimi K2.6 | 0.57 (0%) | 1.73 (55%) | 1.65 (48%) | 0.29 (0%) | 0.82 (9%) | 0.70 (5%) |
| Kimi K3.1 | 0.41 (0%) | 1.00 (14%) | 1.06 (19%) | 0.20 (0%) | 0.39 (1%) | 0.33 (0%) |

- Run noise belongs to the model rather than the point (11-30 finding), so re-running only 'unstable' points does not help.

## Step 2 changes (2026-12-03)

- Reliability is counted per request: one view, one 8-views request, one panorama request; the mean of 8 single photos is 8 requests per run, and its requests are 8 × its runs.
- New: the comparison at an equal number of requests (8 per point).
- The table shows the 0.90 target only (the 0.80 counts stay in `runs_needed.csv`).

## Files behind these numbers

- `output/results/rq3_runs/runs_needed.csv` (single-run ICC, runs and requests needed, reliability at 8 requests, projection check; `scripts/runs_needed.py`)
- `output/results/rq3_runs/format_cost.csv` (tokens per point and run, reliability at equal tokens with paired CIs, break-even price ratio; `scripts/format_cost.py`)
- `output/results/rq3_runs/format_cost.txt` (the same, printed)
- `output/results/rq3_runs/run_variation_table.csv` (run-to-run spread per model, input and score; `scripts/run_variation_table.py`)
