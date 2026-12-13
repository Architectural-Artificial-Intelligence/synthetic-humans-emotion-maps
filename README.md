# Emotion maps of built space: code and ratings

Code, model ratings, and result files for the chapter *Emotion Maps of Built Urban and Architectural Space: Vision-Language Models Chart Positive and Negative Affect* (Yaswanth Alla, Ofir Glassman, Neta Ben-David, Haya Brama, Jonathan Dortheimer).

Eight vision-language models rate 360° photographs of a cultural complex in Tel Aviv on the PANAS scale. Each model rates every point three times in each of three image formats. The analyses use the 223 points that lie on the plans.

## Folders

| Folder | Contents |
|---|---|
| `index.js`, `converter*.js`, `gpt.js`, `csv.js` | Stitch the 360° photographs, cut the eight views, and hold the prompts |
| `scripts/batch.js` | Builds, sends, and collects the requests |
| `scripts/` | Analyses and maps (Python) |
| `data/runs/results_*` | Every rating: 20 items, PA, NA, explanation, and token counts, one CSV per model, format, and run |
| `data/runs/batches*` | Prompt and image list of each format and run |
| `data/site/` | Plans used for the maps, and the wall and glass lines |
| `supplement/` | Supplementary material of the chapter: `Supplement.pdf`, its figures (S1 to S15), and tables |
| `output/results/` | Result files behind the chapter's numbers |

Format names in the files: `v2` is single photos, `spot8` is the eight views in one request, and `pano` is the panorama. No suffix means run 1; `_run2` and `_run3` are the repeats.

Place names in the files: "Yaakov garden" is Culture Square including Yaakov Garden, and "Louis" is Lowy.

## Where each result comes from

| Chapter | Script | Result file in `output/results/` |
|---|---|---|
| Spatial coherence (RQ1) | `map_coherence.py`, `moran_reliability.py` | `rq1_maps_direction/map_coherence*.csv` |
| PA against NA (RQ1) | `pa_na_correlation.py` | `rq1_maps_direction/pa_na_correlation.csv` |
| Viewing direction (RQ1) | `direction_effect.py` | `rq1_maps_direction/direction_*.csv` |
| Written map rules and hide-one-point check | `map_check_ofir.py` | `rq1_maps_direction/map_check/RULES.md`, `RULES_AMENDMENT_1.md`, `rules.json`; results in `map_check_ofir_2026-12-09/` |
| Check on the map model alone | `carbon_switch_numbers.py` | `rq1_maps_direction/carbon_switch_2026-12-11/` |
| Figs. 4 to 8, emotion maps | `affect_maps_darker.py` | `rq1_maps_direction/affect_maps_darker_2026-12-12/` |
| Format shift (RQ2) | `format_effect.py`, `format_by_space.py` | `rq2_format/` |
| Why some points shift more (RQ2) | `format_shift_regression.py` | `rq2_format/format_shift_regression.txt` |
| Runs needed and cost (RQ3) | `runs_needed.py`, `format_cost.py` | `rq3_runs/` |
| Agreement between models (RQ4) | `rq2_agreement.py`, `model_agreement.py`, `one_view_agreement.py`, `agreement_by_area.py`, `icc_matrix_v3.py` | `rq4_agreement/` |
| Themes in the explanations (RQ4) | `model_reasoning.py` (the 15-theme dictionary is `THEMES`) | `rq4_agreement/model_reasoning/` |
| Scene features (RQ4) | `pano_segment.py`, `rq3_segment.py`, `scene_features.py`, `scene_analysis.py` | `creative_qs/` (`RULES.md`, the two amendments, `SCENE_RESULTS.md`) |
| Supplement | `supplement_chapter.py` | written to `output/supplement/` |

`RQ1_results.md` to `RQ4_results.md` describe the results and robustness checks in words.

## Running the analyses

```bash
pip install -r requirements.txt
python scripts/map_coherence.py
```

The analyses read the rating files and call no model. Scripts overwrite their own result files. On Windows, set `PYTHONUTF8=1` first, because some scripts print symbols and Hebrew point names.

## Sending new requests

This costs money and needs API keys (see `.env.example`) and the photographs. `scripts/batch.js` starts with a list of its commands.

```bash
npm install
node scripts/batch.js build
```

## Not included

- The photographs, because they show passers-by. The scripts that read images (`pano_segment.py`, `rq3_segment.py`, `scene_features.py`, `sample_panoramas.py`) need them, but their outputs are here, except the figure of sample panoramas.
- The providers' full raw responses, because of their size.

## Licence

The code is under the MIT licence (see `LICENSE`). The licence does not cover the plans in `data/site/`.
