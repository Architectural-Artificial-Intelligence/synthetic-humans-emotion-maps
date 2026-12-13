# Amendment 1 (2026-12-07): reporting only; no rule, feature, model, or resample changed

RULES.md (sha256 5558d0f1…) stays as fixed. These changes came after the first numbers were seen, so they are listed here.

1. **NA share of the gap explained: removed.**
   - The raw NA gap is about zero: median −0.12 PANAS points, clear of zero in 1 of 8 models.
   - So a share of it (−252% to +518% by model) means nothing.
   - The NA parts in PANAS points stay. The PA share stays.
2. **Expectations vs results: a table was added (SCENE_RESULTS.md section 8).**
   - It shows, side by side, the four expectations named in RULES.md, the panorama result with its sensitivity counts, and the single-photo result.
   - Nothing was recomputed for it.
3. **Feature files now store full precision (17 significant digits).** Before, they stored 6 decimals.
   - No printed number changed.
   - The class shares in pano_segmentation.csv keep their 6 decimals. scripts/scene_recheck.py shows that full-precision shares from the label maps move the M1 estimates by at most 8e-6 PANAS points.
4. **Hand check of the 40 greenery-word hits: recorded in words_check_judged.csv.**
   - The analysis now reads that file to print the precision line.
   - It also checks that the sample is the same one.
5. **Brightness → PA (−1.80 per +0.1 luma, 8 of 8): kept in the results file only.**
   - This effect holds with sky fixed, and sky and brightness correlate at 0.71.
   - The camera's auto-exposure also shapes image brightness.
   - So it is a conditional pattern, not a finding about light, and it is not used in the chapter text.
