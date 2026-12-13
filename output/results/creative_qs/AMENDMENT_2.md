# Amendment 2 (2026-12-07): one exploratory check and three text decisions, after the first numbers

**E1 (exploratory, not in RULES.md): M1 refitted without brightness**, in both formats (scripts/scene_exploratory.py → EXPLORATORY_no_brightness.md).
- The reason: across the 223 points, sky and brightness correlate at 0.71 (feature diagnostics), and their parts of the garden gap nearly cancel (+2.78 and −2.25).

Panorama results:
- **Sky → PA fades** without brightness: from +1.29 (7 of 8) to +0.32 (0 of 8). The panorama can't separate sky from image brightness, so the text gives no number for sky in the panorama.
- **Greenery → NA is unchanged**: −0.29 (7 of 8) with brightness, −0.28 (7 of 8) without.

Single-photo results:
- **Sky → PA holds**: +0.59 (8 of 8) with brightness, +0.54 (8 of 8) without.
- **Greenery → PA holds**: +0.61 (6 of 8) with brightness, +0.73 (7 of 8) without.
- **Greenery → NA holds**: −0.31 (8 of 8) with brightness, −0.22 (7 of 8) without.
- **Sky → NA holds**: −0.11 (8 of 8) with brightness, −0.15 (8 of 8) without.

**Text decisions**
1. **Model disagreement (Q10) is not in the chapter text.**
   - NA sits near the floor of its scale (RQ1 §2b), and greener points have lower NA.
   - So "the models agree more about NA where there is more greenery" may only reflect the floor squeezing the spread. That is not tested here.
   - The plain garden–building difference in NA disagreement is small (+0.03 SD units). The +0.26 in SCENE_RESULTS.md section 6 holds only with the features held fixed.
   - Section 6 stays in the results file with this caveat.
2. **Brightness is called "image brightness, which the camera's exposure partly evens out"** wherever it appears in the text.
3. **"No clear link" is used for greenery → PA in the panorama.** The median is −0.09, but the models range from −0.50 to +0.47.
