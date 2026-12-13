# Rules for the map check and the disagreement marks

Written on 2026-12-05, before any per-spot disagreement value or check result was computed. These rules are fixed and stay the same once results are seen.

- The thresholds are also in `rules.json`. The scripts read them from there.
- `RULES.sha256.txt` holds this file's fingerprint and the time it was saved.
- The rules follow the panel's "staged B" verdict (`../map_method_panel/ROUND2.md`).

## In short

- The main map uses the panorama ratings. The panorama is closest to how people take in a place: the whole surround at once. The 8-view and single-photo maps go in the supplement.
- Each dot shows how its spot compares with the rest of the complex. The gold fill shows PA and the purple ring shows NA.
- Marks show how much the 8 AIs disagree about that comparison. There are three levels: none, some, and strong. The cut-offs are 0.5 and 1.0, the same for PA and NA.
- Shading (colour between the dots) appears only if the hide-one-dot check passes. Otherwise the maps show dots only.

## 1. The score at each spot (all three formats)

1. For each AI and format, a spot's PA (or NA) is the mean of the AI's valid ratings over the 3 runs. For single photos this pools the 8 views and the 3 runs (`scripts/basis.py`, `point_means`).
2. The spots are the 223 rated spots on the plans. J4 has a position but no rating under its own code, so it is not drawn.
3. For each AI and format, each spot's score becomes a z-score. This is the score minus the AI's mean over the 223 spots, divided by the AI's SD over the 223 spots (n − 1). It removes the level differences between AIs.
4. A spot's map value, its consensus, is the mean of the 8 AIs' z-scores.
5. A spot's disagreement is the SD (n − 1) of the 8 AIs' z-scores there.
6. If an AI has no rating at a spot, the spot uses the AIs that do. The results file reports how often this happens.

## 2. Disagreement marks (all three formats, PA and NA alike)

| Disagreement (SD of the 8 z-scores) | Label | PA mark (lines in the gold) | NA mark (dashed circles around the dot) |
|---|---|---|---|
| below 0.5 | agree | none | none |
| 0.5 up to 1.0 | some | single lines | one dashed circle |
| 1.0 or more | strong | crossed lines | two dashed circles |

- **Why 1.0:** at 1.0 the AIs differ at a spot as much as spots across the complex differ from one another. That is also about the spread expected if the 8 AIs' answers were unrelated. 0.5 is half of that.
- **What the marks describe:** disagreement about how a spot compares with the rest of the complex. They do not show disagreement about the raw score, because the z-scores remove the level gaps between AIs.
- **The same cut-offs for PA and NA:** the AIs agree less on NA (on the panorama, rank agreement is about 0.50 for NA against 0.82 for PA). So NA will carry more marks than PA. That is a result, and the cut-offs stay.
- **Lines in the shading:** where shading is drawn, each patch of shading takes its PA lines from its nearest dot, measured by the shading's own distance (section 3.11).
- **Single-photo caption:** single photos look more agreed partly because each spot averages 8 asks. The caption of the single-photo supplement map says so.

## 3. The hide-one-dot check (panorama only)

### 3.1 What it asks

Can colour between the dots be trusted? Each spot is hidden in turn and guessed from the others. Two things must hold:
- the guess the shading would draw beats the plain area mean;
- walking around walls beats the straight line.

### 3.2 Where

- Tested: Yaakov garden (98 spots), Louis hall ground floor (58), and Second floor (39 rated).
- Sela hall (9) and the Louis balcony (19) get no shading, whatever the result.

### 3.3 Data

- Each AI on its own, with its panorama spot scores (3-run means, section 1 step 1). A ratio of errors decides, so each AI's scale cancels.
- The consensus is also tested. It is for information only and does not decide.
- No p-values. The margin and the count of AIs decide, as the panel asked.

### 3.4 Distances

All distances come from one grid per area: the grid the maps use.
- The map frame is the rated spots' bounding box plus 12% of its longer side on every side.
- The longer side of the frame has 900 cells.
- Plan walls and glass are drawn one cell thick, then thickened by one cell.
- Distances are in cm.

There are three kinds of distance:
- **straight:** grid distance with nothing in the way;
- **walking, glass closed:** grid distance around walls and glass;
- **walking, glass open:** grid distance around walls only.

All three use the same grid, so grid error favours none of them. A spot drawn on a wall line starts from the nearest free cell, as in the current maps.

### 3.5 Guesses (each spot hidden in turn)

- Spots less than 1 m apart are hidden together. On the current plans this applies only to L9 and N4, which share one position.
- **Area mean:** the mean of the other rated spots in the same area.
- **Straight, walking (glass closed), and walking (glass open):** a weighted mean of the other rated spots in the same area.
  - Weight = 1/d², with d in cm and no offset.
  - A spot that no path reaches gets weight 0.
  - Distances below 10 cm count as 10 cm.
- If no other spot can be reached, the guess is the area mean. The results file reports how many spots this affects.

### 3.6 Scoring

- The miss at a spot is |guess − actual score|.
- A method's typical miss over a set of spots is its mean miss.
- Every method is scored on the same spots.
- The gain of method A over method B is 1 − (typical miss of A) / (typical miss of B).
- **A wins** if its gain is at least 0.10 in at least 6 of the 8 AIs. In plain words, it cuts the typical miss by at least a tenth for at least 6 AIs.

### 3.7 Separated spots (counted from the plans before any score is used)

- For each rated spot, take its 4 nearest rated spots in the same area by straight distance. All spots tied at the 4th distance are included. Pairs less than 1 m apart are skipped.
- A pair is **wall-separated** if walking with glass open is at least 1.5 × the straight distance, or there is no path.
- A pair is **glass-separated** if it is not wall-separated, and walking with glass closed is at least 1.5 × the straight distance or has no path.
- A spot is wall-separated (or glass-separated) if at least one of its pairs is.
- A comparison can be tested only if its group has at least 20 spots, pooled over the three tested areas.
- The counts are saved before any test runs.

### 3.8 The three tests, in order

Each test runs for PA, then for NA.

**Test G (glass).** It runs only if there are at least 20 glass-separated spots. At those spots it compares walking with glass open against walking with glass closed.
- If glass open wins, the shading may pass through glass but stops at solid walls.
- If glass closed wins, there is no clear winner, or there are too few spots, glass stops the shading. The text says which of these happened.

The result fixes the **drawn distance**: walking with glass open if glass open won, otherwise walking with glass closed. Test S and the drawing both use it.

**Test W (walls).** It runs only if there are at least 20 wall-separated spots. At those spots it compares walking with glass open against straight. Solid walls are the only difference between the two.
- If walking wins, walls matter and "bounded by walls" stays as a tested result.
- If straight wins, there is no clear winner, or there are too few spots:
  - no map gets shading, and the maps show dots only;
  - "bounded by walls" goes from the abstract;
  - the text reports the result.

**Test S (surface, per area).** At all rated spots of the area, it compares the drawn distance against the area mean.
- Pass: shading in that area, if test W passed.
- Fail: dots only in that area.

### 3.9 NA

NA goes through the same three tests and keeps its own results. NA never shades the main map, because the ring already carries NA. If NA passes W and S in an area, a separate NA shading panel for that area goes in the supplement.

### 3.10 Every outcome

| Test W | Test S in an area | Main map in that area |
|---|---|---|
| walls win | passes | dots and PA shading |
| walls win | fails | dots only |
| straight wins, tie, or too few spots | any | dots only |

- Sela hall and the Louis balcony show dots only in every case.
- The supplement maps (8 views and single photos) show dots only, because the check runs on the panorama alone.

### 3.11 How the shading is drawn, if it passes

- **Colour:** the weighted mean (drawn distance, weight 1/d²) of the spots' consensus PA, on the dots' own gold scale, at constant strength. There is no fade.
- **Edge:** colour reaches only cells whose drawn distance to the nearest rated spot is at most the area's usual spacing. The usual spacing is the median straight distance from a spot to its nearest neighbour in that area: about 10.8 m in the garden, 7.9 m in Louis hall, and 7.1 m on the Second floor. The edge is crisp.
- **Barriers:** colour never crosses a wall. It never crosses glass either, unless test G opened it.
- **Dots:** each dot keeps a white collar, so it stands apart from the shading.

## 4. The maps

- The panorama map is the main map. The 8-view and single-photo maps are in the supplement.
- There are no triangles, no glow, no slices, and no compass direction.
- **Colours:**
  - gold runs from #FFF3D1 to #DD7A00;
  - the purple ring is unchanged;
  - z runs from −1.5 to +1.5, clipped at both ends;
  - all areas and formats share one range.
- **Legend:**
  - "Gold = PA, compared with elsewhere in the complex";
  - "Purple ring = NA: thin and pale = less, thick and dark = more";
  - the disagreement key;
  - walls;
  - "White = no photo spot close enough";
  - a scale bar.
- The old maps stay where they are, for before-and-after.

## 5. Stop date

If the check and its review are not finished by the end of 9 December 2026, the 15 December version uses dots only and never the old glow.
