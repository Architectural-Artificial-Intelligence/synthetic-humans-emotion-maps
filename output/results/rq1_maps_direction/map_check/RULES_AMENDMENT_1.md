# Amendment 1 to the rules (2026-12-05)

The user asked for this change ("dont include wall and glass spots", then chose to drop the wall and glass test).

**When it was made**
- After the plans-only step. That step reads plans and spot positions, and no scores.
- Before any score-based test ran.
- The disagreement values (RULES.md sections 1 and 2) were already computed. This change does not affect them.

**What changes**

1. **Tests G and W are dropped.** The check no longer counts or uses spots that have a wall or glass between them and a nearby spot. The plans-only counts were removed from the outputs.
2. **Test S alone decides.** It runs in each tested area, at all rated spots of the area:
   - it compares "walking, glass closed" (colour goes around walls and glass) against the area mean;
   - the scoring is unchanged from RULES.md 3.6: a pass needs a gain of at least 0.10 in at least 6 of the 8 AIs.
3. **Shading** appears in an area if test S passes there. It no longer also needs test W.
4. **Walls become a drawing rule.** Colour still stops at walls and glass, but this is no longer a tested result. The abstract should drop or reword "bounded by walls" and "interpolated along circulation paths rather than through walls" as a drawing choice. This departs from the panel's verdict item 5, which made shading depend on walking distance beating the straight line.
5. **NA** goes through test S alone. It never shades the main map. If it passes in an area, that area gets a separate NA panel in the supplement.
6. **The edge** (a clarification of RULES.md 3.11): the usual spacing is the median straight-line distance from each rated spot to its nearest rated neighbour in the area. Shading reaches cells whose walking distance (glass closed) to the nearest rated spot is at most this spacing.

**Everything else stays:** RULES.md sections 1, 2, 3.2 to 3.6, 3.11 (apart from point 6 above), 4, and 5.

**Outcomes now**

| Test S in an area | Main map in that area |
|---|---|
| passes | dots and PA shading |
| fails | dots only |

Sela hall and the Louis balcony show dots only in every case. The supplement maps (8 views and single photos) show dots only.
