# Ofir's glass marks in the plan lines (built 2026-12-09)

Built by `scripts/ofir_glass.py` (method in its docstring) from the 12-08 renders in `ofir/` and Ofir's
marked copies in `D15/fromOfir/`. The `.npz` files hold wall, glass, other (and tree) segments in plan cm,
unturned, in the same layout as `map_check.geometry()`; `changes.csv` lists every piece that changed.
The map scripts still read the DXF glass; switching them to these files is a separate step.

Settings: R = 2 px, MIN_RUN = 12 px, SHORT_SHARE = 0.7, COVER = 5 px, facade bands 0.5 deg and 30 cm.

Lengths are facade metres: parallel lines within 30 cm (two wall faces, a window drawn as several lines,
a line drawn twice) count once. 'Opening closed' is new glass farther than 30 cm from any old wall or
glass line, so it blocks where nothing was drawn as a barrier before. The two 'to glass' columns overlap
where one facade had both kinds of line, so together they exceed the growth in glass.
map_check blocks with walls only (walk_open) or with walls and glass (walk_closed), so wall to glass, thin line
to glass, and glass to wall may all shift the map check once the map scripts read these files.

| Plan | Glass before (m) | Glass now (m) | Wall to glass (m) | Thin line to glass (m) | of which opening closed (m) | Glass to wall (m) | New glass on Ofir's blue | Ofir's blue on new glass |
|---|---|---|---|---|---|---|---|---|
| Yaakov garden | 65 | 646 | 341 | 541 | 185 | 21 | 99.8% | 99.8% |
| Louis hall, ground floor | 68 | 335 | 267 | 237 | 10 | 18 | 99.4% | 99.7% |
| Second floor | 12 | 270 | 207 | 202 | 0 | 0 | 99.3% | 99.9% |
| Louis balcony | 55 | 347 | 207 | 262 | 40 | 0 | 99.7% | 98.6% |
| Sela hall (not marked, file identical) | 0 | 0 | 0 | 0 | 0 | 0 | - | - |

Gate: the 12-08 render rebuilt from the DXF lines differs from the file Ofir received in 0, 0, 0, 0, 0 px (garden to Sela hall).
Ground floor front facing Culture Square (wall line at y = -7234 cm): 43.5 m glass now.

Check overlays (`output/chapter/glass_ofir_check_2026-12-09/*_mismatch.png`): blue = new glass,
orange = new glass with no blue under it in Ofir's image, red = Ofir's blue with no new glass within
5 px. The misses are stroke edges (Ofir's strokes are wider than ours in places) and pairs of
drawn lines closer than 2 px (5 to 11 cm), which both follow Ofir's colour. The sample-point dots are
left out of the check: their soft edges read as blue in both images, and no changed piece lies in a dot.

Inputs (sha256, first 16):
- Fig1_1_Yaakov_garden: base 53824f7c2018158c, marked 617d7928d3b5d5ba
- Fig1_2_Louis_hall_ground_floor: base 59da9b460cec200f, marked 2b69d26974183622
- Fig1_3_Second_floor: base d3e8525add8b6d05, marked 0b6b8036e2a4a99f
- Fig1_4_Louis_balcony: base a703322dcdcfbcec, marked 21c1eb64419a3745
- Fig1_5_Sela_hall: base e0ade5a60f344407, marked e0ade5a60f344407
