"""
Architectural PANAS heatmap renderer.

Pipeline:
1. Parse DXF files to extract wall geometry and measurement point coordinates
2. Match location codes (A1, B1, א1 …) from GRID NAMES layer to GRID POINTS
3. Load PANAS scores from CSVs, average across viewing directions
4. Rasterize walls onto a grid
5. Compute geodesic (wall-aware) distances from each measurement point
6. Blend scores via inverse-distance weighting
7. Render heatmap overlaid on the floor plan for each floor × emotion

Usage:
    python heatmap.py
    python heatmap.py --floor louis_hall --emotion excited
    python heatmap.py --floor all --emotion all --outdir output/results/rq1_maps_direction/heatmaps
"""

import argparse
from pathlib import Path
from heapq import heappush, heappop

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
import ezdxf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DXF_DIR = Path("data/site/dxf")
CSV_DIR = Path("data/first_campaign/llm_output")
OUT_DIR = Path("output/results/rq1_maps_direction/heatmaps")

FLOORS = {
    # "louis_hall": "louis.dxf",
    # "offices_2nd_floor": "offices.dxf",
    # "upper_louis_balcony": "louis upper.dxf",
    # "zukker":"sela_hall.dxf",
    "offices": "offices.dxf",
    "yaakov": "yaakov.dxf",
}

WALL_LAYERS = {
    "A_WALL", "A_WALL_PRTN", "A_WALL_CMU", "A_WALL_WOOD",
    "A_WALL_STON", "A_WALL_CRM", "A_WALL_EXIST",
    "A_WALL_PAHT", "A_WALL_STON_COR",
    "WALLS NEW",
    "WALLS AND BLOCK",  # yaakov.dxf's wall layer
}

# yaakov.dxf keeps both the POINT and MTEXT grid-name entities on a single
# "POINTS" layer instead of splitting them like the older floor plans do.
GRID_POINT_LAYERS = {"GRID POINTS", "GRID OUTSIDE POINT", "POINTS"}
GRID_NAME_LAYERS = {"GRID NAMES", "OUTSIDE NAMES GRID", "POINTS"}

PA_EMOTIONS = [
    "interested", "excited", "strong", "enthusiastic", "proud",
    "alert", "inspired", "determined", "attentive", "active",
]
NA_EMOTIONS = [
    "distressed", "upset", "guilty", "scared", "hostile",
    "irritable", "ashamed", "nervous", "jittery", "afraid",
]
ALL_EMOTIONS = PA_EMOTIONS + NA_EMOTIONS
COMPOSITE = {
    "positive_affect": PA_EMOTIONS,
    "negative_affect": NA_EMOTIONS,
    "pa_minus_na": None,  # PA sum − NA sum; empirically 0–40 (all locations PA > NA)
}

HEATMAP_ALPHA = 0.55
IDW_POWER = 2   # inverse-distance weighting exponent

# Different DXF sources draw at wildly different native scales (e.g. yaakov.dxf's
# whole floor plan spans ~200 units where offices.dxf spans ~8000), so grid
# resolution is chosen per floor to target a roughly constant working-grid size
# instead of a fixed mm/pixel value that only makes sense at one scale.
TARGET_GRID_PX = 700  # long axis of the rasterized grid, in pixels


def resolution_for_bounds(bounds):
    xmin, ymin, xmax, ymax = bounds
    span = max(xmax - xmin, ymax - ymin)
    return span / TARGET_GRID_PX

# Custom thermal colormaps (white low → saturated high); heat_wr is used by default
def _make_cmaps():
    specs = [
        ("heat_wr",   ["#ffffff", "#ffffcc", "#ffdd00", "#ff8800", "#dd0000"]),
        ("heat_wb",   ["#ffffff", "#cce5ff", "#66aaff", "#0044cc", "#000088"]),
        ("heat_wg",   ["#ffffff", "#ccffcc", "#66dd66", "#009900", "#004400"]),
        ("heat_wpur", ["#ffffff", "#e8d0ff", "#bb66ff", "#7700cc", "#330066"]),
        ("heat_wteal",["#ffffff", "#ccffff", "#00cccc", "#007777", "#003333"]),
        ("heat_wbr",  ["#ffffff", "#fff0cc", "#ddaa55", "#aa5500", "#552200"]),
    ]
    return {name: LinearSegmentedColormap.from_list(name, colors) for name, colors in specs}

_CMAPS = _make_cmaps()
DEFAULT_CMAP = "heat_wr"


# ---------------------------------------------------------------------------
# DXF parsing
# ---------------------------------------------------------------------------

def _collect_lines_from_entity(entity):
    """Yield (x0,y0,x1,y1) segments from LINE, LWPOLYLINE, POLYLINE, ARC."""
    import math
    t = entity.dxftype()
    if t == "LINE":
        s, e = entity.dxf.start, entity.dxf.end
        yield (s.x, s.y, e.x, e.y)
    elif t == "ARC":
        cx, cy = entity.dxf.center.x, entity.dxf.center.y
        r = entity.dxf.radius
        a0 = math.radians(entity.dxf.start_angle)
        a1 = math.radians(entity.dxf.end_angle)
        if a1 <= a0:
            a1 += 2 * math.pi
        n = max(8, int((a1 - a0) * r / 50))  # ~50mm chord length
        angles = [a0 + (a1 - a0) * i / n for i in range(n + 1)]
        pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
        for i in range(len(pts) - 1):
            yield (pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
    elif t == "LWPOLYLINE":
        pts = list(entity.get_points())
        for i in range(len(pts) - 1):
            yield (pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if entity.closed and len(pts) > 1:
            yield (pts[-1][0], pts[-1][1], pts[0][0], pts[0][1])
    elif t == "POLYLINE":
        verts = [v.dxf.location for v in entity.vertices]
        for i in range(len(verts) - 1):
            yield (verts[i].x, verts[i].y, verts[i + 1].x, verts[i + 1].y)
        if entity.is_closed and len(verts) > 1:
            yield (verts[-1].x, verts[-1].y, verts[0].x, verts[0].y)


def parse_dxf(dxf_path):
    """
    Returns:
        wall_segments : list of (x0,y0,x1,y1)
        points        : dict {location_code: (x, y)}
    """
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()

    wall_segments = []
    grid_points = []   # list of (x, y)
    grid_names = []    # list of (code, x, y)

    for entity in msp:
        layer = entity.dxf.layer

        # Wall geometry
        if layer in WALL_LAYERS:
            wall_segments.extend(_collect_lines_from_entity(entity))

        # Grid point locations
        if layer in GRID_POINT_LAYERS and entity.dxftype() == "POINT":
            loc = entity.dxf.location
            grid_points.append((loc.x, loc.y))

        # Grid names (location codes with approximate positions)
        if layer in GRID_NAME_LAYERS and entity.dxftype() == "MTEXT":
            code = entity.plain_text().strip()
            ins = entity.dxf.insert
            grid_names.append((code, ins.x, ins.y))

    # Match each name label to the nearest grid point
    points = {}
    if grid_points and grid_names:
        gp = np.array(grid_points)
        for code, nx, ny in grid_names:
            dists = np.hypot(gp[:, 0] - nx, gp[:, 1] - ny)
            idx = int(np.argmin(dists))
            points[code] = (gp[idx, 0], gp[idx, 1])

    return wall_segments, points


# ---------------------------------------------------------------------------
# PANAS data loading
# ---------------------------------------------------------------------------

def load_panas(csv_dir: Path, exclude_lookup: bool = False):
    """
    Returns dict: {location_code: {emotion: mean_score, ...}}
    Averages across all viewing directions per location.
    If exclude_lookup is True, directions ending in '-up' are excluded.
    """
    import csv

    scores = {}
    for csv_path in sorted(csv_dir.glob("*_panas.csv")):
        if csv_path.stem == "all_images_panas":
            continue
        # Derive location code from filename  e.g. "A1_panas.csv" -> "A1"
        code = csv_path.stem.replace("_panas", "")

        emotion_accum = {e: [] for e in ALL_EMOTIONS}

        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Skip summary/blank rows
                direction = (row.get("direction") or "").strip().lower()
                if not direction or direction in ("", "average", "summary"):
                    continue
                if exclude_lookup and direction.endswith("-up"):
                    continue
                try:
                    for e in ALL_EMOTIONS:
                        v = row.get(e, "").strip()
                        if v:
                            emotion_accum[e].append(float(v))
                except ValueError:
                    continue

        if not any(emotion_accum[e] for e in PA_EMOTIONS):
            continue

        entry = {e: float(np.mean(v)) for e, v in emotion_accum.items() if v}

        # Recalculate PA/NA as sum of their mean emotion scores (range 10–50)
        pa_means = [entry[e] for e in PA_EMOTIONS if e in entry]
        na_means = [entry[e] for e in NA_EMOTIONS if e in entry]
        entry["positive_affect"] = float(np.sum(pa_means)) if pa_means else np.nan
        entry["negative_affect"] = float(np.sum(na_means)) if na_means else np.nan
        entry["pa_minus_na"] = (
            entry["positive_affect"] - entry["negative_affect"]
            if not np.isnan(entry["positive_affect"]) and not np.isnan(entry["negative_affect"])
            else np.nan
        )
        scores[code] = entry

    return scores


# ---------------------------------------------------------------------------
# Wall rasterization + geodesic distances
# ---------------------------------------------------------------------------

def rasterize_walls(segments, bounds, res):
    """
    Burns wall segments into a boolean grid (True = wall).
    bounds = (xmin, ymin, xmax, ymax)
    res    = mm per pixel
    """
    xmin, ymin, xmax, ymax = bounds
    W = int(np.ceil((xmax - xmin) / res)) + 1
    H = int(np.ceil((ymax - ymin) / res)) + 1
    grid = np.zeros((H, W), dtype=bool)

    def to_px(x, y):
        return int((x - xmin) / res), int((y - ymin) / res)

    for x0, y0, x1, y1 in segments:
        # Bresenham-like: sample along the segment
        length = max(abs(x1 - x0), abs(y1 - y0))
        n = max(2, int(length / res * 2))
        for i in range(n + 1):
            t = i / n
            px, py = to_px(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if 0 <= py < H and 0 <= px < W:
                grid[py, px] = True

    return grid


def geodesic_distances(wall_grid, source_px):
    """
    Dijkstra flood-fill from source_px on free-space cells.
    Returns distance array (inf for unreachable/walls).
    """
    H, W = wall_grid.shape
    dist = np.full((H, W), np.inf)
    r0, c0 = source_px
    if wall_grid[r0, c0]:
        # Source is on a wall — find nearest free cell
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < H and 0 <= nc < W and not wall_grid[nr, nc]:
                    r0, c0 = nr, nc
                    break
            else:
                continue
            break

    dist[r0, c0] = 0.0
    heap = [(0.0, r0, c0)]

    while heap:
        d, r, c = heappop(heap)
        if d > dist[r, c]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not wall_grid[nr, nc]:
                    step = 1.414 if (dr and dc) else 1.0
                    nd = d + step
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        heappush(heap, (nd, nr, nc))

    return dist


def compute_weight_map(wall_grid, source_px, power=IDW_POWER):
    """
    IDW weight array for a single measurement point, based purely on
    geometry (wall layout + point position) -- independent of any score
    value, so it can be computed once per point and reused across every
    emotion rendered for a floor instead of recomputing the geodesic
    flood-fill from scratch each time.
    """
    d = geodesic_distances(wall_grid, source_px)
    d = np.where(wall_grid, np.inf, d)
    # At the source itself, distance = 0 → use the value directly
    return np.where(d == 0, 1e12, np.where(np.isinf(d), 0.0, 1.0 / d ** power))


def combine_weighted(weight_maps, values):
    """
    Blend precomputed per-point weight maps with this emotion's values.
    weight_maps / values: parallel sequences, aligned by index.
    """
    weight_sum = np.zeros_like(weight_maps[0], dtype=np.float64)
    value_sum = np.zeros_like(weight_maps[0], dtype=np.float64)

    for w, v in zip(weight_maps, values):
        weight_sum += w
        value_sum += w * v

    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(weight_sum > 0, value_sum / weight_sum, np.nan)

    return result.astype(np.float32)


def interpolate_scores(wall_grid, measurement_pixels, values, power=IDW_POWER):
    """
    Inverse-distance weighted interpolation using geodesic distances.
    measurement_pixels: list of (row, col)
    values: list of scalar scores
    Returns a float32 array of shape wall_grid.shape.

    Convenience one-shot wrapper around compute_weight_map + combine_weighted
    for callers that don't need per-point weight-map caching (e.g. one-off
    scripts) -- render_heatmap's own per-floor loop uses the cached form.
    """
    weight_maps = [compute_weight_map(wall_grid, px, power) for px in measurement_pixels]
    return combine_weighted(weight_maps, values)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def world_to_pixel(xy, xmin, ymin, res):
    x, y = xy
    return int((x - xmin) / res), int((y - ymin) / res)


def render_heatmap(
    floor_name,
    wall_segments,
    measurement_points,  # {code: (x,y)}
    scores,              # {code: score}
    emotion_label,
    bounds,
    out_path,
    vmin=None,
    vmax=None,
    cmap="RdYlGn",
    res=None,
    wall_grid=None,
    weight_maps_by_code=None,
):
    if res is None:
        res = resolution_for_bounds(bounds)
    xmin, ymin, xmax, ymax = bounds

    if wall_grid is None:
        wall_grid = rasterize_walls(wall_segments, bounds, res)
    H, W = wall_grid.shape

    # Filter to codes that have both a position and a score
    available = {c for c in measurement_points if c in scores and not np.isnan(scores[c])}
    if not available:
        print(f"  [skip] no data for {floor_name} / {emotion_label}")
        return

    if weight_maps_by_code is not None:
        # Fast path: geometry-only weight maps were already computed once
        # for this floor (see main()) -- just blend in this emotion's values.
        codes = [c for c in available if c in weight_maps_by_code]
        if not codes:
            print(f"  [skip] all points out of bounds for {floor_name} / {emotion_label}")
            return
        heat = combine_weighted([weight_maps_by_code[c] for c in codes], [scores[c] for c in codes])
    else:
        meas_px = []
        vals = []
        for code in available:
            x, y = measurement_points[code]
            col = int((x - xmin) / res)
            row = int((y - ymin) / res)
            if 0 <= row < H and 0 <= col < W:
                meas_px.append((row, col))
                vals.append(scores[code])

        if not meas_px:
            print(f"  [skip] all points out of bounds for {floor_name} / {emotion_label}")
            return

        heat = interpolate_scores(wall_grid, meas_px, vals)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(14, 10), dpi=150)
    ax.set_aspect("equal")
    ax.set_facecolor("#f5f5f0")
    fig.patch.set_facecolor("#f5f5f0")

    # Heatmap
    extent = [xmin, xmax, ymin, ymax]
    im = ax.imshow(
        np.flipud(heat),
        extent=extent,
        origin="upper",
        cmap=cmap,
        alpha=HEATMAP_ALPHA,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
        zorder=1,
    )

    # Wall lines
    line_segs = [[(x0, y0), (x1, y1)] for x0, y0, x1, y1 in wall_segments]
    lc = LineCollection(line_segs, linewidths=0.8, colors="#333333", zorder=2)
    ax.add_collection(lc)

    # Measurement point markers — white circle with score value inside
    circle_r = (ymax - ymin) * 0.012
    for code, (x, y) in measurement_points.items():
        if code in available:
            circle = plt.Circle((x, y), circle_r, color="white", ec="#222222",
                                 linewidth=0.8, zorder=3)
            ax.add_patch(circle)
            label = f"{scores[code]:.1f}"
            ax.text(x, y, label, fontsize=4.5, ha="center", va="center",
                    color="#111111", fontweight="bold", zorder=4)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(emotion_label.replace("_", " ").title(), fontsize=9)

    ax.set_title(
        f"{floor_name.replace('_', ' ').title()}  —  {emotion_label.replace('_', ' ').title()}",
        fontsize=12, pad=10,
    )
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.autoscale()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_bounds(wall_segments, measurement_points=None, padding_frac=0.06):
    xs, ys = [], []
    if wall_segments:
        segs = np.array(wall_segments)
        xs.extend([segs[:, 0], segs[:, 2]])
        ys.extend([segs[:, 1], segs[:, 3]])
    if measurement_points:
        pts = np.array(list(measurement_points.values()))
        xs.append(pts[:, 0])
        ys.append(pts[:, 1])
    if not xs:
        return (0, 0, 1000, 1000)
    xs = np.concatenate(xs)
    ys = np.concatenate(ys)
    # Padding proportional to the content's own span, not a fixed absolute
    # value — DXF sources vary wildly in native scale (see TARGET_GRID_PX
    # comment above), so a fixed padding can dwarf a small-scale floor plan.
    # The 1-unit floor only guards the degenerate zero-span case.
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    padding = max(1.0, span * padding_frac)
    return (xs.min() - padding, ys.min() - padding,
            xs.max() + padding, ys.max() + padding)


def main():
    parser = argparse.ArgumentParser(description="Render PANAS heatmaps on floor plans.")
    parser.add_argument("--floor", default="all",
                        help="Floor name or 'all' (default: all)")
    parser.add_argument("--emotion", default="all",
                        help="Emotion name, composite name, or 'all' (default: all)")
    parser.add_argument("--outdir", default=str(OUT_DIR),
                        help="Output directory (default: output/results/rq1_maps_direction/heatmaps)")
    parser.add_argument("--no-lookup", action="store_true",
                        help="Exclude upward-facing directions (front-up, left-up, etc.)")
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    floors = FLOORS if args.floor == "all" else {args.floor: FLOORS[args.floor]}

    all_emotions = (
        list(ALL_EMOTIONS) + list(COMPOSITE.keys())
        if args.emotion == "all"
        else [args.emotion]
    )

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = out_dir / timestamp

    cmap_base = _CMAPS[DEFAULT_CMAP]  # white → yellow → orange → red
    print(f"Colormap this run: {cmap_base.name}")
    print(f"Output directory:  {out_dir}")

    panas = load_panas(CSV_DIR, exclude_lookup=args.no_lookup)
    print(f"Loaded PANAS scores for {len(panas)} locations: {sorted(panas)}")

    # Check that every PANAS location appears in at least one DXF file
    all_dxf_points = set()
    for dxf_file in FLOORS.values():
        _, pts = parse_dxf(DXF_DIR / dxf_file)
        all_dxf_points |= set(pts)
    missing = sorted(set(panas) - all_dxf_points)
    if missing:
        print(f"Warning: {len(missing)} PANAS location(s) not found in any DXF file:")
        print(f"  {missing}")

    # Pre-compute global vmin/vmax per emotion across all floors
    emotion_ranges = {}
    for emotion in all_emotions:
        all_vals = [
            entry[emotion]
            for entry in panas.values()
            if emotion in entry and not np.isnan(entry[emotion])
        ]
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            emotion_ranges[emotion] = (lo, hi)
        else:
            emotion_ranges[emotion] = (None, None)

    for floor_name, dxf_file in floors.items():
        dxf_path = DXF_DIR / dxf_file
        print(f"\nProcessing {floor_name} …")
        wall_segments, meas_points = parse_dxf(dxf_path)
        print(f"  {len(wall_segments)} wall segments, "
              f"{len(meas_points)} measurement points: {sorted(meas_points)}")

        if not meas_points:
            print("  No measurement points found — skipping.")
            continue

        bounds = get_bounds(wall_segments, meas_points)
        res = resolution_for_bounds(bounds)
        print(f"  bounds={bounds}  grid resolution={res:.2f} units/px")

        # Geometry-only work (wall rasterization + per-point geodesic weight
        # maps) depends only on the floor plan and point positions, not on
        # any emotion's scores -- compute it once per floor and reuse across
        # all `all_emotions` renders below, instead of recomputing the same
        # Dijkstra flood-fill per point on every single emotion image.
        xmin, ymin, xmax, ymax = bounds
        wall_grid = rasterize_walls(wall_segments, bounds, res)
        H, W = wall_grid.shape
        weight_maps_by_code = {}
        for code, (x, y) in meas_points.items():
            col = int((x - xmin) / res)
            row = int((y - ymin) / res)
            if 0 <= row < H and 0 <= col < W:
                weight_maps_by_code[code] = compute_weight_map(wall_grid, (row, col))

        for emotion in all_emotions:
            cmap = cmap_base

            # Build per-location score dict (composites are pre-computed in load_panas)
            scores = {
                code: entry[emotion]
                for code, entry in panas.items()
                if emotion in entry and not np.isnan(entry[emotion])
            }

            vmin, vmax = emotion_ranges[emotion]

            out_path = out_dir / floor_name / f"{emotion}.png"
            render_heatmap(
                floor_name=floor_name,
                wall_segments=wall_segments,
                measurement_points=meas_points,
                scores=scores,
                emotion_label=emotion,
                bounds=bounds,
                out_path=out_path,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                res=res,
                wall_grid=wall_grid,
                weight_maps_by_code=weight_maps_by_code,
            )


if __name__ == "__main__":
    main()