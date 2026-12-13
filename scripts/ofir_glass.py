"""Ofir's glass marks (received 2026-12-09) carried into the plan lines.

Inputs
  synthetic-humans-building/ofir/Fig1_*.png   the 12-08 plan renders Ofir received (base)
  D15/fromOfir/Fig1_*.png                     the same renders with Ofir's marks painted on (blue = glass, dark = wall)
Outputs
  data/site/glass_ofir_2026-12-09/Fig1_*.npz  wall, glass, other (and tree) segments in plan cm, unturned, in the same
                                              layout as map_check.geometry(); plus changes.csv and REPORT.md
  output/chapter/glass_ofir_check_2026-12-09/ the plans re-rendered with the new glass, and mismatch overlays

Method
  1. Each plan is rendered exactly as on 12-08 (A4 landscape, 600 dpi, same frame, turn, colours). Gate: this render
     must match the 12-08 file before anything is classified, so plan lines and image pixels line up.
  2. Every plan segment is followed pixel by pixel in Ofir's image. A wall or other stretch becomes glass where Ofir
     painted blue on it (new blue within R px). An old glass stretch becomes wall where Ofir painted dark over it and
     the line itself shows no blue. Stretches shorter than MIN_RUN px keep their class (line junctions); a segment
     shorter than MIN_RUN px changes only if at least SHORT_SHARE of it is painted. Tree lines never change.
  3. Check along line centres: the share of the new glass that lies on Ofir's blue (within R px), and the share of
     Ofir's blue that lies within COVER px of the new glass. The overlays mark both kinds of miss.
  4. Lengths are facade metres: lines running the same way (ANG_BIN degree bins) within BAND cm of each other count
     once, so a facade drawn as two faces, as several parallel lines, or twice, is counted once.
The plan loader is make_check_assets.py's own code run from its source (as on 12-08), so heatmap.py and
make_check_assets are never imported, and map_check.geometry() is not called. The map scripts still read the DXF
glass; switching them to this data is a separate step.
Limit: 2 px in Ofir's image is 5 to 11 cm on the plans, so two drawn lines closer than that both take Ofir's colour.
Usage: python scripts/ofir_glass.py
"""
import ast, csv, hashlib, sys, types
from pathlib import Path
import numpy as np, pandas as pd, ezdxf
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
D15 = REPO.parent
sys.path.insert(0, str(REPO / "scripts"))
import emotion_maps as em  # noqa: E402  (sets the Agg backend)
import map_check as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

BASE = REPO / "ofir"
MARKED = D15 / "fromOfir"
OUT = REPO / "data/site/glass_ofir_2026-12-09"
CHECK = REPO / "output/chapter/glass_ofir_check_2026-12-09"
W, H, M, T, DPI = 11.69, 8.27, 0.3, 0.55, 600     # the 12-08 page: A4 landscape (in), margin, title band, dpi
LW = {"other": 0.3, "tree": 0.3, "glass": 1.0, "wall": 0.7}
COL = {"other": "#b9bec4", "tree": "#9cc79c", "glass": em.GLASS, "wall": em.WALL}
DOT = "#1f3a5f"
R = 2              # px: how far from a plan line Ofir's paint may sit (2 px = 5 to 11 cm on these plans)
MIN_RUN = 12       # px: shortest stretch of a long segment that changes class
SHORT_SHARE = 0.7  # share of a short segment that must be painted for it to change
COVER = 5          # px: Ofir's blue counts as covered within this distance of a new glass line (half a wall stroke + R)
ANG_BIN, BAND, STEP = 0.5, 30.0, 5.0   # facade metres: direction bin (deg), merge distance (cm), sample step (cm)
FRONT_Y = -7234    # cm: ground floor wall line facing Culture Square (12-08 glass-front check)
NAMES = {"Yaakov garden": "Fig1_1_Yaakov_garden", "Louis hall, ground floor": "Fig1_2_Louis_hall_ground_floor",
         "Second floor": "Fig1_3_Second_floor", "Louis balcony": "Fig1_4_Louis_balcony", "Sela hall": "Fig1_5_Sela_hall"}


def loader():
    src = REPO / "scripts/heading/make_check_assets.py"
    keep = {"DXF", "SKIP_LAYERS", "kind", "segs_of", "load_geometry", "GARDEN", "GARDEN_SKIP", "load_garden"}
    body = [n for n in ast.parse(src.read_text(encoding="utf-8")).body
            if (isinstance(n, ast.FunctionDef) and n.name in keep)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep for t in n.targets))]
    wl = next(ast.literal_eval(n.value) for n in ast.parse((REPO / "heatmap.py").read_text(encoding="utf-8")).body
              if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WALL_LAYERS" for t in n.targets))
    ns = {"np": np, "ezdxf": ezdxf, "ROOT": REPO, "heatmap": types.SimpleNamespace(WALL_LAYERS=wl)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)
    assert keep <= set(ns), keep - set(ns)
    return ns


NS = loader()
MP = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
DATA = {ar: MP[(MP.area == ar) & (MP["PA_pano_n"] > 0)] for ar in em.PLANS}
assert sum(len(v) for v in DATA.values()) == 223


def geom_dxf(area):  # what map_check.geometry(area) returns today
    return NS["load_garden"]()[0] if mc.PLANS[area] is None else NS["load_geometry"](mc.PLANS[area])


def frame(ar):  # same frame as map_check.area_grid
    xs, ys = DATA[ar].x.to_numpy(float), DATA[ar].y.to_numpy(float)
    span = max(np.ptp(xs), np.ptp(ys)); pad = mc.RULES["frame_pad_share"] * span
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    return (x0, x1, y0 - em.EXTRA_BOTTOM.get(ar, 0.0) * span, y1)


def page(ar, g, path=None):
    """The 12-08 render (render_plans.py, 2026-12-08), line for line. Returns (fig, ax, k) with the figure drawn,
    so ax.transData maps turned plan cm to image pixels; saves the PNG when a path is given."""
    b0 = frame(ar)
    r0 = (b0[3] - b0[2]) / (b0[1] - b0[0])
    k = em.TURN_LAND.get(ar, 0)
    if ar not in em.TURN_LAND and r0 > 1.05:
        k = -1
    x0, x1, y0, y1 = em.turn_box(b0, k)
    fw, fh = x1 - x0, y1 - y0
    aw, ah = W - 2 * M, H - T - M
    if fw / fh < aw / ah:
        d = (fh * aw / ah - fw) / 2; x0, x1 = x0 - d, x1 + d
    else:
        d = (fw * ah / aw - fh) / 2; y0, y1 = y0 - d, y1 + d
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([M / W, M / H, aw / W, ah / H])
    for kk in ("other", "tree", "glass", "wall"):
        if kk in g and len(g[kk]):
            ax.add_collection(LineCollection(em.turn_xy(g[kk], k), colors=COL[kk], linewidths=LW[kk],
                                             zorder=3 if kk in ("glass", "wall") else 2))
    p = em.turn_xy(DATA[ar][["x", "y"]].to_numpy(float), k)
    ax.scatter(p[:, 0], p[:, 1], s=22, c=DOT, edgecolors="white", linewidths=0.6, zorder=5)
    L = 1000 if (x1 - x0) > 15000 else 500
    bx, by = x0 + 0.02 * (x1 - x0), y0 + 0.03 * (y1 - y0)
    ax.plot([bx, bx + L], [by, by], color=em.INK, lw=1.6, solid_capstyle="butt", zorder=10)
    ax.text(bx, by + 0.012 * (y1 - y0), f"{L // 100} m", ha="left", va="bottom", fontsize=10, color=em.INK, zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_axis_off()
    fig.text(M / W, 1 - 0.18 / H, ar, fontsize=14, fontweight="bold", color=em.INK, va="top")
    if path is not None:
        fig.savefig(path, dpi=DPI, facecolor="white")
    fig.canvas.draw()
    return fig, ax, k


def rgb(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    return [a[..., i].astype(np.int16) for i in range(3)]


def blue(c):
    r, g, b = c
    return (b - r > 40) & (b > g) & (b > 120)


def dark(c):
    return (c[0] + c[1] + c[2]) < 300


def disk(r):
    return ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), r)


def dot_discs(ar, ax, k, shape, rad=26):
    """Pixels under the sample-point dots (their soft edges read as blue in both images, so the check skips them)."""
    hpx, wpx = shape
    xy = ax.transData.transform(em.turn_xy(DATA[ar][["x", "y"]].to_numpy(float), k))
    m = np.zeros(shape, bool)
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    st = yy ** 2 + xx ** 2 <= rad ** 2
    for c, r in zip(np.rint(xy[:, 0]).astype(int), np.rint(hpx - xy[:, 1]).astype(int)):
        r0, c0 = r - rad, c - rad
        rs, cs = slice(max(r0, 0), min(r + rad + 1, hpx)), slice(max(c0, 0), min(c + rad + 1, wpx))
        m[rs, cs] |= st[rs.start - r0: rs.stop - r0, cs.start - c0: cs.stop - c0]
    return m


def to_px(ax, k, segs, hpx):
    """Plan segments (n, 2, 2) in cm -> image pixel coords (col, row) as floats."""
    xy = ax.transData.transform(em.turn_xy(segs.reshape(-1, 2), k))
    return np.stack([xy[:, 0], hpx - xy[:, 1]], 1).reshape(-1, 2, 2)


def px_samples(sp, shape):
    """Pixel (row, col) samples one pixel apart along a segment given in pixel coords; also the t of each sample."""
    (c0, r0), (c1, r1) = sp
    n = max(2, int(np.ceil(np.hypot(c1 - c0, r1 - r0))) + 1)
    t = np.linspace(0, 1, n)
    cc = np.clip(np.rint(c0 + t * (c1 - c0)).astype(int), 0, shape[1] - 1)
    rr = np.clip(np.rint(r0 + t * (r1 - r0)).astype(int), 0, shape[0] - 1)
    return rr, cc, t


def runs(lab):
    """(start, end) index pairs of True runs, end exclusive."""
    d = np.diff(np.r_[0, lab.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def split(segpx, painted):
    """Pieces of one segment as (t0, t1, changed) along it, from a painted-or-not mask sampled every pixel."""
    rr, cc, t = px_samples(segpx, painted.shape)
    n = len(t)
    lab = painted[rr, cc]
    if n < MIN_RUN:
        return [(0.0, 1.0, bool(lab.mean() >= SHORT_SHARE))]
    lab = ndimage.median_filter(lab.astype(np.uint8), size=5, mode="nearest").astype(bool)
    keep = np.zeros(n, bool)
    for a, b in runs(lab):
        if b - a >= MIN_RUN:
            keep[a:b] = True
    if not keep.any():
        return [(0.0, 1.0, False)]
    if keep.all():
        return [(0.0, 1.0, True)]
    cuts = np.flatnonzero(np.diff(keep.astype(np.int8))) + 1          # first sample of each new run
    edges = np.r_[0.0, (t[cuts - 1] + t[cuts]) / 2, 1.0]
    states = [keep[0]] + [keep[c] for c in cuts]
    return [(edges[i], edges[i + 1], bool(states[i])) for i in range(len(states))]


def piece(seg, t0, t1):
    a, b = seg
    return np.array([a + t0 * (b - a), a + t1 * (b - a)])


def bands(segs):
    """Facade bands: segments in the same ANG_BIN direction bin whose offsets chain within BAND cm, with the union of
    their extents along the band. Returns [(u, n, offset, [[s0, s1], ...]), ...]."""
    segs = np.asarray(segs, float).reshape(-1, 2, 2)
    d = segs[:, 1] - segs[:, 0]
    L = np.hypot(d[:, 0], d[:, 1])
    segs, d, L = segs[L > 0.5], d[L > 0.5], L[L > 0.5]
    if not len(segs):
        return []
    th = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    th = np.where(th >= 180 - ANG_BIN / 2, th - 180, th)
    key = np.floor((th + ANG_BIN / 2) / ANG_BIN).astype(int)
    out = []
    for kb in np.unique(key):
        m = key == kb
        s, w, a = segs[m], L[m], np.radians(th[m])
        mean = 0.5 * np.arctan2((w * np.sin(2 * a)).sum(), (w * np.cos(2 * a)).sum())  # length-weighted direction
        u, n = np.array([np.cos(mean), np.sin(mean)]), np.array([-np.sin(mean), np.cos(mean)])
        off = s.mean(1) @ n
        p0, p1 = s[:, 0] @ u, s[:, 1] @ u
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        o = np.argsort(off)
        groups, cur = [], [o[0]]
        for i, j in zip(o[:-1], o[1:]):
            if off[j] - off[i] <= BAND:
                cur.append(j)
            else:
                groups.append(cur); cur = [j]
        groups.append(cur)
        for gi in groups:
            gi = np.asarray(gi)
            iv = sorted(zip(lo[gi], hi[gi]))
            merged = [list(iv[0])]
            for x0, x1 in iv[1:]:
                if x0 <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], x1)
                else:
                    merged.append([x0, x1])
            out.append((u, n, float(np.average(off[gi], weights=w[gi])), merged))
    return out


def facade_m(segs):
    return sum(b - a for _, _, _, iv in bands(segs) for a, b in iv) / 100


def band_points(segs):
    """Points every STEP cm along the facade bands (each facade once)."""
    pts = [off * n + np.arange(a, b, STEP)[:, None] * u for u, n, off, iv in bands(segs) for a, b in iv]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def line_points(segs):
    """Points every STEP cm along every segment as drawn."""
    segs = np.asarray(segs, float).reshape(-1, 2, 2)
    pts = [a + np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) // STEP) + 2))[:, None] * (b - a) for a, b in segs]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def far_from(p, segs, dist):
    if not len(p):
        return np.zeros(0, bool)
    q = line_points(segs)
    return np.ones(len(p), bool) if not len(q) else cKDTree(q).query(p)[0] > dist


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main():
    OUT.mkdir(parents=True, exist_ok=True); CHECK.mkdir(parents=True, exist_ok=True)
    report, changes = [], []
    for ar, stem in NAMES.items():
        g = geom_dxf(ar)
        base_png, marked_png = BASE / f"{stem}.png", MARKED / f"{stem}.png"
        # 1. gate: today's render of the DXF lines must match the 12-08 file Ofir received
        gate_png = CHECK / f"{stem}_dxf_render.png"
        fig, ax, k = page(ar, g, gate_png)
        base = rgb(base_png); again = rgb(gate_png)
        hpx = base[0].shape[0]
        assert again[0].shape == base[0].shape, (ar, again[0].shape, base[0].shape)
        diff = (np.abs(again[0] - base[0]) + np.abs(again[1] - base[1]) + np.abs(again[2] - base[2])) > 30
        gate_px = int(diff.sum())
        print(f"{ar}: gate, render vs 12-08 file differ in {gate_px} px")
        assert diff.mean() < 1e-4, f"{ar}: the render does not match the 12-08 file; fix the transform first"
        gate_png.unlink(); del again, diff
        g0 = facade_m(g["glass"])
        if sha(base_png) == sha(marked_png):          # not marked (Sela hall): plan kept as it is
            np.savez_compressed(OUT / f"{stem}.npz", **g)
            plt.close(fig)
            report.append(dict(area=ar, marked=False, gate_px=gate_px, glass_before=g0, glass_after=g0))
            continue
        # 2. classify along every segment
        mk = rgb(marked_png)
        b_base, b_mk = blue(base), blue(mk)
        painted_blue = ndimage.binary_dilation(b_mk & ~b_base, structure=disk(R))     # Ofir's blue, not ours
        painted_dark = ndimage.binary_dilation(dark(mk) & ~dark(base), structure=disk(R))  # e.g. dark over our glass
        new = {kk: [] for kk in g}
        for kk in g:
            segs = g[kk]
            if kk == "tree" or not len(segs):
                new[kk].extend(segs); continue
            px = to_px(ax, k, segs, hpx)
            # old glass turns to wall only where it is painted dark and no blue is left on the line itself
            mask = (painted_dark & ~b_mk) if kk == "glass" else painted_blue
            to = "wall" if kk == "glass" else "glass"
            for seg, sp in zip(segs, px):
                for t0, t1, ch in split(sp, mask):
                    p = piece(seg, t0, t1)
                    new[to if ch else kk].append(p)
                    if ch:
                        changes.append(dict(area=ar, was=kk, now=to, x0=p[0, 0], y0=p[0, 1], x1=p[1, 0], y1=p[1, 1],
                                            length_m=float(np.hypot(*(p[1] - p[0])) / 100)))
        ng = {kk: np.array(v, float).reshape(-1, 2, 2) for kk, v in new.items()}
        np.savez_compressed(OUT / f"{stem}.npz", **ng)
        # 3. check along line centres, both ways
        anyb = ndimage.binary_dilation(b_mk, structure=disk(R))
        cl = np.zeros(b_mk.shape, bool); off_blue = np.zeros(b_mk.shape, bool)
        on_len = tot_len = 0.0
        for seg, sp in zip(ng["glass"], to_px(ax, k, ng["glass"], hpx)):
            rr, cc, _ = px_samples(sp, b_mk.shape)
            on = anyb[rr, cc]; L = float(np.hypot(*(seg[1] - seg[0])))
            tot_len += L; on_len += L * on.mean()
            cl[rr, cc] = True; off_blue[rr[~on], cc[~on]] = True
        b_chk = b_mk & ~dot_discs(ar, ax, k, b_mk.shape)       # Ofir's blue, sample-point dots left out
        plt.close(fig)
        near = ndimage.binary_dilation(cl, structure=disk(COVER))
        uncovered = b_chk & ~near
        cover_new, cover_ofir = on_len / tot_len, float((b_chk & near).sum() / b_chk.sum())
        fig, ax, k = page(ar, ng, CHECK / f"{stem}_ofir_glass.png"); plt.close(fig)
        ov = np.full(b_mk.shape + (3,), 255, np.uint8)
        ov[dark(base)] = (205, 205, 205)
        ov[ndimage.binary_dilation(cl, iterations=2)] = (120, 170, 220)
        ov[ndimage.binary_dilation(off_blue, iterations=6)] = (255, 140, 0)
        ov[ndimage.binary_dilation(uncovered, iterations=6)] = (220, 0, 0)
        Image.fromarray(ov).resize((b_mk.shape[1] // 3, b_mk.shape[0] // 3), Image.BOX).save(CHECK / f"{stem}_mismatch.png")
        # 4. facade metres
        ch = pd.DataFrame([c for c in changes if c["area"] == ar])
        segs_of = lambda was: ch[ch.was == was][["x0", "y0", "x1", "y1"]].to_numpy(float).reshape(-1, 2, 2) \
            if len(ch) else np.zeros((0, 2, 2))
        p_new = band_points(ng["glass"])
        opening = far_from(p_new, np.concatenate([g["wall"], g["glass"]]), BAND)
        gl = ng["glass"]
        front = gl[(np.abs(gl[:, 0, 1] - FRONT_Y) < 5) & (np.abs(gl[:, 1, 1] - FRONT_Y) < 5)] \
            if ar == "Louis hall, ground floor" else None
        rep = dict(area=ar, marked=True, gate_px=gate_px, glass_before=g0, glass_after=facade_m(ng["glass"]),
                   wall_to_glass=facade_m(segs_of("wall")), other_to_glass=facade_m(segs_of("other")),
                   glass_to_wall=facade_m(segs_of("glass")), opening_closed=float(opening.sum() * STEP / 100),
                   cover_new=cover_new, cover_ofir=cover_ofir,
                   front_glass=None if front is None else facade_m(front))
        report.append(rep)
        print("  " + ", ".join(f"{a}={v:.3f}" if isinstance(v, float) else f"{a}={v}" for a, v in rep.items()))
    with open(OUT / "changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["area", "was", "now", "x0", "y0", "x1", "y1", "length_m"])
        w.writeheader(); w.writerows(changes)
    lines = ["# Ofir's glass marks in the plan lines (built 2026-12-09)", "",
             "Built by `scripts/ofir_glass.py` (method in its docstring) from the 12-08 renders in `ofir/` and Ofir's",
             "marked copies in `D15/fromOfir/`. The `.npz` files hold wall, glass, other (and tree) segments in plan cm,",
             "unturned, in the same layout as `map_check.geometry()`; `changes.csv` lists every piece that changed.",
             "The map scripts still read the DXF glass; switching them to these files is a separate step.", "",
             f"Settings: R = {R} px, MIN_RUN = {MIN_RUN} px, SHORT_SHARE = {SHORT_SHARE}, COVER = {COVER} px, "
             f"facade bands {ANG_BIN} deg and {BAND:.0f} cm.", "",
             "Lengths are facade metres: parallel lines within 30 cm (two wall faces, a window drawn as several lines,",
             "a line drawn twice) count once. 'Opening closed' is new glass farther than 30 cm from any old wall or",
             "glass line, so it blocks where nothing was drawn as a barrier before. The two 'to glass' columns overlap",
             "where one facade had both kinds of line, so together they exceed the growth in glass.",
             "map_check blocks with walls only (walk_open) or with walls and glass (walk_closed), so wall to glass, thin line",
             "to glass, and glass to wall may all shift the map check once the map scripts read these files.", "",
             "| Plan | Glass before (m) | Glass now (m) | Wall to glass (m) | Thin line to glass (m) | of which opening closed (m) | Glass to wall (m) | New glass on Ofir's blue | Ofir's blue on new glass |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report:
        if r["marked"]:
            lines.append(f"| {r['area']} | {r['glass_before']:.0f} | {r['glass_after']:.0f} | {r['wall_to_glass']:.0f} | "
                         f"{r['other_to_glass']:.0f} | {r['opening_closed']:.0f} | {r['glass_to_wall']:.0f} | "
                         f"{100 * r['cover_new']:.1f}% | {100 * r['cover_ofir']:.1f}% |")
        else:
            lines.append(f"| {r['area']} (not marked, file identical) | {r['glass_before']:.0f} | {r['glass_after']:.0f} "
                         f"| 0 | 0 | 0 | 0 | - | - |")
    fr = next(r["front_glass"] for r in report if r["area"] == "Louis hall, ground floor")
    lines += ["", f"Gate: the 12-08 render rebuilt from the DXF lines differs from the file Ofir received in "
              f"{', '.join(str(r['gate_px']) for r in report)} px (garden to Sela hall).",
              f"Ground floor front facing Culture Square (wall line at y = {FRONT_Y} cm): {fr:.1f} m glass now.",
              "", "Check overlays (`output/chapter/glass_ofir_check_2026-12-09/*_mismatch.png`): blue = new glass,",
              "orange = new glass with no blue under it in Ofir's image, red = Ofir's blue with no new glass within",
              f"{COVER} px. The misses are stroke edges (Ofir's strokes are wider than ours in places) and pairs of",
              "drawn lines closer than 2 px (5 to 11 cm), which both follow Ofir's colour. The sample-point dots are",
              "left out of the check: their soft edges read as blue in both images, and no changed piece lies in a dot.",
              "", "Inputs (sha256, first 16):"]
    for stem in NAMES.values():
        lines.append(f"- {stem}: base {sha(BASE / f'{stem}.png')}, marked {sha(MARKED / f'{stem}.png')}")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    print("heatmap.py and make_check_assets not imported: confirmed")


if __name__ == "__main__":
    main()
