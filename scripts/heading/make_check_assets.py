"""Build the images for the heading check page.

For every photographed point that has a plan position, one JPEG (1280 x 960):
  top-left   640x640  the photo's "front" view
  top-right  640x640  the floor plan around the point (point in the centre,
                      plan "up" is up), +-R plan units across
  bottom     1280x320 the full panorama strip, front in the middle,
                      elevation +45 to -45 degrees
plus points.json describing each point (code, area, plan, file, R).

Usage: python scripts/heading/make_check_assets.py
Writes output/heading_check/heading/check_page/  (img/pNNN.jpg, points.json)
"""
from __future__ import annotations
import sys, os, json
from pathlib import Path
import numpy as np, cv2, ezdxf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import heatmap  # noqa: E402

VIEWS = ROOT / "data/images/views_v2"
DXF = ROOT / "data/site/dxf"
OUT = ROOT / "output/heading_check/heading/check_page"
ONLY = os.environ.get("ONLY_PLAN")          # re-render one plan's images, keep numbering

AREAS = {
    "yaakov.dxf": ("Yaakov garden", 4000),    # drawn from the architect's merged plan (cm), see load_garden
    "louis.dxf": ("Louis hall, ground floor", 1600),
    "louis upper.dxf": ("Louis balcony", 1600),
    "offices.dxf": ("Second floor", 1600),
    "sela_hall.dxf": ("Sela hall", 1600),
}

def home_plan(code: str) -> str | None:
    """Which plan a photo belongs to. B, C, D and E codes appear in both Louis
    plans; the upper plan only marks them inside the double-height space, so
    the photos are on the ground floor."""
    c = code[0]
    if c.isdigit():
        return "yaakov.dxf"
    if c in "אבג" or c in "ABCDE":
        return "louis.dxf"
    if c in "FGI" or code in ("H6", "H7"):
        return "louis upper.dxf"
    if c in "HJKLMN":
        return "offices.dxf"
    if c in "OP":
        return "sela_hall.dxf"
    return None

SKIP_LAYERS = ("DIM", "TEXT", "HATCH", "NPLT", "GRID", "POINTS", "NAMES", "SYMB", "MARK", "TITLE", "DEFPOINTS")

def kind(layer: str, plan: str) -> str | None:
    L = layer.upper()
    if any(s in L for s in SKIP_LAYERS):
        return None
    if plan == "yaakov.dxf":
        return "wall" if layer == "WALLS AND BLOCK" else "other"
    if "GLASS" in L or "GLAZ" in L or "CURT" in L:
        return "glass"
    if "WALL" in L or layer in heatmap.WALL_LAYERS or "COL" in L:
        return "wall"
    return "other"

def segs_of(e):
    t = e.dxftype()
    try:
        if t == "LINE":
            s, f = e.dxf.start, e.dxf.end
            return [((s.x, s.y), (f.x, f.y))]
        if t == "LWPOLYLINE":
            p = [(q[0], q[1]) for q in e.get_points("xy")]
            if e.closed and len(p) > 2: p.append(p[0])
            return list(zip(p, p[1:]))
        if t == "POLYLINE":
            p = [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices]
            if e.is_closed and len(p) > 2: p.append(p[0])
            return list(zip(p, p[1:]))
        if t in ("CIRCLE", "ARC"):
            c, r = e.dxf.center, e.dxf.radius
            a0, a1 = (0.0, 360.0) if t == "CIRCLE" else (e.dxf.start_angle, e.dxf.end_angle)
            if a1 <= a0: a1 += 360
            a = np.radians(np.linspace(a0, a1, max(4, int((a1 - a0) / 10)) + 1))
            p = list(zip(c.x + r * np.cos(a), c.y + r * np.sin(a)))
            return list(zip(p, p[1:]))
        if t == "ELLIPSE":
            p = [(v.x, v.y) for v in e.vertices(np.linspace(e.dxf.start_param, e.dxf.end_param, 37))]
            return list(zip(p, p[1:]))
        if t == "SPLINE":
            p = [(v.x, v.y) for v in e.construction_tool().approximate(48)]
            return list(zip(p, p[1:]))
    except Exception:
        return []
    return []

def load_geometry(plan: str):
    doc = ezdxf.readfile(DXF / plan)
    out = {"wall": [], "glass": [], "other": []}

    def visit(e, parent=None, depth=0):
        layer = e.dxf.layer
        if layer == "0" and parent: layer = parent
        if e.dxftype() == "INSERT":
            if depth > 5: return
            try:
                for v in e.virtual_entities(): visit(v, layer, depth + 1)
            except Exception:
                pass
            return
        k = kind(layer, plan)
        if k: out[k].extend(segs_of(e))
    for e in doc.modelspace():
        visit(e)
    return {k: np.array(v, float).reshape(-1, 2, 2) for k, v in out.items()}

GARDEN = ROOT / "data/site/cad_source/merged_plaza_and_hall/floor plan.dxf"
GARDEN_SKIP = ("tema-height-lines", "חלש", "0_light", "tema-hatch", "tema-demolish", "מקווקו")

def load_garden():
    """Garden geometry and point positions from the architect's merged plan.
    yaakov.dxf has almost no surroundings drawn; the merged plan has the
    buildings, trees, paving and benches, in cm, with the same 127 labels."""
    doc = ezdxf.readfile(GARDEN)
    out = {"wall": [], "glass": [], "other": [], "tree": []}
    P, T = [], []

    def visit(e, parent=None, depth=0, in_building=False):
        layer = e.dxf.layer
        if layer == "0" and parent: layer = parent
        t = e.dxftype()
        if t == "INSERT":
            if depth > 5: return
            inb = in_building or e.dxf.name.startswith("היכל")
            try:
                for v in e.virtual_entities(): visit(v, layer, depth + 1, inb)
            except Exception:
                pass
            return
        if not in_building:
            if t == "POINT" and layer == "GRID OUTSIDE POINT":
                P.append((e.dxf.location.x, e.dxf.location.y)); return
            if t in ("MTEXT", "TEXT") and layer == "OUTSIDE NAMES GRID":
                txt = e.plain_text() if t == "MTEXT" else e.dxf.text
                T.append((txt.strip(), e.dxf.insert.x, e.dxf.insert.y)); return
            if any(layer.startswith(x) for x in GARDEN_SKIP): return
            k = "wall" if layer == "tema-building" else "tree" if layer in ("עצים ופי", "tema-trees project", "tema-tree-medida") else "other"
        else:
            k = kind(layer, "building")
        if k: out[k].extend(segs_of(e))
    for e in doc.modelspace():
        visit(e)
    gp = np.array(P)
    pts = {}
    for code, x, y in T:
        if code:
            j = int(np.argmin(np.hypot(gp[:, 0] - x, gp[:, 1] - y)))
            pts[code] = (float(gp[j, 0]), float(gp[j, 1]))
    return {k: np.array(v, float).reshape(-1, 2, 2) for k, v in out.items()}, pts

def render_plan(geom, P, R, pts, code, path, unit=1.0):
    fig = plt.figure(figsize=(6.4, 6.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    fig.patch.set_facecolor("white")
    box = (P[0] - R * 1.2, P[0] + R * 1.2, P[1] - R * 1.2, P[1] + R * 1.2)
    def clip(a):
        if not len(a): return a
        mx, Mx = a[:, :, 0].min(1), a[:, :, 0].max(1); my, My = a[:, :, 1].min(1), a[:, :, 1].max(1)
        return a[(Mx > box[0]) & (mx < box[1]) & (My > box[2]) & (my < box[3])]
    ax.add_collection(LineCollection(clip(geom["other"]), colors="#b9bec4", linewidths=0.6))
    if "tree" in geom:
        ax.add_collection(LineCollection(clip(geom["tree"]), colors="#8fbf8f", linewidths=0.5))
    ax.add_collection(LineCollection(clip(geom["glass"]), colors="#1f7fd1", linewidths=2.2))
    ax.add_collection(LineCollection(clip(geom["wall"]), colors="#20242a", linewidths=1.6))
    for k, (x, y) in pts.items():
        if k == code or abs(x - P[0]) > R or abs(y - P[1]) > R: continue
        ax.plot(x, y, "o", ms=3.5, color="#8a6d3b")
        ax.text(x + R * 0.02, y + R * 0.02, k, fontsize=8, color="#8a6d3b")
    ax.plot(*P, "o", ms=9, color="#d1242f", mec="white", mew=1.5)
    # 5 m scale bar (plan units are cm)
    x0, y0 = P[0] - R * 0.92, P[1] - R * 0.92
    ax.plot([x0, x0 + 500 * unit], [y0, y0], color="#20242a", lw=3)
    ax.text(x0, y0 + R * 0.03, "5 m", fontsize=9, color="#20242a")
    ax.set_xlim(P[0] - R, P[0] + R); ax.set_ylim(P[1] - R, P[1] + R); ax.set_aspect("equal")
    fig.savefig(path, dpi=100); plt.close(fig)

def plan_label(plan):
    """The drawing whose coordinates (and 'up') the saved heading refers to."""
    return "merged_plaza_and_hall/floor plan.dxf" if plan == "yaakov.dxf" else plan

def main():
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    folders = {}
    for d in sorted(os.listdir(VIEWS), key=lambda d: (" " in d, d)):   # exact name wins over "E3 LIGHTING"
        folders.setdefault(d.split(" ")[0], d)
    by_plan = {}
    for code in folders:
        p = home_plan(code)
        if p: by_plan.setdefault(p, []).append(code)
    manifest, missing = [], []
    order = list(AREAS)
    n = 0
    tmp = OUT / "_plan.png"
    for plan in order:
        if plan == "yaakov.dxf":
            geom, pts = load_garden() if not ONLY or plan == ONLY else (None, load_garden()[1])
        else:
            geom = load_geometry(plan) if not ONLY or plan == ONLY else None
            pts = heatmap.parse_dxf(str(DXF / plan))[1]
        area, R = AREAS[plan]
        def key(c):
            d = "".join(ch for ch in c if ch.isdigit())
            return (c.rstrip("0123456789"), int(d) if d else 0, c)
        for code in sorted(by_plan.get(plan, []), key=key):
            if code not in pts:
                missing.append(code); continue
            P = np.array(pts[code], float)
            f = folders[code]
            front = cv2.imdecode(np.fromfile(str(VIEWS / f / f"{f}_front.png"), np.uint8), 1)
            eq = cv2.imdecode(np.fromfile(str(VIEWS / f / f"{f}_equirectangular.png"), np.uint8), 1)
            H = eq.shape[0]
            strip = cv2.resize(eq[H // 4: 3 * H // 4], (1280, 320), interpolation=cv2.INTER_AREA)
            if ONLY and plan != ONLY:
                n += 1
                manifest.append(dict(code=code, area=area, plan=plan_label(plan), file=f"img/p{n:03d}.jpg", R=R))
                continue
            render_plan(geom, P, R, pts, code, tmp)
            plan_img = cv2.imread(str(tmp))
            canvas = np.full((960, 1280, 3), 255, np.uint8)
            canvas[:640, :640] = cv2.resize(front, (640, 640), interpolation=cv2.INTER_AREA)
            canvas[:640, 640:] = cv2.resize(plan_img, (640, 640))
            canvas[640:] = strip
            n += 1
            name = f"p{n:03d}.jpg"
            cv2.imwrite(str(OUT / "img" / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            manifest.append(dict(code=code, area=area, plan=plan_label(plan), file=f"img/{name}", R=R))
            print(code, area, name, flush=True)
    tmp.unlink(missing_ok=True)
    with open(OUT / "points.json", "w", encoding="utf-8") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n]\n")
    print(f"{len(manifest)} points; no plan position: {sorted(missing)}")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
