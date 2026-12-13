"""The hide-one-dot check for the shading on the emotion maps (panorama only).

Rules: output/results/rq1_maps_direction/map_check/RULES.md and RULES_AMENDMENT_1.md, thresholds in rules.json. All
were fixed on 2026-12-05 before any score-based result; their fingerprints are in RULES.sha256.txt, and every output
here repeats them. Amendment 1 (the authors' decision): the wall and glass tests are dropped. The check is test S alone:
in each tested area, the weighted mean by walking distance (walls and glass block) against the area mean.

    python scripts/map_check.py distances   plans and positions only, no scores: map_check/distances.npz
    python scripts/map_check.py tests       map_check/check_per_spot.csv, check_gains.csv, decision.json, CHECK_results.txt

The grid and distance helpers below are also what scripts/emotion_maps.py uses to draw the shading, so a map draws
exactly the distances that were tested.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.draw import line as draw_line
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "scripts/heading", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from paths import RQ1, POINT_POSITIONS  # noqa: E402

CHECK = RQ1 / "map_check"
RULES_FILE = CHECK / "rules.json"
RULES = json.loads(RULES_FILE.read_text(encoding="utf-8"))
PLANS = {"Yaakov garden": None, "Louis hall, ground floor": "louis.dxf", "Second floor": "offices.dxf",
         "Louis balcony": "louis upper.dxf", "Sela hall": "sela_hall.dxf"}
KINDS = ("straight", "walk_open", "walk_closed")  # nothing blocks / walls block / walls and glass block (only the last is used)


AMEND_FILE = CHECK / "RULES_AMENDMENT_1.md"
DRAWN = "walk_closed"  # amendment 1: colour goes around walls and glass (a drawing rule, not a tested result)


def rules_hash() -> str:
    return hashlib.sha256(RULES_FILE.read_bytes()).hexdigest()


def fingerprints() -> str:
    return (f"rules.json sha256 {rules_hash()}; RULES_AMENDMENT_1.md sha256 "
            f"{hashlib.sha256(AMEND_FILE.read_bytes()).hexdigest()}")


def geometry(area):
    import make_check_assets as mca
    return mca.load_garden()[0] if PLANS[area] is None else mca.load_geometry(PLANS[area])


def rasterise(segs, x0, y0, res, shape, thick):
    g = np.zeros(shape, bool)
    for (ax, ay), (bx, by) in segs:
        rr, cc = draw_line(int((ay - y0) / res), int((ax - x0) / res), int((by - y0) / res), int((bx - x0) / res))
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        g[rr[ok], cc[ok]] = True
    return ndimage.binary_dilation(g, iterations=thick) if thick else g


def free_cell(bar, r, c, win=6):
    """The spot's own cell, or the nearest free cell if the spot is drawn on a barrier (as in the old maps)."""
    r = min(max(r, 0), bar.shape[0] - 1)
    c = min(max(c, 0), bar.shape[1] - 1)
    if not bar[r, c]:
        return r, c
    r0, c0 = max(0, r - win), max(0, c - win)
    free = np.argwhere(~bar[r0:r + win + 1, c0:c + win + 1]) + [r0, c0]
    if not len(free):
        return r, c
    j = int(np.argmin(np.hypot(free[:, 0] - r, free[:, 1] - c)))
    return int(free[j, 0]), int(free[j, 1])


def area_grid(area, xy, extra_bottom=0.0, geom=None):
    """RULES 3.4: frame = box of the rated spots + 12% of its longer side on every side, 900 cells on the frame's
    longer side; walls and glass one cell thick, thickened by one cell. One start cell per spot, moved off the
    barriers of the strictest kind and used by every kind, so the kinds differ only by what blocks."""
    g = geometry(area) if geom is None else geom
    xs, ys = xy[:, 0], xy[:, 1]
    span = max(np.ptp(xs), np.ptp(ys))
    pad = RULES["frame_pad_share"] * span
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    y0 -= extra_bottom * span
    res = max(x1 - x0, y1 - y0) / RULES["grid_cells_long_side"]
    shape = (int((y1 - y0) / res) + 1, int((x1 - x0) / res) + 1)
    t = RULES["wall_thicken_cells"]
    walls = rasterise(g["wall"], x0, y0, res, shape, t)
    glass = rasterise(g["glass"], x0, y0, res, shape, t) if len(g["glass"]) else np.zeros(shape, bool)
    bar = {"straight": np.zeros(shape, bool), "walk_open": walls, "walk_closed": walls | glass}
    starts = [free_cell(bar["walk_closed"], int((y - y0) / res), int((x - x0) / res)) for x, y in xy]
    return dict(g=g, box=(x0, x1, y0, y1), res=res, shape=shape, bar=bar, starts=starts, span=span)


def field(bar, start, res):
    """Grid distance in cm from one start cell to every cell; inf = no path or a barrier cell."""
    d, _ = MCP_Geometric(np.where(bar, np.inf, 1.0), fully_connected=True).find_costs([start])
    d = np.where(np.isfinite(d), d * res, np.inf)
    d[bar] = np.inf
    return d


def idw(values, dist, power):
    """Weighted mean with weight 1/max(d, floor)^power over finite distances; NaN where nothing is reachable.
    dist: (n_spots, ...) distances; values: (n_spots,)."""
    d = np.maximum(dist, RULES["min_distance_cm"])
    w = np.where(np.isfinite(d), 1.0 / d ** power, 0.0)
    den = w.sum(0)
    num = np.tensordot(values, w, axes=(0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def rated_spots(area=None):
    """Positions of the rated spots (map_points.csv has a panorama score), in file order."""
    mp = pd.read_csv(RQ1 / "map_points.csv", dtype={"code": str})
    mp = mp[mp.PA_pano_n > 0]
    return mp if area is None else mp[mp.area == area].reset_index(drop=True)


def hide_groups(xy):
    """Spots closer than hide_together_cm (straight line) are hidden together: only L9 and N4, which share one position."""
    close = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) < RULES["hide_together_cm"]
    return [np.where(close[i])[0] for i in range(len(xy))]


def usual_spacing(xy):
    """Amendment 1 point 6: median straight-line distance from each rated spot to its nearest rated neighbour (cm)."""
    D = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


# ---------------------------------------------------------------- distances (no scores)
def distances():
    store, lines = {}, [fingerprints(), "Plans and positions only; no score is read here.", ""]
    for area in RULES["check_areas"]:
        d = rated_spots(area)
        xy = d[["x", "y"]].to_numpy()
        G = area_grid(area, xy)
        n = len(d)
        D = np.zeros((n, n))
        for i, s in enumerate(G["starts"]):
            f = field(G["bar"][DRAWN], s, G["res"])
            D[i] = [f[t] for t in G["starts"]]
        D = np.where(np.isfinite(D) & np.isfinite(D.T), (D + D.T) / 2, np.inf)  # symmetric
        np.fill_diagonal(D, 0.0)
        groups = hide_groups(xy)
        sealed = [d.code[i] for i in range(n) if not np.isfinite(np.delete(D[i], groups[i])).any()]
        edge = usual_spacing(xy)
        store[f"{area}|{DRAWN}"] = D
        store[f"{area}|codes"] = d.code.to_numpy().astype(str)
        store[f"{area}|xy"] = xy
        store[f"{area}|edge_cm"] = np.array(edge)
        lines.append(f"{area}: {n} spots; grid {G['shape'][1]} x {G['shape'][0]} cells of {G['res']:.1f} cm; "
                     f"usual spacing {edge / 100:.2f} m; spots that reach no other spot (guess = area mean): "
                     f"{len(sealed)} {sealed}")
    np.savez_compressed(CHECK / "distances.npz", **store)
    txt = "\n".join(lines)
    (CHECK / "distances.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


# ---------------------------------------------------------------- test S (scores)
def predictions(v, D, groups):
    """Leave-one-out guesses for every spot of one area: the area mean and the walking-distance weighted mean."""
    n = len(v)
    out = {"mean": np.empty(n), DRAWN: np.empty(n)}
    for i in range(n):
        keep = np.setdiff1d(np.arange(n), groups[i])
        m = v[keep].mean()
        out["mean"][i] = m
        p = idw(v[keep], D[i, keep], RULES["idw_power"])
        out[DRAWN][i] = m if np.isnan(p) else p
    return out


def gain(miss_a, miss_b):
    """1 - (typical miss of a) / (typical miss of b)."""
    return 1.0 - np.mean(miss_a) / np.mean(miss_b)


def tests():
    import basis
    fp = fingerprints()
    dist = np.load(CHECK / "distances.npz")
    mp = pd.read_csv(RQ1 / "map_points.csv", dtype={"code": str})
    models = list(RULES["models"])
    targets = models + ["consensus"]
    vals = {}
    for m in models:
        pm = basis.point_means("pano", m)
        for s in ("PA", "NA"):
            vals[(s, m)] = pm[s]
    for s in ("PA", "NA"):
        vals[(s, "consensus")] = mp.set_index("code")[f"{s}_pano_z"]
    rows = []
    for area in RULES["check_areas"]:
        codes = dist[f"{area}|codes"].tolist()
        D = dist[f"{area}|{DRAWN}"]
        groups = hide_groups(dist[f"{area}|xy"])
        for (s, t), ser in vals.items():
            v = ser.reindex(codes).to_numpy(float)
            if np.isnan(v).any():
                raise SystemExit(f"missing score: {area} {s} {t}")
            pr = predictions(v, D, groups)
            for i, c in enumerate(codes):
                rows.append(dict(score=s, target=t, area=area, code=c, actual=v[i],
                                 guess_mean=pr["mean"][i], guess_walking=pr[DRAWN][i],
                                 miss_mean=abs(pr["mean"][i] - v[i]), miss_walking=abs(pr[DRAWN][i] - v[i])))
    ps = pd.DataFrame(rows)
    ps.to_csv(CHECK / "check_per_spot.csv", index=False, encoding="utf-8")

    margin, most = RULES["margin_gain"], RULES["min_models"]
    gains, decision = [], {"fingerprints": fp, "drawn_distance": DRAWN}
    lines = [fp, f"Test S: does colour between the dots (weighted mean by walking distance, walls and glass block) guess a "
             f"hidden spot better than the area mean? A pass needs a gain of at least {margin:.0%} in at least {most} of "
             f"the 8 AIs. Gain = 1 - (typical miss of the walking guess) / (typical miss of the area mean).", ""]
    for s in ("PA", "NA"):
        dec = {}
        lines.append(f"== {s}")
        for area in RULES["check_areas"]:
            x = ps[(ps.score == s) & (ps.area == area)]
            g = {}
            for t in targets:
                y = x[x.target == t]
                g[t] = gain(y.miss_walking, y.miss_mean)
                gains.append(dict(score=s, area=area, target=t, spots=len(y), typical_miss_walking=y.miss_walking.mean(),
                                  typical_miss_area_mean=y.miss_mean.mean(), gain=g[t]))
            k = sum(g[m] >= margin for m in models)
            passed = k >= most
            dec[area] = dict(ais_reaching_margin=int(k), surface_passes=bool(passed), shading=bool(passed))
            lines.append(f"  {area} ({len(x[x.target == targets[0]])} spots): {k}/8 AIs reach the margin -> "
                         f"{'PASS' if passed else 'fail'}")
            lines.append("     gains: " + "  ".join(f"{RULES_SHORT.get(m, m)} {g[m]:+.3f}{'*' if g[m] >= margin else ''}" for m in models)
                         + f"  | consensus {g['consensus']:+.3f} (information only); * = reaches the margin")
        for area in RULES["no_shading_areas"]:
            dec[area] = dict(ais_reaching_margin=None, surface_passes=None, shading=False)
        decision[s] = dec
        lines.append("")
    pd.DataFrame(gains).to_csv(CHECK / "check_gains.csv", index=False, encoding="utf-8")
    (CHECK / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    lines.append("Main map, PA shading: " + "; ".join(
        f"{a}: {'shading' if decision['PA'][a]['shading'] else 'dots only'}" for a in decision["PA"]
        if isinstance(decision["PA"][a], dict)))
    lines.append("NA supplement panel: " + "; ".join(
        f"{a}: {'yes' if decision['NA'][a]['shading'] else 'no'}" for a in RULES["check_areas"]))
    txt = "\n".join(lines)
    (CHECK / "CHECK_results.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


RULES_SHORT = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
               "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
               "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"distances": distances, "tests": tests}[sys.argv[1]]()
