"""
Auto-calibrate the dual-fisheye stitch for each 360° image.

The stitcher in converter.js maps each lens with an equidistant fisheye model
centred on each half of the image, with a fixed 200° field of view and no
offsets. With those defaults the two lenses do not line up where they meet,
which shows up as a seam in the left/right views.

The two lenses overlap in a band around the seam (each sees more than 180°).
This script samples that band from both lenses and searches for lens
parameters that make the two samples agree:

    fisheyeFov                 shared lens field of view (degrees)
    frontOffsetX/Y, backOffsetX/Y   lens-centre offsets (pixels, in source image units)
    backRoll                   rotation of the back lens about its axis (degrees)

It also measures the per-channel brightness ratio between the lenses in the
band (backGain), so the stitcher can even out exposure.

Usage:
    python scripts/calibrate_stitch.py IMG [IMG ...] --out stitch_params.json
    python scripts/calibrate_stitch.py data/images/images_preview/*.jpg --out stitch_params.json

Per-image fits are regularised towards a shared fit over all given images,
so images with little texture at the seam fall back to the shared values.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

PARAM_NAMES = ["fisheyeFov", "frontOffsetX", "frontOffsetY", "backOffsetX", "backOffsetY", "backRoll"]
DEFAULT = np.array([200.0, 0, 0, 0, 0, 0])
# search scale per parameter (used to normalise the optimiser and the prior)
SCALE = np.array([4.0, 8.0, 8.0, 8.0, 8.0, 1.0])
BOUNDS = [(185, 215), (-40, 40), (-40, 40), (-40, 40), (-40, 40), (-5, 5)]


def load(path, work_width):
    im = Image.open(path).convert("RGB")
    full_w = im.width
    if im.width != work_width:
        im = im.resize((work_width, work_width // 2), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return a, full_w / work_width  # factor from working pixels to source pixels


def lens_coords(sx, sy, sz, p, W, H, lens):
    """Same equidistant model as converter.js, plus backRoll."""
    fov, fox, foy, box, boy, roll = p
    half = np.deg2rad(fov / 2)
    fishW = W / 2
    radius = min(fishW, H) / 2
    if lens == "front":
        theta = np.arctan2(np.hypot(sx, sy), sz)
        psi = np.arctan2(sy, sx)
        cx, cy = fishW / 2 + fox, H / 2 + foy
    else:
        theta = np.arctan2(np.hypot(sx, sy), -sz)
        psi = np.arctan2(sy, -sx) + np.deg2rad(roll)
        cx, cy = fishW + fishW / 2 + box, H / 2 + boy
    r = radius * theta / half
    return cx + r * np.cos(psi), cy - r * np.sin(psi), theta <= half


class Band:
    """Sample directions in the overlap band around the seam (z ≈ 0)."""

    def __init__(self, band_deg=7.0, n_lon=900, n_off=9, max_lat=75):
        # the seam is the great circle z = 0; parametrise it by angle t, and
        # offset d (degrees towards the front lens)
        t = np.deg2rad(np.linspace(0, 360, n_lon, endpoint=False))
        d = np.deg2rad(np.linspace(-band_deg, band_deg, n_off))
        T, D = np.meshgrid(t, d, indexing="ij")
        sx = np.cos(T) * np.cos(D)
        sy = np.sin(T) * np.cos(D)
        sz = np.sin(D)
        keep = np.abs(np.rad2deg(np.arcsin(sy))) <= max_lat  # skip zenith / tripod
        self.sx, self.sy, self.sz = sx[keep], sy[keep], sz[keep]


def sample(img, x, y):
    out = np.empty(x.shape + (img.shape[2],), np.float32)
    for c in range(img.shape[2]):
        out[..., c] = ndimage.map_coordinates(img[..., c], [y, x], order=1, mode="nearest")
    return out


def prep(a):
    """Grey + gradient-ish signal that is robust to exposure differences."""
    g = a.mean(axis=2)
    g = ndimage.gaussian_filter(g, 1.2)
    return np.stack([g], axis=2)


def seam_cost(p, img, band):
    H, W = img.shape[:2]
    xf, yf, okf = lens_coords(band.sx, band.sy, band.sz, p, W, H, "front")
    xb, yb, okb = lens_coords(band.sx, band.sy, band.sz, p, W, H, "back")
    ok = okf & okb & (xf > 1) & (xf < W / 2 - 2) & (xb > W / 2 + 1) & (xb < W - 2) \
        & (yf > 1) & (yf < H - 2) & (yb > 1) & (yb < H - 2)
    if ok.sum() < 200:
        return 1.0
    a = sample(img, xf[ok], yf[ok])[:, 0]
    b = sample(img, xb[ok], yb[ok])[:, 0]
    # normalised cross-correlation -> cost 1 - ncc
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9
    return 1.0 - float((a * b).sum() / den)


def fit(costs, x0, prior=None, prior_w=0.0):
    def f(z):
        p = x0 + z * SCALE
        for v, (lo, hi) in zip(p, BOUNDS):
            if v < lo or v > hi:
                return 10.0
        c = sum(cost(p) for cost in costs) / len(costs)
        if prior is not None:
            c += prior_w * float((((p - prior) / SCALE) ** 2).mean())
        return c

    best = None
    # a few starts: Nelder–Mead is local and the cost has some ripples
    for start in [np.zeros(6), np.array([1, 0, 0, 0, 0, 0.0]), np.array([-1, 0, 0, 0, 0, 0.0])]:
        r = optimize.minimize(f, start, method="Nelder-Mead",
                              options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 1500, "initial_simplex": None})
        if best is None or r.fun < best.fun:
            best = r
    return x0 + best.x * SCALE, best.fun


def gains(p, img_rgb, band):
    H, W = img_rgb.shape[:2]
    xf, yf, okf = lens_coords(band.sx, band.sy, band.sz, p, W, H, "front")
    xb, yb, okb = lens_coords(band.sx, band.sy, band.sz, p, W, H, "back")
    ok = okf & okb
    a = sample(img_rgb, xf[ok], yf[ok]).reshape(-1, 3)
    b = sample(img_rgb, xb[ok], yb[ok]).reshape(-1, 3)
    m = (a.max(1) < 0.97) & (b.max(1) < 0.97) & (a.min(1) > 0.02) & (b.min(1) > 0.02)
    if m.sum() < 100:
        return [1.0, 1.0, 1.0]
    g = np.median(a[m], axis=0) / np.maximum(np.median(b[m], axis=0), 1e-3)
    return [float(np.clip(v, 0.6, 1.6)) for v in g]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="stitch_params.json")
    ap.add_argument("--work-width", type=int, default=2048, help="resample images to this width for fitting")
    ap.add_argument("--prior-weight", type=float, default=0.02,
                    help="pull of per-image fits towards the shared fit (0 = independent)")
    ap.add_argument("--shared-sample", type=int, default=24, help="max images used for the shared fit")
    args = ap.parse_args()

    band = Band()
    imgs = {}
    for path in args.images:
        a, factor = load(path, args.work_width)
        imgs[path] = (a, prep(a), factor)
        print(f"loaded {os.path.basename(path)}", file=sys.stderr)

    # 1) shared fit over (a sample of) all images
    paths = list(imgs)
    step = max(1, len(paths) // args.shared_sample)
    shared_paths = paths[::step][: args.shared_sample]
    costs = [lambda p, g=imgs[k][1]: seam_cost(p, g, band) for k in shared_paths]
    shared, shared_cost = fit(costs, DEFAULT)
    default_cost = sum(c(DEFAULT) for c in costs) / len(costs)
    print(f"shared fit: {dict(zip(PARAM_NAMES, np.round(shared, 2)))}  "
          f"seam error {default_cost:.3f} -> {shared_cost:.3f}", file=sys.stderr)

    # 2) per-image refinement, regularised towards the shared fit
    out = {"model": "equidistant dual fisheye (converter.js) + backRoll + backGain",
           "param_units": "fisheyeFov/backRoll in degrees, offsets in source-image pixels",
           "shared": None, "images": {}}
    factor0 = imgs[paths[0]][2]
    # offsets are stored in source-image pixels; record the source width so the
    # stitcher can rescale them for higher-resolution originals
    out["calibratedWidth"] = int(round(args.work_width * factor0))
    out["shared"] = to_json(shared, factor0)
    for path in paths:
        a, g, factor = imgs[path]
        c0 = seam_cost(DEFAULT, g, band)
        cs = seam_cost(shared, g, band)
        p, c = fit([lambda q: seam_cost(q, g, band)], shared, prior=shared, prior_w=args.prior_weight)
        if c > cs:  # never worse than the shared fit
            p, c = shared, cs
        rec = to_json(p, factor)
        rec["backGain"] = gains(p, a, band)
        rec["seamError"] = {"default": round(c0, 4), "shared": round(cs, 4), "fitted": round(c, 4)}
        out["images"][os.path.basename(path)] = rec
        print(f"{os.path.basename(path):>20}: seam error {c0:.3f} -> {c:.3f}", file=sys.stderr)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}", file=sys.stderr)


def to_json(p, factor):
    d = dict(zip(PARAM_NAMES, [float(v) for v in p]))
    for k in ["frontOffsetX", "frontOffsetY", "backOffsetX", "backOffsetY"]:
        d[k] = round(d[k] * factor, 3)  # working pixels -> source pixels
    d["fisheyeFov"] = round(d["fisheyeFov"], 3)
    d["backRoll"] = round(d["backRoll"], 3)
    return d


if __name__ == "__main__":
    main()
