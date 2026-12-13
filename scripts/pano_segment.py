"""
Creative q's - semantic segmentation of every 360 panorama (the image the models rated).

Same model as the 8-view file (rq3_segmentation.csv): Mask2Former, Swin-L, ADE20K (150 classes),
facebook/mask2former-swin-large-ade-semantic, run at 640x640.

A panorama is stretched near the top and bottom, and the model learned on normal photos. So:
1. Each panorama is cut into 20 overlapping normal-looking (gnomonic) tiles: 8 at the horizon
   (every 45 deg, 90 deg view), 6 tilted up 40 deg and 6 tilted down 40 deg (110 deg view, past the poles).
   Tiles are taken on the sphere, so they wrap around the left/right edge.
2. Each tile gets per-pixel class scores (softmax class x sigmoid mask, as in the library's own
   semantic post-processing).
3. The scores go back onto a 512x1024 panorama grid, each tile weighted by how close the pixel is
   to the tile centre (cos^4 of the angle), and each grid pixel takes its top class.
4. Class shares are weighted by cos(latitude), the true area of each grid row on the sphere.

Output (new files, nothing else is touched):
  output/results/creative_qs/pano_segmentation.csv  one row per panorama, one column per class (share 0-1)
  output/results/creative_qs/pano_seg_maps/<spot>.png  label map (class index + 1, 0 = none) for checking
Resumable: panoramas already in the csv are skipped.
Usage: python scripts/pano_segment.py [--limit N] [--spots 1,2,3]
"""
import argparse, csv, glob, os, time
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

NAME = 'facebook/mask2former-swin-large-ade-semantic'
OUTDIR = 'output/results/creative_qs'
OUT = f'{OUTDIR}/pano_segmentation.csv'
MAPDIR = f'{OUTDIR}/pano_seg_maps'
T = 640                 # tile size (model's training resolution)
GH, GW = 512, 1024      # panorama grid the votes are gathered on
TILES = [(y, 0, 90) for y in range(0, 360, 45)] + [(y, 40, 110) for y in range(0, 360, 60)] \
      + [(y + 30, -40, 110) for y in range(0, 360, 60)]   # (yaw, pitch, field of view)
# No straight-up / straight-down tile, and the tilted tiles stay low (40 deg) with a wider view (110 deg):
# in the test (J5) a bare dark ceiling seen without its walls came out as 'bottle'. Tilted 40 deg with a
# 110 deg view, each tile still reaches past the pole but always shows the walls below the ceiling.

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--spots', default='')
args = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

proc = AutoImageProcessor.from_pretrained(NAME)
proc.size = {'height': T, 'width': T}
model = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).to(dev).eval()
labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
NC = len(labels)


def rot(yaw, pitch):
    """Camera-to-world rotation. World: x right, y up, z forward (yaw 0, pitch 0)."""
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    return ry @ rx


# Unit direction of every panorama grid pixel (lon -pi..pi left to right, lat +pi/2..-pi/2 top to bottom)
lon = (np.arange(GW) + 0.5) / GW * 2 * np.pi - np.pi
lat = np.pi / 2 - (np.arange(GH) + 0.5) / GH * np.pi
LON, LAT = np.meshgrid(lon, lat)
DIRS = np.stack([np.cos(LAT) * np.sin(LON), np.sin(LAT), np.cos(LAT) * np.cos(LON)], -1)  # GH,GW,3
AREA = np.cos(lat)[:, None].repeat(GW, 1)
AREA = AREA / AREA.sum()

# Precompute, per tile: the sampling grid into the panorama, and where each grid pixel lands in the tile.
TILE_GEOM = []
for yaw, pitch, fov in TILES:
    f = (T / 2) / np.tan(np.deg2rad(fov) / 2)
    u = (np.arange(T) + 0.5 - T / 2) / f
    UX, UY = np.meshgrid(u, -u)
    CAM = np.stack([UX, UY, np.ones_like(UX)], -1)
    CAM /= np.linalg.norm(CAM, axis=-1, keepdims=True)
    R = rot(yaw, pitch)
    w = CAM @ R.T                                           # tile pixel -> world direction
    tlon = np.arctan2(w[..., 0], w[..., 2]); tlat = np.arcsin(np.clip(w[..., 1], -1, 1))
    src = np.stack([(tlon + np.pi) / (2 * np.pi), (np.pi / 2 - tlat) / np.pi], -1)  # 0..1 in pano
    c = DIRS @ R                                            # world -> camera for every grid pixel
    z = c[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        px = c[..., 0] / z * f + T / 2; py = -c[..., 1] / z * f + T / 2
    inside = (z > 1e-6) & (px >= 0) & (px < T) & (py >= 0) & (py < T)
    wt = np.where(inside, np.clip(z, 0, 1) ** 4, 0.0)      # cos^4 of angle from tile centre
    TILE_GEOM.append((src, inside, np.clip(px, 0, T - 1).astype(np.int64),
                      np.clip(py, 0, T - 1).astype(np.int64), wt))


def sample_tile(pano, src):
    """Bilinear lookup with horizontal wrap. pano: H,W,3 uint8; src: T,T,2 in 0..1."""
    H, W = pano.shape[:2]
    x = src[..., 0] * W - 0.5; y = np.clip(src[..., 1] * H - 0.5, 0, H - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    dx = (x - x0)[..., None]; dy = (y - y0)[..., None]
    x0w, x1w = x0 % W, (x0 + 1) % W
    y1 = np.minimum(y0 + 1, H - 1)
    p = pano.astype(np.float32)
    out = (p[y0, x0w] * (1 - dx) * (1 - dy) + p[y0, x1w] * dx * (1 - dy)
           + p[y1, x0w] * (1 - dx) * dy + p[y1, x1w] * dx * dy)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


@torch.no_grad()
def tile_scores(img):
    inp = proc(images=img, return_tensors='pt').to(dev)
    o = model(**inp)
    cls = o.class_queries_logits.softmax(-1)[0, :, :-1]                 # Q,NC
    msk = torch.nn.functional.interpolate(o.masks_queries_logits, size=(T, T),
                                          mode='bilinear', align_corners=False)[0].sigmoid()  # Q,T,T
    return torch.einsum('qc,qhw->chw', cls, msk)                        # NC,T,T


def segment(path):
    pano = np.array(Image.open(path).convert('RGB'))
    acc = torch.zeros(NC, GH, GW, device=dev)
    for (src, inside, px, py, wt) in TILE_GEOM:
        s = tile_scores(sample_tile(pano, src))
        ii = np.nonzero(inside)
        v = s[:, torch.from_numpy(py[ii]).to(dev), torch.from_numpy(px[ii]).to(dev)]
        acc[:, torch.from_numpy(ii[0]).to(dev), torch.from_numpy(ii[1]).to(dev)] += \
            v * torch.from_numpy(wt[ii]).float().to(dev)
    assert int((acc.sum(0) == 0).sum()) == 0, 'grid pixels no tile covers'
    lab = acc.argmax(0).cpu().numpy()
    shares = np.bincount(lab.ravel(), weights=AREA.ravel(), minlength=NC)
    return lab, shares


os.makedirs(MAPDIR, exist_ok=True)
files = sorted(glob.glob('data/images/views_v2/*/*_equirectangular.png'),
               key=lambda p: (len(os.path.basename(os.path.dirname(p))), os.path.basename(os.path.dirname(p))))
want = set(args.spots.split(',')) if args.spots else None
done = set()
if os.path.exists(OUT):
    with open(OUT, encoding='utf-8') as fh:
        done = {r['source_image'] for r in csv.DictReader(fh)}
todo = [p for p in files if os.path.basename(os.path.dirname(p)) not in done
        and (want is None or os.path.basename(os.path.dirname(p)) in want)][: args.limit or None]
print(f'{len(files)} panoramas, {len(done)} done, {len(todo)} to do, device {dev}', flush=True)
new = not os.path.exists(OUT)
with open(OUT, 'a', newline='', encoding='utf-8') as fh:
    wr = csv.writer(fh)
    if new:
        wr.writerow(['source_image'] + labels)
    for i, p in enumerate(todo, 1):
        spot = os.path.basename(os.path.dirname(p)); t0 = time.time()
        lab, sh = segment(p)
        Image.fromarray((lab + 1).astype(np.uint8)).save(f'{MAPDIR}/{spot}.png')
        wr.writerow([spot] + [f'{x:.6f}' for x in sh]); fh.flush()
        top = ', '.join(f'{labels[k]} {sh[k]:.2f}' for k in np.argsort(-sh)[:4])
        print(f'[{i}/{len(todo)}] {spot} {time.time() - t0:.1f}s  {top}', flush=True)
