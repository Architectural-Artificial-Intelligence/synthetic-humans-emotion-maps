"""
RQ3 - semantic segmentation of every perspective view (the images the models saw).

Model: Mask2Former, Swin-L backbone, trained on ADE20K (150 classes),
facebook/mask2former-swin-large-ade-semantic, run at its training resolution
(640x640; the views are square). For each view, the share of pixels per class is saved, so
any grouping can be made later without re-running.

Output: output/results/rq4_agreement/rq3_segmentation.csv - one row per view, one column per
ADE20K class (pixel share, 0-1). Resumable: views already in the file are skipped.
Usage: python scripts/rq3_segment.py [--limit N]
"""
import argparse, csv, glob, os, time
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

NAME = 'facebook/mask2former-swin-large-ade-semantic'
OUT = 'output/results/rq4_agreement/rq3_segmentation.csv'

ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); args = ap.parse_args()
proc = AutoImageProcessor.from_pretrained(NAME)
proc.size = {'height': 640, 'width': 640}  # views are square 1024x1024
model = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).eval()
labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]

files = []
for f in sorted(glob.glob('data/images/views_v2/*/*.png')):
    spot, name = os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]
    d = name[len(spot) + 1:]
    if d != 'equirectangular':
        files.append((spot, d, f))
done = set()
if os.path.exists(OUT):
    with open(OUT, encoding='utf-8') as fh:
        done = {(r['source_image'], r['direction']) for r in csv.DictReader(fh)}
todo = [x for x in files if (x[0], x[1]) not in done][: args.limit or None]
print(f'{len(files)} views, {len(done)} done, {len(todo)} to do', flush=True)

new = not os.path.exists(OUT)
with open(OUT, 'a', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(['source_image', 'direction'] + labels)
    t0 = time.time()
    for i, (spot, d, f) in enumerate(todo, 1):
        im = Image.open(f).convert('RGB')
        with torch.no_grad():
            out = model(**proc(images=im, return_tensors='pt'))
            seg = proc.post_process_semantic_segmentation(out, target_sizes=[im.size[::-1]])[0]
        share = torch.bincount(seg.flatten(), minlength=len(labels)).float() / seg.numel()
        w.writerow([spot, d] + [f'{v:.5f}' for v in share.tolist()])
        fh.flush()
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            print(f'{i}/{len(todo)}  {el / i:.1f}s/view  ~{el / i * (len(todo) - i) / 60:.0f} min left', flush=True)
