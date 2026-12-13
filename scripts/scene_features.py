"""
Creative q's: scene features of each point, measured on the images the models rated (no ratings used here).

Panorama (one row per mapped point), from output/results/creative_qs/pano_segmentation.csv
(shares already weighted by true area on the sphere) and the panorama image:
  greenery   tree + grass + plant + flower + palm + field (the ADE20K group of the earlier rq3 'vegetation')
  sky, ceiling, people (= person)
  brightness mean Rec. 709 luma (0.2126 R + 0.7152 G + 0.0722 B on 0-1 sRGB values), weighted by cos(latitude)
Single photos (one row per mapped point x view), from output/results/rq4_agreement/rq3_segmentation.csv
(plain pixel shares of each view) and the view image (plain luma mean).

Writes output/results/creative_qs/scene_features_pano.csv and scene_features_views.csv.
Usage: python scripts/scene_features.py
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from paths import ROOT, RQ4, POINT_POSITIONS

OUT = ROOT / 'output/results/creative_qs'
GREEN = ['tree', 'grass', 'plant', 'flower', 'palm', 'field']
IMG = ROOT / 'data/images/views_v2'


def luma(path, weighted):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float64) / 255
    y = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    if not weighted:
        return float(y.mean())
    h = y.shape[0]
    w = np.cos(np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi)   # row latitude -> cos weight
    return float((y.mean(1) * w).sum() / w.sum())


def feats(df):
    return pd.DataFrame({'greenery': df[GREEN].sum(1), 'sky': df['sky'], 'ceiling': df['ceiling'], 'people': df['person']})


pos = pd.read_csv(POINT_POSITIONS, dtype={'code': str})
codes = pos.code.tolist()

ps = pd.read_csv(OUT / 'pano_segmentation.csv', dtype={'source_image': str}).set_index('source_image')
missing = [c for c in codes if c not in ps.index]
p = feats(ps.loc[[c for c in codes if c in ps.index]])
p['brightness'] = [luma(IMG / c / f'{c}_equirectangular.png', True) for c in p.index]
p.index.name = 'point'
p.to_csv(OUT / 'scene_features_pano.csv', float_format='%.17g')
print(f'pano: {len(p)} points with features; codes without a panorama: {missing}')

vs = pd.read_csv(RQ4 / 'rq3_segmentation.csv', dtype={'source_image': str})
vs = vs[vs.source_image.isin(codes)].reset_index(drop=True)
v = pd.concat([vs[['source_image', 'direction']].rename(columns={'source_image': 'point'}), feats(vs)], axis=1)
v['brightness'] = [luma(IMG / r.point / f'{r.point}_{r.direction}.png', False) for r in v.itertuples()]
v.to_csv(OUT / 'scene_features_views.csv', index=False, float_format='%.17g')
print(f'views: {len(v)} rows for {v.point.nunique()} points')
