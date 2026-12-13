"""Sample panoramas for the chapter (rule: output/chapter/sample_panoramas_2026-12-08/RULE.md).
    python scripts/sample_panoramas.py --sheet   -> shortlist.csv, contact_sheet.jpg (for the by-eye picks)
    python scripts/sample_panoramas.py           -> sample_panoramas.png (600 dpi), .pdf, picks.csv, qa.txt
Existing images and scores only. No model is run, and no plan is read.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/chapter/sample_panoramas_2026-12-08"
VIEWS = ROOT / "data/images/views_v2"
POINTS = ROOT / "output/results/rq1_maps_direction/map_points.csv"
SEG = ROOT / "output/results/creative_qs/pano_segmentation.csv"
SEG_MAPS = ROOT / "output/results/creative_qs/pano_seg_maps"
GREEN = ["tree", "grass", "plant"]
PERSON = 13  # label value in pano_seg_maps = class index + 1; person is class 12 (checked in qa.txt)
# Picked 2026-12-08 from contact_sheet.jpg, images only: 62 = planted paths with the building behind,
# 126 = open paving, the pool, and the concert hall's glass front. The first hall pick (B4, the auditorium)
# was swapped for D8, the foyer along the glass front, once the rule's highest-PA point (J1) also showed
# the auditorium; no candidate's score was looked at. See NOTES.md.
BY_EYE = {"garden": "62", "square": "126", "hall": "D8"}
# What the rule's points show (read off the images after the rule picked them):
PLACE = {"J1": "concert hall, upper seats", "A6": "backstage, ground floor"}
CM = 1 / 2.54
FS = 7.5


def points():
    return pd.read_csv(POINTS, dtype={"code": str})


def by_rule(m):
    pa = m[m.PA_pano_n == 8].sort_values("PA_pano_z", ascending=False)
    na = m[m.NA_pano_n == 8].sort_values("NA_pano_z", ascending=False)
    best = pa.iloc[0]
    return best, na[na.code != best.code].iloc[0]


def shortlists(m, used):
    seg = pd.read_csv(SEG, dtype={"source_image": str})
    seg.columns = [c.strip() for c in seg.columns]
    seg["green"] = seg[GREEN].sum(axis=1)
    g = m[(m.area == "Yaakov garden") & ~m.code.isin(used)].merge(
        seg[["source_image", "green"]], left_on="code", right_on="source_image", validate="1:1")
    inside = m[((m.area == "Louis hall, ground floor") & m.code.str[0].isin(list("ABCDE")))
               | (m.area == "Louis balcony")]
    return {"garden": g.sort_values("green", ascending=False).code.head(8).tolist(),
            "square": g.sort_values("green").code.head(8).tolist(),
            "hall": [c for c in inside.code if c not in used]}


def pano(code):
    return Image.open(VIEWS / code / f"{code}_equirectangular.png").convert("RGB")


def band(im):
    w, h = im.size
    return im.crop((0, h // 4, w, 3 * h // 4))  # 45 degrees above to 45 degrees below the horizon


def blur_people(code, im):
    lab = Image.open(SEG_MAPS / f"{code}.png")
    if lab.size != im.size:
        lab = lab.resize(im.size, Image.NEAREST)
    person = np.array(lab) == PERSON
    mask = Image.fromarray((person * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    return Image.composite(im.filter(ImageFilter.GaussianBlur(8)), im, mask), float(person.mean())


def sheet(m):
    best, worst = by_rule(m)
    sl = shortlists(m, {best.code, worst.code})
    rows = [(k, c) for k in ("garden", "square", "hall") for c in sl[k]]
    pd.DataFrame(rows, columns=["group", "code"]).to_csv(OUT / "shortlist.csv", index=False, encoding="utf-8")
    tw, th, lab, ncol = 320, 80, 18, 6
    S = Image.new("RGB", (ncol * tw, -(-len(rows) // ncol) * (th + lab)), "white")
    d = ImageDraw.Draw(S)
    f = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for i, (k, c) in enumerate(rows):
        x, y = (i % ncol) * tw, (i // ncol) * (th + lab)
        S.paste(band(pano(c)).resize((tw - 4, th)), (x, y + lab))
        d.text((x + 2, y + 1), f"{k} {c}", fill="black", font=f)
    S.save(OUT / "contact_sheet.jpg", quality=85)
    print(len(rows), "thumbnails in contact_sheet.jpg")


def figure(m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    best, worst = by_rule(m)
    area = dict(zip(m.code, m.area))
    panels = [("a", "Yaakov Garden", BY_EYE["garden"]), ("b", "Culture Square", BY_EYE["square"]),
              ("c", "Ground-floor foyer", BY_EYE["hall"]),
              ("d", f"Highest PA: {PLACE[best.code]}", best.code),
              ("e", f"Highest NA: {PLACE[worst.code]}", worst.code)]
    assert all(p[2] for p in panels), "fill BY_EYE from contact_sheet.jpg first"
    assert len({p[2] for p in panels}) == 5, "a point is used twice"
    W, gap = 12.2 * CM, 0.1 * CM
    ph = W / 4
    H = 5 * ph + 4 * gap
    fig = plt.figure(figsize=(W, H))
    qa, picks = [], []
    for i, (k, label, code) in enumerate(panels):
        im, share = blur_people(code, pano(code))
        ax = fig.add_axes([0, 1 - (i + 1) * ph / H - i * gap / H, 1, ph / H])
        ax.imshow(np.asarray(band(im)), interpolation="lanczos")
        ax.set_axis_off()
        ax.text(0.006, 0.955, f"{k}  {label}", transform=ax.transAxes, fontsize=FS, va="top", ha="left",
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))
        src = VIEWS / code / f"{code}_equirectangular.png"
        r = m[m.code == code].iloc[0]
        picks.append(dict(panel=k, label=label, code=code, area=r.area, PA_pano_z=r.PA_pano_z,
                          NA_pano_z=r.NA_pano_z, person_share=round(share, 6),
                          sha256=hashlib.sha256(src.read_bytes()).hexdigest()[:16]))
    fig.savefig(OUT / "sample_panoramas.png", dpi=600)
    fig.savefig(OUT / "sample_panoramas.pdf")
    pd.DataFrame(picks).round(6).to_csv(OUT / "picks.csv", index=False, encoding="utf-8")
    seg = pd.read_csv(SEG, dtype={"source_image": str}).set_index("source_image")
    for p in picks:  # the person label must match the CSV's person share for the same image
        qa.append(f"{p['code']}: person share mask {p['person_share']:.4f} vs csv {seg.loc[p['code'], 'person']:.4f}")
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print(pd.DataFrame(picks).to_string(index=False)); print("\n".join(qa))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sheet(points()) if a.sheet else figure(points())
