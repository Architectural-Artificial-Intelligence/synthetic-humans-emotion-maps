"""Supplement file for the chapter (2026-the chapter's supplement file).

    python scripts/supplement_carbon.py
        -> output/supplement_2026-12-11/
           Supplement.pdf, Supplement.md, figures/S01..S15 *.png, turning_per_point.csv, qa.txt

What the chapter promises the supplement holds, drawn for Gemini Carbon like Figs. 3 to 7:
  S1 to S5    the 8-view format, mapped as the panorama maps are (Carbon's 3-run mean; each colour scale runs from
              Carbon's lowest to its highest 8-view score over the 223 points; same drawing as affect_maps_best.py)
  S6 to S10   the single-photo format, the same way (a run's point score = mean of its 8 views)
  S11 to S15  how much PA and NA change between the four level views at each point: Carbon's highest minus lowest
              level view (single photos, each view the mean of 3 runs); dots only, no colour between points
              (turning was never checked for spreading between points, as in turning_maps.py on 12-05)
  Section 4   the full scene-feature results, copied from output/results/creative_qs/SCENE_RESULTS.md
Existing run files only; no model is called. Earlier folders are read, never written.
"""
from __future__ import annotations

import hashlib
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_best as amb  # noqa: E402
import affect_maps_carbon_units as amu  # noqa: E402  (maps with the unit line under the bar)
import basis  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402

ar, am, em, mc, plt = amb.ar, amb.am, amb.em, amb.mc, amb.plt
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

CARBON = "gemini-4-carbon"
OUT = ROOT / "output" / "supplement_2026-12-11"
FIG = OUT / "figures"
AREAS = ["Yaakov garden", "Louis hall, ground floor", "Second floor", "Louis balcony", "Sela hall"]
LEVEL = ["front", "right", "back", "left"]
TEAL = LinearSegmentedColormap.from_list("turn", ["#ffffff", "#cfe9e4", "#7cc2b6", "#2b8a7e", "#0c4f48"])
FORMAT_NAME = {"spot8": "8-view", "v2": "single-photo"}


def fmt_means(f):
    L = basis.long(f, CARBON)
    runs = {s: L.pivot_table(index="point", columns="run", values=s, aggfunc="mean") for s in ("PA", "NA")}
    return pd.DataFrame({s: runs[s].mean(1) for s in ("PA", "NA")})


def set_scale(mb, allc):
    rng = {}
    for s in ("PA", "NA"):
        A = allc.map(mb[s]).astype(float).dropna()
        assert len(A) == 223
        lo, hi = np.floor(A.min() * 10) / 10, np.ceil(A.max() * 10) / 10
        ar.RANGE[s] = (lo, hi)
        st = amb.STEP[s]
        ar.TICKS[s] = [float(t) for t in np.arange(np.ceil(lo / st) * st, hi, st)
                       if t - lo > 0.15 * (hi - lo) and hi - t > 0.1 * (hi - lo)]
        rng[s] = [float(lo), float(hi)]
    return rng


def turning():
    L = basis.long("v2", CARBON)
    L = L[L.direction.isin(LEVEL)]
    v = L.groupby(["point", "direction"])[["PA", "NA"]].mean()
    g = v.groupby("point").agg(lambda x: x.max() - x.min())
    n = L.groupby("point").direction.nunique()
    assert (n.loc[g.index] == 4).all()
    return g


def turning_map(area, mp, dec, gap, vmax, path):
    d, G, _, info = am.prepare(area, mp, dec, {})
    x0, x1, y0, y1 = G["box"]
    M, GAP, LAB, LEG = 0.03, 0.12, 0.15, 0.56
    pw = (ar.FIG_W - 2 * M - GAP) / 2
    ph = pw * (y1 - y0) / (x1 - x0)
    H = LAB + ph + 0.04 + LEG
    r = 0.9 * (x1 - x0) / (pw * 25.4)  # dot radius about 0.9 mm on the page
    fig = plt.figure(figsize=(ar.FIG_W, H), dpi=em.DPI)
    for c, (s, letter) in enumerate((("PA", "a"), ("NA", "b"))):
        left = M + c * (pw + GAP)
        ax = fig.add_axes([left / ar.FIG_W, LEG / H + 0.04 / H, pw / ar.FIG_W, ph / H])
        am.draw_lines(ax, G["g"], 0)
        for code, x, y in d[["code", "x", "y"]].itertuples(index=False):
            val = gap[s].get(str(code), np.nan)
            col = "#ffffff" if np.isnan(val) else TEAL(min(val / vmax[s], 1.0))
            ax.add_patch(Circle((x, y), r, facecolor=col, edgecolor=am.INK, linewidth=0.3, zorder=6))
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5); sp.set_color(am.INK)
        fig.text(left / ar.FIG_W, (H - LAB + 0.02) / H, letter, fontsize=ar.FS, fontweight="bold", color=am.INK,
                 va="bottom", ha="left")
        lg = fig.add_axes([(left + 0.25) / ar.FIG_W, 0.32 / H, (pw - 0.5) / ar.FIG_W, 0.09 / H])
        lg.imshow(TEAL(np.linspace(0, 1, 512))[None, :], extent=[0, vmax[s], 0, 1], aspect="auto")
        lg.set_yticks([]); lg.tick_params(labelsize=ar.FS, length=2, width=0.4)
        for sp in lg.spines.values():
            sp.set_linewidth(0.3)
        ticks = list(np.arange(0, vmax[s] + 1e-9, 2 if s == "PA" else 1))
        lg.set_xticks(ticks); lg.set_xticklabels([f"{t:g}" for t in ticks[:-1]] + [f"{ticks[-1]:g}+"])
        lg.set_xlabel("change between views, PANAS points", fontsize=ar.FS, labelpad=1)
        lg.text(-0.04 * vmax[s], 0.5, s, fontsize=ar.FS, fontweight="bold", ha="right", va="center")
    fig.savefig(path, dpi=em.DPI, facecolor="white")
    plt.close(fig)
    return round(H * 2.54, 2)


def caption_page(pdf, img, cap):
    fig = plt.figure(figsize=(8.27, 11.69))
    im = plt.imread(img)
    h, w = im.shape[:2]
    aw = 0.8; ah = aw * (h / w) * 8.27 / 11.69
    ax = fig.add_axes([0.1, 0.9 - ah, aw, ah]); ax.imshow(im); ax.axis("off")
    fig.text(0.1, 0.88 - ah, "\n".join(textwrap.wrap(cap, 95)), fontsize=9, va="top", family="Times New Roman")
    pdf.savefig(fig); plt.close(fig)


def text_pages(pdf, title, lines):
    wrapped = []
    for ln in lines:
        wrapped += textwrap.wrap(ln, 110) or [""]
    for k in range(0, len(wrapped), 70):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, title if k == 0 else f"{title} (continued)", fontsize=11, fontweight="bold", va="top")
        fig.text(0.07, 0.92, "\n".join(wrapped[k:k + 70]), fontsize=7, va="top", family="DejaVu Sans Mono")
        pdf.savefig(fig); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints()
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    qa, items, k = [mc.fingerprints(), f"model {CARBON}"], [], 0
    for f in ("spot8", "v2"):
        mb = fmt_means(f)
        rng = set_scale(mb, allc)
        sub = FIG / f
        for area in AREAS:
            k += 1
            info = amu.draw_area_units(area, mp, dec, mb, sub)
            src = sub / info["file"]
            dst = FIG / f"S{k:02d}_{FORMAT_NAME[f]}_{info['file']}"
            dst.write_bytes(src.read_bytes())
            name = am.NAME[area]
            cap = (f"Fig. S{k} Gemini Carbon's {FORMAT_NAME[f]} maps of {name} ({info['points']} points): (a) PA and "
                   f"(b) NA, each the mean of three runs, drawn as Figs. 3 to 7. The colour runs from Carbon's lowest "
                   f"to its highest {FORMAT_NAME[f]} score over the 223 points, {rng['PA'][0]:.1f} to {rng['PA'][1]:.1f} "
                   f"for PA and {rng['NA'][0]:.1f} to {rng['NA'][1]:.1f} for NA. The hide-one-point check does not "
                   f"cover this format")
            items.append((dst, cap)); qa.append(json.dumps({"fig": f"S{k}", "format": f, **info, "scale": rng}))
            print(qa[-1], flush=True)
    gap = turning()
    gap.index = gap.index.astype(str)
    gap.round(3).to_csv(OUT / "turning_per_point.csv")
    vmax = {"PA": 10.0, "NA": 5.0}
    for area in AREAS:
        k += 1
        name = am.NAME[area]
        dst = FIG / f"S{k:02d}_turning_{name.replace(',', '').replace(' ', '_')}.png"
        hcm = turning_map(area, mp, dec, gap, vmax, dst)
        sub = gap.loc[gap.index.isin(mp[mp.area == area].code.astype(str))]
        cap = (f"Fig. S{k} How much Gemini Carbon's ratings change as a visitor turns on the spot in {name}: at each "
               f"point, the highest minus the lowest of the four level views, for (a) PA and (b) NA, in PANAS points "
               f"(single photos, each view the mean of three runs). Darker means a larger change; points above "
               f"{vmax['PA']:g} (PA) or {vmax['NA']:g} (NA) take the end colour. Dots only, as turning is not "
               f"interpolated between points")
        items.append((dst, cap))
        qa.append(json.dumps({"fig": f"S{k}", "area": area, "points": int(len(sub)), "height_cm": hcm,
                              "PA_median_gap": round(float(sub.PA.median()), 2), "NA_median_gap": round(float(sub.NA.median()), 2)}))
        print(qa[-1], flush=True)
    scene = (ROOT / "output/results/creative_qs/SCENE_RESULTS.md").read_text(encoding="utf-8").splitlines()
    md = ["# Supplementary material", "",
          "Emotion Maps of Built Urban and Architectural Space: Vision-Language Models Chart Positive and Negative Affect",
          "", "## 1. Maps of the 8-view format (Figs. S1 to S5)", ""]
    for i, (p, cap) in enumerate(items):
        if i == 5:
            md += ["## 2. Maps of the single-photo format (Figs. S6 to S10)", ""]
        if i == 10:
            md += ["## 3. Change between the four level views (Figs. S11 to S15)", ""]
        md += [f"![{p.stem}](figures/{p.name})", "", cap, ""]
    md += ["## 4. Scene features: full results", "", "Source: output/results/creative_qs/SCENE_RESULTS.md", ""] + scene
    (OUT / "Supplement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with PdfPages(OUT / "Supplement.pdf") as pdf:
        text_pages(pdf, "Supplementary material", md[2:3] + ["", "1. Maps of the 8-view format, Figs. S1 to S5",
                   "2. Maps of the single-photo format, Figs. S6 to S10", "3. Change between the four level views, Figs. S11 to S15",
                   "4. Scene features: full results"])
        for p, cap in items:
            caption_page(pdf, p, cap)
        text_pages(pdf, "4. Scene features: full results", scene)
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.suffix in (".png", ".pdf", ".md", ".csv"):
            qa.append(f"{p.relative_to(OUT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print("done", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
