"""v3 (12-11, authors: units on every figure): colour bar titled "ICC"; writes icc_matrix_units.png.
How alike the eight models score the 223 points: pairwise ICC(A,1) matrices for PA and NA (v2 2026-12-11: chapter names, uncut labels, visible panel letters).

    python scripts/icc_matrix_v2.py
        -> output/results/rq4_agreement/model_agreement_2026-12-11/icc_matrix.png and .pdf, icc_matrix.csv

Why: the SD disagreement map looked chaotic (authors, 12-10); the authors suggested a matrix of ICC between models.
Each cell: ICC(A,1), absolute agreement, of two models' panorama 3-run means (basis.point_means) over the 223 points.
Absolute agreement, so a model that scores lower everywhere agrees less. Older four first, then newer four,
companies in the same order in both blocks, so the newer-newer block sits bottom right.
Reads existing run files only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import basis  # noqa: E402
import emotion_maps as em  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = ROOT / "output" / "results" / "rq4_agreement" / "model_agreement_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = [("gpt-5.4-2026-03-05", "GPT-5.4"), ("gemini-3.1-pro-preview", "Gemini 3.1"), ("Qwen3.5-27B", "Qwen3.5"),
         ("Kimi-K2.6", "Kimi K2.6"), ("gpt-6.1-sol", "GPT Sol"), ("gemini-4-carbon", "Gemini Carbon"),
         ("Qwen3.8-27B", "Qwen3.8"), ("Kimi-K3.1-Pro", "Kimi K3.1")]
PURPLE = LinearSegmentedColormap.from_list("w_purple", ["#ffffff", "#dadaeb", "#bcbddc", "#9e9ac8", "#756bb1", "#54278f",
                                                        "#3f007d"], N=4096)
FS = 7.0


def icc_a1(x):
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


FIG = None


def fig_ax(c, side, W, H):
    global FIG
    if FIG is None:
        FIG = plt.figure(figsize=(W, H), dpi=em.DPI)
    x0 = (0.165, 0.565)[c]
    return FIG.add_axes([x0, 0.29, side, side * W / H])


def main():
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    assert sorted(models) == sorted(m for m, _ in ORDER)
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    names = [n for _, n in ORDER]
    mats, rows = {}, []
    for s in ("PA", "NA"):
        V = pd.DataFrame({n: allc.map(basis.point_means("pano", m)[s]) for m, n in ORDER}).astype(float).dropna()
        assert len(V) == 223
        M = pd.DataFrame(np.nan, index=names, columns=names)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if j <= i:
                    M.loc[a, b] = 1.0 if i == j else icc_a1(V[[a, b]].to_numpy())
        mats[s] = M
        blk = lambda I, J: np.nanmean([M.iloc[i, j] for i in I for j in J if j < i])
        old, new = range(4), range(4, 8)
        same_co = np.mean([M.iloc[i + 4, i] for i in range(4)])
        rows.append(dict(score=s, older_pairs=blk(old, old), newer_pairs=blk(new, new),
                         older_vs_newer=np.nanmean([M.iloc[i, j] for i in new for j in old]), same_company=same_co))
        M.round(3).to_csv(OUT / f"icc_matrix_{s}.csv")
    summary = pd.DataFrame(rows).set_index("score").round(3)
    summary.to_csv(OUT / "icc_matrix_summary.csv")

    W = 12.2 / 2.54
    H = W * 0.61
    side = 0.36                      # panel width as a share of the figure width
    for c, (s, letter) in enumerate((("PA", "a"), ("NA", "b"))):
        ax = fig_ax(c, side, W, H)
        M = mats[s].to_numpy()
        ax.imshow(np.ma.masked_invalid(M), cmap=PURPLE, vmin=0, vmax=1)
        for i in range(8):
            for j in range(i + 1):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=FS - 1.5,
                        color="white" if v > 0.6 else "#222222")
        ax.plot([-0.5, 3.5, 3.5], [3.5, 3.5, 7.5], color="#222222", lw=0.6)  # newer x older block
        ax.set_xticks(range(8))
        ax.set_xticklabels(names, rotation=90, fontsize=FS)
        ax.set_yticks(range(8))
        ax.set_yticklabels(names if c == 0 else [], fontsize=FS)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-0.5, -0.7, letter, fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=False)
    hb = side * W / H
    cb = FIG.add_axes([0.945, 0.29, 0.014, hb])
    cb.imshow(PURPLE(np.linspace(1, 0, 512))[:, None], aspect="auto", extent=[0, 1, 0, 1])
    cb.set_xticks([])
    cb.yaxis.tick_right()
    cb.set_yticks([0, 0.5, 1])
    cb.set_yticklabels(["0", ".5", "1"], fontsize=FS)
    cb.tick_params(length=2, width=0.4)
    cb.set_title("ICC", fontsize=FS, pad=4)  # unitless, 0 to 1
    for sp in cb.spines.values():
        sp.set_linewidth(0.3)
    fig = FIG
    p = OUT / "icc_matrix_units.png"
    fig.savefig(p, dpi=em.DPI, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    print(p)
    for s in ("PA", "NA"):
        print(s)
        print(mats[s].round(2).to_string())
    print(summary.to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
