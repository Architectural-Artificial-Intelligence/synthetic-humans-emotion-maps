"""v3 (12-11): axis label without "unitless"; writes agreement_dots_v3.png (v2 file kept).
Does each model agree with the rest, and do newer models agree more? (mock-up, 2026-12-11)

    python scripts/agreement_dots.py
        -> output/results/rq4_agreement/model_agreement_2026-12-11/agreement_dots.png and .pdf,
           agreement_dots.csv

Why: the SD disagreement map looked chaotic (authors, 12-10); the ICC matrix has 28 numbers per panel.
Each dot: ICC(A,1) between one model's panorama 3-run means (basis.point_means) and the mean of the other 7 models,
over the 223 points. One row per company, older model (hollow) to newer model (filled), arrow from older to newer.
Background bands: the usual ICC cut-offs (Koo and Li 2016): <0.5 poor, 0.5-0.75 moderate, 0.75-0.9 good, >0.9 excellent.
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
from icc_matrix import icc_a1  # noqa: E402
from paths import POINT_POSITIONS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = ROOT / "output" / "results" / "rq4_agreement" / "model_agreement_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)
PAIRS = [("OpenAI", "gpt-5.4-2026-03-05", "gpt-6.1-sol"), ("Google", "gemini-3.1-pro-preview", "gemini-4-carbon"),
         ("Moonshot", "Kimi-K2.6", "Kimi-K3.1-Pro"), ("Alibaba", "Qwen3.5-27B", "Qwen3.8-27B")]
BANDS = [(0.2, 0.5, "poor", "#f2f2f2"), (0.5, 0.75, "moderate", "#e4e4e4"), (0.75, 0.9, "good", "#d3d3d3"),
         (0.9, 1.0, "excellent", "#c2c2c2")]
INK, PURPLE = "#222222", "#54278f"
SHORT = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
         "gemini-4-carbon": "Gemini Carbon", "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1",
         "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8"}
TOP = len(PAIRS) - 0.15  # top of the plot area, above the newer labels of the top row


def label(ax, x, y, text, above):
    """Model name just above (newer) or below (older) its dot; kept inside the 0.2-1 range at the ends."""
    ha = "left" if x < 0.32 else "right" if x > 0.9 else "center"
    dx = -0.012 if ha == "left" else 0.012 if ha == "right" else 0
    ax.text(x + dx, y + (0.2 if above else -0.2), text, ha=ha, va="bottom" if above else "top", fontsize=FS - 1.6,
            color=PURPLE if above else "#444444")
FS = 7.0


def main():
    models = json.loads((em.RQ1 / "map_check" / "rules.json").read_text(encoding="utf-8"))["models"]
    assert sorted(models) == sorted(m for _, a, b in PAIRS for m in (a, b))
    allc = pd.read_csv(POINT_POSITIONS, dtype={"code": str}).code
    rows = []
    for s in ("PA", "NA"):
        V = pd.DataFrame({m: allc.map(basis.point_means("pano", m)[s]) for m in models}).astype(float).dropna()
        assert len(V) == 223
        for m in models:
            rest = V.drop(columns=m).mean(1)
            rows.append(dict(score=s, model=m, icc_with_other_7=icc_a1(np.column_stack([V[m], rest]))))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(OUT / "agreement_dots_v3.csv", index=False)
    val = T.set_index(["score", "model"]).icc_with_other_7

    W = 12.2 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55), dpi=em.DPI, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.86, bottom=0.19, wspace=0.08)
    for ax, (s, letter) in zip(axes, (("PA", "a"), ("NA", "b"))):
        for lo, hi, lab, col in BANDS:
            ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
            ax.text((lo + hi) / 2, TOP + 0.02, lab, ha="center", va="bottom", fontsize=FS - 1.8, color="#555555")
        for y, (co, old, new) in enumerate(PAIRS[::-1]):
            a, b = val[(s, old)], val[(s, new)]
            ax.annotate("", xy=(b, y), xytext=(a, y),
                        arrowprops=dict(arrowstyle="-|>", color=PURPLE if b > a else "#888888", lw=0.9,
                                        shrinkA=3.2, shrinkB=3.2, mutation_scale=6), zorder=2)
            ax.plot(a, y, "o", ms=4.2, mfc="white", mec=INK, mew=0.8, zorder=3)
            ax.plot(b, y, "o", ms=4.2, mfc=PURPLE, mec=INK, mew=0.6, zorder=3)
            label(ax, a, y, SHORT[old], above=False)
            label(ax, b, y, SHORT[new], above=True)
        ax.set_xlim(0.2, 1)  # no model is below 0.27
        ax.set_ylim(-0.6, TOP)
        ax.set_xticks([0.25, 0.5, 0.75, 0.9, 1])
        ax.set_xticklabels([".25", ".5", ".75", ".9", "1"], fontsize=FS)
        ax.set_yticks(range(len(PAIRS)))
        ax.set_yticklabels([p[0] for p in PAIRS[::-1]], fontsize=FS)
        ax.tick_params(length=2, width=0.4)
        ax.set_xlabel("ICC(A,1) with the other 7 models (0 to 1)", fontsize=FS - 0.5, labelpad=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.4)
        ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=INK, mew=0.8),
         plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc=PURPLE, mec=INK, mew=0.6)]
    fig.legend(h, ["older", "newer"], loc="upper right", ncol=2, frameon=False, fontsize=FS, handletextpad=0.2,
               bbox_to_anchor=(0.99, 1.0))
    p = OUT / "agreement_dots_v3.png"
    fig.savefig(p, dpi=em.DPI, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    print(p)
    print(T.pivot(index="model", columns="score", values="icc_with_other_7").round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
