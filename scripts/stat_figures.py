"""Appendix statistical figures A1 to A3 (2026-12-06). They only plot numbers already in the result files:
  A1  each model's mean PA and NA per image format      output/results/rq2_format/format_effect/level.csv (= RQ2 §1)
  A2  requests per point for ICC 0.90, 8 views + panorama output/results/rq3_runs/runs_needed.csv (95% bootstrap range)
  A3  agreement between the 8 models per format          output/results/rq4_agreement/RQ4_results.md §1 table
Landscape, 12.2 cm wide (Springer text width), 6.5 pt type, PA gold and NA purple as on the maps.
Usage: python scripts/stat_figures.py --dpi 1200 --out output/chapter/figures_landscape_hires"""
import argparse, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "output" / "results"
W = 4.8
FS, FS_SMALL = 6.5, 6.0
INK, MUTED, GRID = "#222222", "#555555", "#e3e3e3"
GOLD = ["#FFD978", "#F29A00", "#DD7A00"]       # map gold stops: light to dark
PURPLE = ["#AFA9EC", "#7F77DD", "#3C3489"]     # map purple stops: light to dark
MODELS = ["GPT-5.4", "GPT Sol", "Gemini 3.1", "Gemini Carbon", "Qwen3.5", "Qwen3.8", "Kimi K2.6", "Kimi K3.1"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.5,
                     "xtick.color": MUTED, "ytick.color": INK, "xtick.major.width": 0.5, "ytick.major.width": 0,
                     "xtick.major.size": 2, "ytick.major.size": 0, "axes.labelcolor": INK})


def style(ax, xlabel):
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=FS, labelpad=2)
    ax.tick_params(labelsize=FS)


def title(fig, H, text):
    fig.text(0.04 / W, 1 - 0.04 / H, text, fontsize=8, fontweight="bold", color=INK, va="top")


def legend(fig, H, items, y_in=0.06, ncol=None):
    fig.legend(handles=items, loc="lower center", bbox_to_anchor=(0.5, y_in / H), ncol=ncol or len(items), frameon=False,
               fontsize=FS, handlelength=1.6, columnspacing=1.6, handletextpad=0.5)


def fig_a1(out, dpi):
    lv = pd.read_csv(RES / "rq2_format" / "format_effect" / "level.csv", keep_default_na=False)
    H = 2.75
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    title(fig, H, "Mean rating per image format (223 points, 3-run means)")
    y = np.arange(len(MODELS))[::-1]
    for k, (s, cols, xl) in enumerate((("PA", GOLD, "PA (10 to 50)"), ("NA", PURPLE, "NA (10 to 50)"))):
        ax = fig.add_axes([(0.78 + k * 2.05) / W, 0.55 / H, 1.85 / W, (H - 0.85) / H])
        d = lv[lv.score == s].set_index("model").loc[MODELS]
        a, b, c = d.mean_single.to_numpy(), d.mean_8views.to_numpy(), d.mean_pano.to_numpy()
        lo, hi = np.minimum.reduce([a, b, c]), np.maximum.reduce([a, b, c])
        ax.hlines(y, lo, hi, color="#bdbdbd", lw=0.8, zorder=2)
        ax.scatter(a, y, s=14, facecolor="white", edgecolor=cols[1], linewidth=0.8, zorder=3, label="single photos")
        ax.scatter(b, y, s=14, marker="s", color=cols[1], linewidth=0, zorder=4, label="8 views")
        ax.scatter(c, y, s=16, marker="D", color=cols[2], linewidth=0, zorder=5, label="panorama")
        style(ax, xl)
        ax.set_yticks(y, MODELS if k == 0 else [""] * len(MODELS))
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        if s == "PA":
            ax.set_xlim(20, 30.5)
        else:
            ax.set_xlim(11.5, 14.5)
    grey = "#777777"
    legend(fig, H, [Line2D([], [], ls="", marker="o", mfc="white", mec=grey, ms=4, label="single photos (mean of 8)"),
                    Line2D([], [], ls="", marker="s", color=grey, ms=3.8, label="8 views in one request"),
                    Line2D([], [], ls="", marker="D", color="#333333", ms=3.6, label="panorama")])
    save(fig, out, "FigA1_format_levels", dpi)


def fig_a2(out, dpi):
    rn = pd.read_csv(RES / "rq3_runs" / "runs_needed.csv", keep_default_na=False)
    H = 2.75
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    title(fig, H, "Requests per point for a reliability (ICC) of 0.90")
    y = np.arange(len(MODELS))[::-1]
    for k, (s, cols) in enumerate((("PA", GOLD), ("NA", PURPLE))):
        ax = fig.add_axes([(0.78 + k * 2.05) / W, 0.55 / H, 1.85 / W, (H - 0.85) / H])
        for dy, fmt, mk, col in ((0.16, "8 views", "s", cols[1]), (-0.16, "panorama", "D", cols[2])):
            d = rn[(rn.score == s) & (rn.input == fmt)].set_index("model").loc[MODELS]
            ax.hlines(y + dy, d.requests_90_lo, d.requests_90_hi, color=col, lw=0.8, alpha=0.8, zorder=2)
            ax.scatter(d.requests_90, y + dy, s=14 if mk == "s" else 15, marker=mk, color=col, linewidth=0, zorder=3)
        style(ax, f"{s}: requests per point (log scale)")
        ax.set_xscale("log")
        ax.set_xlim(0.8, 40)
        ax.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
        ax.minorticks_off()
        ax.axvline(3, color="#9a9a9a", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(3.1, len(MODELS) - 0.45, "3 runs measured", fontsize=FS_SMALL, color=MUTED, va="bottom")
        ax.set_yticks(y, MODELS if k == 0 else [""] * len(MODELS))
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
    grey = "#777777"
    legend(fig, H, [Line2D([], [], ls="", marker="s", color=grey, ms=3.8, label="8 views in one request"),
                    Line2D([], [], ls="", marker="D", color="#333333", ms=3.6, label="panorama"),
                    Line2D([], [], color=grey, lw=0.8, label="95% bootstrap range")])
    save(fig, out, "FigA2_runs_needed", dpi)


def rq4_table():
    """The §1 table of RQ4_results.md: format, score, rho [lo-hi], ICC(C,1) [lo-hi], ICC(A,1) [lo-hi]."""
    md = (RES / "rq4_agreement" / "RQ4_results.md").read_text(encoding="utf-8")
    sec = md.split("## 1.")[1].split("## 2.")[0]
    num = r"([0-9.]+) \[([0-9.]+)–([0-9.]+)\]"
    rows = []
    for line in sec.splitlines():
        m = re.match(r"\| (.+?) \| (PA|NA) \| " + num + r" \| [0-9.]+–[0-9.]+ \| " + num + r" \| " + num + r" \|", line)
        if m:
            g = m.groups()
            rows.append(dict(fmt=g[0], score=g[1], rho=tuple(map(float, g[2:5])), iccc=tuple(map(float, g[5:8])),
                             icca=tuple(map(float, g[8:11]))))
    assert len(rows) == 8, len(rows)
    return pd.DataFrame(rows)


def fig_a3(out, dpi):
    t = rq4_table()
    order = ["single photos, mean of 8 views", "single photos, one view", "8 views", "panorama"]
    labels = ["single photos,\nmean of 8", "single photos,\none view", "8 views", "panorama"]
    H = 2.7
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    title(fig, H, "Agreement between the eight models")
    y = np.arange(len(order))[::-1]
    for k, (s, cols) in enumerate((("PA", GOLD), ("NA", PURPLE))):
        ax = fig.add_axes([(0.84 + k * 2.04) / W, 0.72 / H, 1.74 / W, (H - 1.02) / H])
        d = t[t.score == s].set_index("fmt").loc[order]
        for dy, col_name, mk, col, face in ((0.2, "rho", "o", cols[2], None), (0.0, "iccc", "s", cols[1], None),
                                            (-0.2, "icca", "s", cols[1], "white")):
            v = np.array(d[col_name].tolist())
            ax.hlines(y + dy, v[:, 1], v[:, 2], color=col, lw=0.8, alpha=0.8, zorder=2)
            ax.scatter(v[:, 0], y + dy, s=13, marker=mk, facecolor=face or col, edgecolor=col, linewidth=0.8, zorder=3)
        style(ax, f"{s}: agreement (0 to 1)")
        ax.set_xlim(0.2, 1.0)
        ax.set_yticks(y, labels if k == 0 else [""] * len(order))
        ax.set_ylim(-0.55, len(order) - 0.45)
    grey = "#777777"
    legend(fig, H, [Line2D([], [], ls="", marker="o", color="#333333", ms=3.8, label="mean Spearman ρ (28 pairs)"),
                    Line2D([], [], ls="", marker="s", color=grey, ms=3.6, label="ICC(C,1), consistency"),
                    Line2D([], [], ls="", marker="s", mfc="white", mec=grey, ms=3.6, label="ICC(A,1), absolute"),
                    Line2D([], [], color=grey, lw=0.8, label="95% interval")], y_in=0.02, ncol=2)
    save(fig, out, "FigA3_model_agreement", dpi)


def save(fig, out, name, dpi):
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, facecolor="white", dpi=dpi)
    fig.savefig(p.with_suffix(".pdf"), facecolor="white", dpi=dpi)
    plt.close(fig)
    print(p)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = Path(a.out).resolve()
    fig_a1(o, a.dpi)
    fig_a2(o, a.dpi)
    fig_a3(o, a.dpi)
