"""
Do the 3 runs (identical requests sent three times) give the same answers?
Per model x input method x score, over all places:
  run means, largest gap between run means, mean |difference| per place between runs,
  Pearson r between runs (do the runs rank places the same way?),
  ICC(A,1) absolute agreement, and a Friedman test for a systematic shift between runs.

    python scripts/run_consistency.py
"""
import csv, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
csv.field_size_limit(10**9)
MODELS = ["gpt-5.4-2026-03-05", "gpt-6.1-sol", "gemini-3.1-pro-preview", "gemini-4-carbon",
          "Qwen3.5-27B", "Qwen3.8-27B", "Kimi-K2.6", "Kimi-K3.1-Pro"]
RUNS = ["", "_run2", "_run3"]
INPUTS = {"v2": "single photo", "spot8": "8 views", "pano": "panorama"}
SCORES = {"net_affect_score": "net", "positive_affect_score": "PA", "negative_affect_score": "NA"}


def place_scores(cond, run, model, score):
    acc = {}
    with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row.get("error") and row.get(score):
                acc.setdefault(row["source_image"], []).append(float(row[score]))
    return {k: np.mean(v) for k, v in acc.items()}  # single photos: mean of the 8 directions


def icc_a1(X):
    """ICC(A,1), two-way, absolute agreement; X = places x runs."""
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


rows = []
for s, sl in SCORES.items():
    for m in MODELS:
        for c, cl in INPUTS.items():
            r = [place_scores(c, run, m, s) for run in RUNS]
            places = sorted(set.intersection(*(set(x) for x in r)))
            X = np.array([[ri[p] for ri in r] for p in places])
            means = X.mean(0)
            mad = np.mean([np.abs(X[:, i] - X[:, j]).mean() for i, j in combinations(range(3), 2)])
            pr = np.mean([stats.pearsonr(X[:, i], X[:, j])[0] for i, j in combinations(range(3), 2)])
            fr = stats.friedmanchisquare(*X.T).pvalue
            rows.append(dict(score=sl, model=m, input=cl, n_places=len(places),
                             run1=means[0], run2=means[1], run3=means[2], max_gap=means.max() - means.min(),
                             mean_abs_diff=mad, pearson_r=pr, icc=icc_a1(X), friedman_p=fr))

out = ROOT / "output/results/rq3_runs/run_consistency.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
print(f"saved {out.relative_to(ROOT)}")
sys.stdout.reconfigure(encoding="utf-8")
for sl in SCORES.values():
    print(f"\n=== {sl} ===  (run means | max gap | mean |diff| per place | r | ICC | Friedman p)")
    for r in rows:
        if r["score"] == sl:
            print(f"{r['model']:24} {r['input']:12} {r['run1']:6.2f} {r['run2']:6.2f} {r['run3']:6.2f} | "
                  f"{r['max_gap']:4.2f} | {r['mean_abs_diff']:4.2f} | {r['pearson_r']:.2f} | {r['icc']:.2f} | {r['friedman_p']:.3f}")
