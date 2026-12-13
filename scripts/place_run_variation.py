"""
For each place (point): did its answers change significantly across the 3 runs?
Per model x input x score, each place gets a Friedman test: groups = the 3 runs,
blocks = the PANAS items (single photo: items x 8 directions). For net affect the NA items
are sign-flipped so all 20 items count. p-values are corrected over the places with
Benjamini-Hochberg (FDR 5%). Also counts places whose score range across runs is >= 3 / >= 5 points.

    python scripts/place_run_variation.py
"""
import csv, sys, warnings
from pathlib import Path
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
csv.field_size_limit(10**9)
MODELS = ["gpt-5.4-2026-03-05", "gpt-6.1-sol", "gemini-3.1-pro-preview", "gemini-4-carbon",
          "Qwen3.5-27B", "Qwen3.8-27B", "Kimi-K2.6", "Kimi-K3.1-Pro"]
RUNS = ["", "_run2", "_run3"]
INPUTS = {"v2": "single photo", "spot8": "8 views", "pano": "panorama"}
PA = "interested excited strong enthusiastic proud alert inspired determined attentive active".split()
NA = "distressed upset guilty scared hostile irritable ashamed nervous jittery afraid".split()
SCORES = {"net": (PA, NA, "net_affect_score"), "PA": (PA, [], "positive_affect_score"),
          "NA": ([], NA, "negative_affect_score")}


def load(cond, run, model):
    d = {}
    with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("error") or not r.get("net_affect_score"):
                continue
            try:
                d[(r["source_image"], r["direction"])] = r
            except KeyError:
                pass
    return d


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


rows = []
for model in MODELS:
    for cond, cl in INPUTS.items():
        runs = [load(cond, run, model) for run in RUNS]
        keys = set.intersection(*(set(r) for r in runs))
        places = sorted({k[0] for k in keys}, key=lambda x: (len(x), x))
        for sl, (pos, neg, col) in SCORES.items():
            pvals, ranges = [], []
            for p in places:
                ks = sorted(k for k in keys if k[0] == p)
                blocks, score = [], np.zeros(3)
                for k in ks:
                    for it in pos + neg:
                        sign = -1 if it in neg else 1
                        vals = [runs[i][k].get(it, "") for i in range(3)]
                        if all(v not in ("", None) for v in vals):
                            blocks.append([sign * float(v) for v in vals])
                    score += [float(runs[i][k][col]) for i in range(3)]
                score /= len(ks)
                ranges.append(score.max() - score.min())
                B = np.array(blocks)
                if np.all(B == B[:, :1]):
                    pvals.append(1.0)
                else:
                    try:
                        pv = stats.friedmanchisquare(*B.T).pvalue
                        pvals.append(1.0 if np.isnan(pv) else pv)
                    except ValueError:
                        pvals.append(1.0)
            pvals, ranges = np.array(pvals), np.array(ranges)
            q = bh(pvals)
            rows.append(dict(model=model, input=cl, score=sl, n_places=len(places),
                             sig_raw=int((pvals < .05).sum()), sig_fdr=int((q < .05).sum()),
                             range_ge3=int((ranges >= 3).sum()), range_ge5=int((ranges >= 5).sum()),
                             median_range=round(float(np.median(ranges)), 2),
                             max_range=round(float(ranges.max()), 2)))

out = ROOT / "output/results/rq3_runs/place_run_variation.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
sys.stdout.reconfigure(encoding="utf-8")
print(f"saved {out.relative_to(ROOT)}")
for sl in SCORES:
    print(f"\n=== {sl} ===   places | sig p<.05 | sig after FDR | range>=3 | range>=5 | median range | max range")
    for r in rows:
        if r["score"] == sl:
            print(f"{r['model']:24} {r['input']:12} {r['n_places']:4} | {r['sig_raw']:4} | {r['sig_fdr']:4} | "
                  f"{r['range_ge3']:4} | {r['range_ge5']:4} | {r['median_range']:5} | {r['max_range']:5}")
