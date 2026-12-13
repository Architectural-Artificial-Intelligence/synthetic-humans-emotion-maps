"""
Emotional profile of each model (mean of 3 runs; all 243 places).
 1. profile: mean PA / NA / net, spread across places, top items, input effect, stability
 2. how similarly models rank places (Pearson r of net affect between models, per input)
 3. which feelings each model uses (item means) + clustering of models on item profiles
    python scripts/model_profiles.py
"""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram

ROOT = Path(__file__).resolve().parent.parent
csv.field_size_limit(10**9)
sys.stdout.reconfigure(encoding="utf-8")
MODELS = ["gpt-5.4-2026-03-05", "gpt-6.1-sol", "gemini-3.1-pro-preview", "gemini-4-carbon",
          "Qwen3.5-27B", "Qwen3.8-27B", "Kimi-K2.6", "Kimi-K3.1-Pro"]
SHORT = ["GPT-5.4", "GPT Sol", "Gem 3.1", "Gem Carbon", "Qwen3.5", "Qwen3.8", "Kimi K2.6", "Kimi K3.1"]
RUNS = ["", "_run2", "_run3"]
INPUTS = {"v2": "single", "spot8": "8views", "pano": "pano"}
PA = "interested excited strong enthusiastic proud alert inspired determined attentive active".split()
NA = "distressed upset guilty scared hostile irritable ashamed nervous jittery afraid".split()
COLS = PA + NA + ["positive_affect_score", "negative_affect_score", "net_affect_score"]


def load(cond, model):
    """place -> vector of COLS, averaged over directions and runs"""
    acc = {}
    for run in RUNS:
        with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("error") or not r.get("net_affect_score"):
                    continue
                v = [float(r[c]) if r.get(c) not in ("", None) else np.nan for c in COLS]
                acc.setdefault(r["source_image"], []).append(v)
    return {k: np.nanmean(np.array(v), 0) for k, v in acc.items()}


D = {(m, c): load(c, m) for m in MODELS for c in INPUTS}
places = sorted(set.intersection(*(set(d) for d in D.values())), key=lambda x: (len(x), x))
A = {k: np.array([d[p] for p in places]) for k, d in D.items()}   # places x COLS
ix = {c: i for i, c in enumerate(COLS)}
print(f"{len(places)} places common to all models and inputs\n")

print("1. PROFILE (mean over places; all inputs pooled unless stated)")
print(f"{'model':11} {'PA':>5} {'NA':>5} {'net':>5} | {'netSD':>5} | {'single':>6} {'8views':>6} {'pano':>6} | top 3 positive items | top 2 negative items")
for m, s in zip(MODELS, SHORT):
    X = np.vstack([A[(m, c)] for c in INPUTS])
    nets = [A[(m, c)][:, ix['net_affect_score']].mean() for c in INPUTS]
    sd = np.mean([A[(m, c)][:, ix['net_affect_score']].std(ddof=1) for c in INPUTS])
    im = X.mean(0)
    tp = sorted(PA, key=lambda i: -im[ix[i]])[:3]; tn = sorted(NA, key=lambda i: -im[ix[i]])[:2]
    print(f"{s:11} {im[ix['positive_affect_score']]:5.1f} {im[ix['negative_affect_score']]:5.1f} {im[ix['net_affect_score']]:5.1f} | {sd:5.2f} | "
          f"{nets[0]:6.1f} {nets[1]:6.1f} {nets[2]:6.1f} | " + ", ".join(f"{i} {im[ix[i]]:.2f}" for i in tp) + " | "
          + ", ".join(f"{i} {im[ix[i]]:.2f}" for i in tn))

print("\n2. DO MODELS AGREE WHICH PLACES FEEL BETTER? Pearson r of net affect between models")
for c, cl in INPUTS.items():
    M = np.corrcoef([A[(m, c)][:, ix['net_affect_score']] for m in MODELS])
    print(f"\n  {cl}")
    print("  " + " " * 11 + "".join(f"{s[:9]:>10}" for s in SHORT))
    for i, s in enumerate(SHORT):
        print(f"  {s:11}" + "".join(f"{M[i, j]:10.2f}" for j in range(len(MODELS))))
    off = M[np.triu_indices(len(MODELS), 1)]
    print(f"  mean r between models: {off.mean():.2f} (range {off.min():.2f} to {off.max():.2f})")
    print("  mean r of each model with the others: " + ", ".join(f"{s} {(M[i].sum()-1)/(len(MODELS)-1):.2f}" for i, s in enumerate(SHORT)))

print("\n  same input, net: mean r between the 3 inputs within each model")
for m, s in zip(MODELS, SHORT):
    v = [A[(m, c)][:, ix['net_affect_score']] for c in INPUTS]
    r = np.corrcoef(v)[np.triu_indices(3, 1)]
    print(f"  {s:11} single~8views {r[0]:.2f}  single~pano {r[1]:.2f}  8views~pano {r[2]:.2f}")

print("\n3. HOW EACH MODEL USES THE 20 FEELINGS (item mean, all inputs pooled; 1 = not at all, 5 = extremely)")
prof = np.array([np.vstack([A[(m, c)] for c in INPUTS]).mean(0)[:20] for m in MODELS])
print(f"{'item':13}" + "".join(f"{s[:9]:>10}" for s in SHORT))
for j, it in enumerate(PA + NA):
    print(f"{it:13}" + "".join(f"{prof[i, j]:10.2f}" for i in range(len(MODELS))))
print("\n  item-use spread: SD of the item means within each model (how differentiated its feeling vocabulary is)")
print("  " + ", ".join(f"{s} PA {prof[i, :10].std():.2f} / NA {prof[i, 10:].std():.2f}" for i, s in enumerate(SHORT)))
print("\n  items that vary most across places (SD across places, pooled inputs) per model, top 4:")
for m, s in zip(MODELS, SHORT):
    X = np.vstack([A[(m, c)] for c in INPUTS])[:, :20]
    sds = X.std(0, ddof=1); o = np.argsort(-sds)[:4]
    print(f"  {s:11} " + ", ".join(f"{(PA+NA)[k]} {sds[k]:.2f}" for k in o))

# cluster models on centred item profile (shape, not level) and on raw profile
Z = linkage(prof, "average", metric="euclidean")
print("\n  clustering on raw item profile (level + shape):", dendrogram(Z, labels=SHORT, no_plot=True)["ivl"])
print("  merge heights:", np.round(Z[:, 2], 2).tolist())
pc = prof - prof.mean(1, keepdims=True)
Z2 = linkage(pc, "average", metric="correlation")
print("  clustering on item shape (correlation):", dendrogram(Z2, labels=SHORT, no_plot=True)["ivl"])
print("  merge heights:", np.round(Z2[:, 2], 3).tolist())
