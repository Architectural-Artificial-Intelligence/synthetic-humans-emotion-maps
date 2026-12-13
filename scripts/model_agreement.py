"""
Do different models feel the same way about the same place? Mean of 3 runs per place.
Basis (step 1, 2026-12-03): the points on the plans (basis.py), and PA added; before, net and NA at all points.
Per format and score: mean pairwise Pearson r / Spearman rho between models, range of model means,
and pairwise overlap of each model's 10 highest / 10 lowest places.

    python scripts/model_agreement.py
"""
import csv, sys, numpy as np
from pathlib import Path
from itertools import combinations
from scipy import stats
csv.field_size_limit(10**9); sys.stdout.reconfigure(encoding="utf-8")
M={"gpt-5.4-2026-03-05":"GPT-5.4","gpt-6.1-sol":"GPT Sol","gemini-3.1-pro-preview":"Gemini 3.1","gemini-4-carbon":"Gemini Carbon","Qwen3.5-27B":"Qwen3.5","Qwen3.8-27B":"Qwen3.8","Kimi-K2.6":"Kimi K2.6","Kimi-K3.1-Pro":"Kimi K3.1"}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_coherence import place_means  # noqa: E402  (3-run means, pooled over views)
from basis import POINT_SET  # noqa: E402
def place(cond,m,col):
    return {p:v for p,v in place_means(cond,m,col).items() if p in POINT_SET}
for cond in ("v2","spot8","pano"):
  for col in ("positive_affect_score","negative_affect_score","net_affect_score"):
    S={M[m]:place(cond,m,col) for m in M}; P=sorted(set.intersection(*(set(s) for s in S.values())))
    X=np.array([[S[n][p] for p in P] for n in S])
    rp=[np.corrcoef(X[a],X[b])[0,1] for a,b in combinations(range(8),2)]
    rs=[stats.spearmanr(X[a],X[b])[0] for a,b in combinations(range(8),2)]
    means=X.mean(1)
    # top10/bottom10 overlap pairwise
    top=[len(set(np.argsort(-X[a])[:10])&set(np.argsort(-X[b])[:10])) for a,b in combinations(range(8),2)]
    bot=[len(set(np.argsort(X[a])[:10])&set(np.argsort(X[b])[:10])) for a,b in combinations(range(8),2)]
    print(f"{cond:5} {col[:3]} r mean {np.mean(rp):.2f} ({min(rp):.2f}-{max(rp):.2f}) rho {np.mean(rs):.2f} | model means {means.min():.1f}-{means.max():.1f} | top10 overlap {np.mean(top):.1f} ({min(top)}-{max(top)}) bottom10 {np.mean(bot):.1f} ({min(bot)}-{max(bot)})")
