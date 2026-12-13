"""
RQ: how many runs does each model need before its answer becomes stable?

One "run" = one identical request per place. From the 3 runs we estimate how reliable ONE run is,
then use the Spearman-Brown formula to predict how many runs must be averaged to reach a target.

  rel1        reliability of one run = ICC(A,1), absolute agreement over places x runs
              (penalises both re-ranking places and a whole run shifting up or down)
  k_80/90/95  runs needed so the mean of k runs reaches reliability .80 / .90 / .95
              k = R(1 - rel1) / (rel1 (1 - R)), rounded up
  k90 CI      95% bootstrap range of k_90 (resampling places), because 3 runs is a small base
  k_noise10   runs needed so that run noise is <= 10% of the spread between places
              (noise ratio = within-place run SD / SD across places; shrinks with sqrt(k))
  check       observed r(one run, mean of the other two) vs the value Spearman-Brown predicts
              (sqrt(rel1 * rel2)); if they match, the formula is trustworthy for these data

Inputs: "single photo" = mean of the 8 single-direction requests (so one run is already 8 requests);
"single photo, 1 direction" = each direction on its own, averaged over the 8 directions (fair comparison
with 8 views / panorama, which are ONE request per place).

Per request (step 2, 2026-12-03): requests_per_run (8 for the mean of 8 single photos, else 1),
requests_90 = k_90 x requests_per_run (and its 95% range), and rel_8_requests = the projected reliability of a
point score that costs 8 requests: one run for the mean of 8 single photos (rel1), else 8 runs projected with
Spearman-Brown, 8 rel1 / (1 + 7 rel1). Beyond 3 runs this is a projection, assuming exchangeable runs.
A single direction measures one view, not the point.

    python scripts/runs_needed.py      -> output/results/rq3_runs/runs_needed.csv + printed summary

Basis (step 1, 2026-12-03): the points on the plans (basis.py); before, all points.
"""
import csv, math, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ3  # noqa: E402
from basis import POINT_SET  # noqa: E402
MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
RUNS = ["", "_run2", "_run3"]
SCORES = {"net": "net_affect_score", "PA": "positive_affect_score", "NA": "negative_affect_score"}
DIRS = ["front", "right", "back", "left", "front-up", "right-up", "back-up", "left-up"]
BOOT = 1000


def read(cond, run, model, col):
    """{(place, direction): score}"""
    out = {}
    with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("error") and r.get("model") and r.get(col) and r["source_image"] in POINT_SET:  # a rating needs a model name: each file's AVERAGE summary row has none (filed under point 1)
                out[(r["source_image"], r["direction"])] = float(r[col])
    return out


def matrix(runs, key_filter=None):
    """places x 3 runs; a place's score is the mean over its (kept) directions."""
    per = []
    for d in runs:
        acc = {}
        for (p, dr), v in d.items():
            if key_filter is None or key_filter(dr):
                acc.setdefault(p, []).append(v)
        per.append({p: np.mean(v) for p, v in acc.items()})
    places = sorted(set.intersection(*(set(x) for x in per)))
    return np.array([[x[p] for x in per] for p in places])


def icc_a1(X):
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def k_needed(rel1, R):
    if rel1 <= 0:
        return math.inf
    return max(1, math.ceil(R * (1 - rel1) / (rel1 * (1 - R)) - 1e-9))


def noise_ratio(X):
    within = np.sqrt(X.var(1, ddof=1).mean())
    return within / X.mean(1).std(ddof=1)


def sb_check(X):
    rel1 = icc_a1(X)
    rel2 = 2 * rel1 / (1 + rel1)
    obs = np.mean([np.corrcoef(X[:, i], X[:, [j for j in range(3) if j != i]].mean(1))[0, 1] for i in range(3)])
    return obs, math.sqrt(max(rel1, 0) * rel2)


def stats_for(mats):
    """mats: list of places x runs matrices (one per direction for the 1-direction case; else one)."""
    rel1 = np.mean([icc_a1(X) for X in mats])
    noise = np.mean([noise_ratio(X) for X in mats])
    obs, pred = np.mean([sb_check(X) for X in mats], axis=0)
    rng = np.random.default_rng(0)
    kb = []
    n = len(mats[0])
    assert all(len(X) == n for X in mats)  # same places, same order (sorted) in every direction matrix
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)  # one resample of places, shared by the 8 directions (12-03 check: was one per direction)
        kb.append(k_needed(np.mean([icc_a1(X[idx]) for X in mats]), .90))
    lo, hi = np.percentile(kb, [2.5, 97.5])
    return dict(rel1=rel1, k_80=k_needed(rel1, .80), k_90=k_needed(rel1, .90), k_95=k_needed(rel1, .95),
                k90_lo=int(lo), k90_hi=int(hi), noise_pct_1run=100 * noise,
                k_noise10=max(1, math.ceil((noise / 0.10) ** 2 - 1e-9)),
                r_obs_1_vs_mean2=obs, r_pred_1_vs_mean2=pred)


rows = []
for m, ml in MODELS.items():
    for sl, col in SCORES.items():
        v2 = [read("v2", r, m, col) for r in RUNS]
        cases = {
            "single photo (mean of 8)": [matrix(v2)],
            "single photo, 1 direction": [matrix(v2, key_filter=lambda d, dd=dd: d == dd) for dd in DIRS],
            "8 views": [matrix([read("spot8", r, m, col) for r in RUNS])],
            "panorama": [matrix([read("pano", r, m, col) for r in RUNS])],
        }
        for inp, mats in cases.items():
            st = stats_for(mats)
            rpr = 8 if inp == "single photo (mean of 8)" else 1  # step 2: requests per point in one run
            r1 = st["rel1"]
            st.update(requests_per_run=rpr, requests_90=st["k_90"] * rpr, requests_90_lo=st["k90_lo"] * rpr,
                      requests_90_hi=st["k90_hi"] * rpr, rel_8_requests=r1 if rpr == 8 else 8 * r1 / (1 + 7 * r1))
            rows.append(dict(model=ml, score=sl, input=inp, n_places=len(mats[0]), **st))

out = RQ3 / "runs_needed.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})  # 6 decimals: no double rounding (12-03)
print(f"saved {out.relative_to(ROOT)}")

for sl in SCORES:
    print(f"\n=== {sl} ===   rel1 | runs for .80 .90 (95% range) .95 | noise% 1 run -> runs for noise<=10% | SB check obs/pred")
    for r in rows:
        if r["score"] == sl:
            print(f"{r['model']:14} {r['input']:27} {r['rel1']:.2f} | {r['k_80']:>3} {r['k_90']:>3} ({r['k90_lo']}-{r['k90_hi']}) "
                  f"{r['k_95']:>3} | {r['noise_pct_1run']:5.1f}% -> {r['k_noise10']:>3} | {r['r_obs_1_vs_mean2']:.3f}/{r['r_pred_1_vs_mean2']:.3f}")
