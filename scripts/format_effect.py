"""
RQ: does the way a space is shown (single photo, 8 views at once, panorama) change how the AI feels about it?
All 8 models, every place scored as the mean of its 3 runs.

  1 level    mean PA / NA / net per format; paired shift between formats (Cohen d of the paired change,
             % of places that move in the same direction); compared with the largest gap between
             the 3 run means of one format (how much a mere repeat moves the average)
  2 ranking  r between formats (do they order the places the same way?), the r expected if the formats
             measured exactly the same thing and only run noise differed ("ceiling" = sqrt(relA * relB),
             rel = reliability of a 3-run mean), and r / ceiling (1 = format only adds noise)
             top-10 / bottom-10 overlap: of a format's 10 warmest / coldest places, how many are also
             in the other format's 10
  3 places   is the format shift a property of the place? mean pairwise r of per-place shifts between
             models; places whose net moves most (averaged over models) when shown as a panorama
             instead of single photos

"single photo" = mean of the 8 single-direction requests.

    python scripts/format_effect.py   -> output/results/rq2_format/format_effect/*.csv + printed summary

Basis (step 1, 2026-12-03): the points on the plans; places_by_pano_shift now has PA, NA and net.
Step 2 (2026-12-03): ranking.csv adds 'spearman' (rank correlation, means rounded to 9 decimals so equal
means tie; the ceiling is for Pearson r and is not applied to it). place_shift_consistency.csv adds the
two steps of the split: 8 views - single photos (the same 8 images, rated together vs one at a time) and
panorama - 8 views.
Step-2 review (2026-12-04): a small per-point shift is noisy, which lowers its correlation between models. For each
model and step, rel_shift = 1 - (run-noise variance of the shift) / (variance of the shift over points), where the
run-noise variance of a 3-run mean is its run-to-run variance / 3 (for single photos, of the per-run mean of the
8 views). place_shift_consistency.csv adds rel_shift_* (mean over models) and r_disatt_* (each pair's r divided by
sqrt(rel_a rel_b), mean over the 28 pairs): the between-model r the shifts would have without run noise.
"""
import csv, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ2  # noqa: E402
from basis import POINT_SET  # noqa: E402
OUT = RQ2 / "format_effect"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
RUNS = ["", "_run2", "_run3"]
FORMATS = {"v2": "single", "spot8": "8views", "pano": "pano"}
SCORES = {"net": "net_affect_score", "PA": "positive_affect_score", "NA": "negative_affect_score"}
PAIRS = [("single", "8views"), ("single", "pano"), ("8views", "pano")]


def read(cond, run, model):
    acc, text = {}, {}
    with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("error") or not r.get("model") or not r.get("net_affect_score"):  # a rating needs a model name: each file's AVERAGE summary row has none (filed under point 1)
                continue
            a = acc.setdefault(r["source_image"], {s: [] for s in SCORES})
            for s, col in SCORES.items():
                a[s].append(float(r[col]))
            text.setdefault(r["source_image"], (r.get("reasoning") or "").strip())
    return {p: {s: np.mean(v) for s, v in a.items()} for p, a in acc.items()}, text


D, TEXT = {}, {}
for m in MODELS:
    for c, f in FORMATS.items():
        D[(m, f)] = []
        for r in RUNS:
            d, t = read(c, r, m)
            D[(m, f)].append(d)
            if (m, c, r) == ("gpt-6.1-sol", "pano", ""):
                TEXT = t
PLACES = sorted(set.intersection(*(set(d) for runs in D.values() for d in runs)) & POINT_SET, key=lambda p: (not p.isdigit(), int(p) if p.isdigit() else 0, p))


def X(m, f, s):  # places x runs
    return np.array([[run[p][s] for run in D[(m, f)]] for p in PLACES])


def rel3(Xm):  # reliability of the 3-run mean (Spearman-Brown from mean inter-run r)
    r = np.mean([np.corrcoef(Xm[:, i], Xm[:, j])[0, 1] for i, j in combinations(range(3), 2)])
    return 3 * r / (1 + 2 * r)


level, rank, shift_rows = [], [], []
shifts = {}  # (model, score) -> per-place pano - single
rel_shift = {}  # step-2 review: (model, score, step) -> reliability of the per-point shift
for m, ml in MODELS.items():
    for s in SCORES:
        Xs = {f: X(m, f, s) for f in FORMATS.values()}
        mean = {f: x.mean(1) for f, x in Xs.items()}
        run_gap = max(x.mean(0).max() - x.mean(0).min() for x in Xs.values())
        row = dict(model=ml, score=s, **{f"mean_{f}": mean[f].mean() for f in mean}, max_run_gap=run_gap)
        for a, b in PAIRS:
            d = mean[b] - mean[a]
            row[f"shift_{b}-{a}"] = d.mean()
            row[f"d_{b}-{a}"] = d.mean() / d.std(ddof=1)
            row[f"pct_same_dir_{b}-{a}"] = 100 * np.mean(np.sign(np.round(d, 9)) == np.sign(d.mean()))  # a float-noise zero is 0 (12-03)
            r = np.corrcoef(mean[a], mean[b])[0, 1]
            ceil = np.sqrt(rel3(Xs[a]) * rel3(Xs[b]))
            k = 10
            top = len(set(np.argsort(-mean[a])[:k]) & set(np.argsort(-mean[b])[:k]))
            bot = len(set(np.argsort(mean[a])[:k]) & set(np.argsort(mean[b])[:k]))
            rank.append(dict(model=ml, score=s, pair=f"{a} vs {b}", r=r, ceiling=ceil, r_over_ceiling=r / ceil,
                             top10_overlap=top, bottom10_overlap=bot,
                             spearman=spearmanr(np.round(mean[a], 9), np.round(mean[b], 9))[0]))  # step 2; ties stay ties
        level.append(row)
        shifts[(ml, s)] = mean["pano"] - mean["single"]
        shifts[(ml, s, "8views-single")] = mean["8views"] - mean["single"]  # step 2: the two steps of the split
        shifts[(ml, s, "pano-8views")] = mean["pano"] - mean["8views"]
        for key, (a, b) in {"8views-single": ("single", "8views"), "pano-8views": ("8views", "pano"), "pano-single": ("single", "pano")}.items():
            err = np.mean(Xs[a].var(1, ddof=1) / 3 + Xs[b].var(1, ddof=1) / 3)  # run noise of the two 3-run means
            rel_shift[(ml, s, key)] = 1 - err / (mean[b] - mean[a]).var(ddof=1)

place_rows_by = {}  # per score: places ordered by their pano - single shift
for s in SCORES:
    ms = list(MODELS.values())
    rr = [np.corrcoef(shifts[(a, s)], shifts[(b, s)])[0, 1] for a, b in combinations(ms, 2)]
    avg = np.mean([shifts[(m, s)] for m in ms], axis=0)
    n_up = np.mean([shifts[(m, s)] for m in ms], axis=0)
    row = dict(score=s, mean_pairwise_r_of_place_shifts=np.mean(rr), min_r=np.min(rr), max_r=np.max(rr))
    for k in ("8views-single", "pano-8views"):  # step 2: the same for the two steps of the split
        r2 = [np.corrcoef(shifts[(a, s, k)], shifts[(b, s, k)])[0, 1] for a, b in combinations(ms, 2)]
        row.update({f"r_{k}": np.mean(r2), f"min_r_{k}": np.min(r2), f"max_r_{k}": np.max(r2)})
    for k in ("8views-single", "pano-8views", "pano-single"):  # step-2 review: the same r without run noise
        sk = (lambda m: shifts[(m, s)]) if k == "pano-single" else (lambda m, k=k: shifts[(m, s, k)])
        rel = {m: rel_shift[(m, s, k)] for m in ms}
        rd = [np.corrcoef(sk(a), sk(b))[0, 1] / np.sqrt(rel[a] * rel[b]) if min(rel[a], rel[b]) > 0 else np.nan
              for a, b in combinations(ms, 2)]
        row.update({f"rel_shift_{k}": np.mean(list(rel.values())), f"min_rel_shift_{k}": min(rel.values()),
                    f"max_rel_shift_{k}": max(rel.values()), f"r_disatt_{k}": np.nanmean(rd)})
    shift_rows.append(row)
    order = np.argsort(avg)
    place_rows_by[s] = [dict(score=s, place=PLACES[i], mean_shift_pano_minus_single=avg[i],
                             models_same_direction=int(sum(np.sign(round(shifts[(m, s)][i], 9)) == np.sign(avg[i]) for m in ms)),
                             gpt_sol_pano_text=TEXT.get(PLACES[i], "")[:160]) for i in order]
place_rows = place_rows_by["net"]


def save(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})  # 6 decimals: no double rounding (12-03)


save("level", level)
save("ranking", rank)
save("place_shift_consistency", shift_rows)
save("places_by_pano_shift", place_rows_by["PA"] + place_rows_by["NA"] + place_rows_by["net"])
print(f"{len(PLACES)} places; saved CSVs in {OUT.relative_to(ROOT)}")

for s in SCORES:
    print(f"\n=== 1 LEVEL {s} ===  means single / 8views / pano | shift 8v-single, pano-single, pano-8v (d, % places same way) | largest run gap")
    for r in level:
        if r["score"] == s:
            print(f"{r['model']:14} {r['mean_single']:6.2f} {r['mean_8views']:6.2f} {r['mean_pano']:6.2f} | " +
                  "  ".join(f"{r[f'shift_{b}-{a}']:+5.2f} (d {r[f'd_{b}-{a}']:+4.2f}, {r[f'pct_same_dir_{b}-{a}']:3.0f}%)" for a, b in PAIRS) +
                  f" | {r['max_run_gap']:.2f}")
for s in SCORES:
    print(f"\n=== 2 RANKING {s} ===  r / ceiling = r over ceiling | top-10 overlap, bottom-10 overlap")
    for r in rank:
        if r["score"] == s:
            print(f"{r['model']:14} {r['pair']:17} {r['r']:.2f} / {r['ceiling']:.2f} = {r['r_over_ceiling']:.2f} | "
                  f"top {r['top10_overlap']:2}/10  bottom {r['bottom10_overlap']:2}/10")
print("\n=== 3 is the pano-vs-single shift a property of the place? (mean r of per-place shifts between models)")
for r in shift_rows:
    print(f"{r['score']:4} mean r {r['mean_pairwise_r_of_place_shifts']:.2f}  (range {r['min_r']:.2f} to {r['max_r']:.2f})")
print("\nplaces that get COLDER as a panorama (net, mean over models | models agreeing)")
for r in place_rows[:6]:
    print(f"  {r['place']:>4} {r['mean_shift_pano_minus_single']:+6.2f} | {r['models_same_direction']}/8 | {r['gpt_sol_pano_text'][:110]}")
print("places that get WARMER as a panorama")
for r in place_rows[::-1][:6]:
    print(f"  {r['place']:>4} {r['mean_shift_pano_minus_single']:+6.2f} | {r['models_same_direction']}/8 | {r['gpt_sol_pano_text'][:110]}")
n_cold = sum(1 for r in place_rows if r["mean_shift_pano_minus_single"] < 0)
print(f"\n{n_cold} of {len(place_rows)} places get colder (mean over models) as a panorama")
