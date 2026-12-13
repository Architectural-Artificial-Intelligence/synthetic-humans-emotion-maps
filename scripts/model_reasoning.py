"""
What do the models say when they explain their ratings? Analyses the `reasoning` text (the explanation
each model returns with its scores) and the `thinking` text (its internal thought summary).

  1. themes        - how often each model mentions nature, light, people, decay, traffic ... (per 100 words)
  2. style         - length, hedging ("may", "slight"), psychology jargon, how templated the text is
  3. drivers       - which themes go with higher / lower net affect, per model
  4. neg triggers  - themes over-represented in each model's most negative places
  5. run text      - do the 3 runs describe a place the same way? does a changed text go with a changed score?
  6. thinking      - calibration talk ("keep negatives near the floor", "simulate 20 people", "moderate")

    python scripts/model_reasoning.py            -> output/results/rq4_agreement/model_reasoning/*.csv + printed summary

Basis (step 1, 2026-12-03): texts at the points on the plans; drivers also against PA and NA
(theme_vs_PA_r, theme_vs_NA_r); 7 compares the models' theme-driver profiles (the chapter's r = 0.91 was on net).
12-03 check: a word counts only at the start of a word (word_start); 8 gives the seating words on their own.
Step 2 (2026-12-03): the drivers also WITHIN each format (*_by_format.csv), and per model each theme's r averaged
over the 3 formats (*_within_format.csv); 7b compares the profiles on that basis and per format
(theme_profile_agreement_by_format.csv). The pooled texts are about 80% single photos (42,816 of 53,520).
"""
import csv, re, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ4  # noqa: E402
from basis import POINT_SET  # noqa: E402
OUT = RQ4 / "model_reasoning"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
RUNS = ["", "_run2", "_run3"]
INPUTS = {"v2": "single photo", "spot8": "8 views", "pano": "panorama"}

THEMES = {
    "nature":      r"green|vegetat|tree|plant|garden|foliage|leaf|leaves|grass|lawn|biophil|shrub|hedge|park",
    "light":       r"light|sun|daylight|bright|illumin|glow",
    "shade/dark":  r"shade|shadow|dark|dim|gloom|overcast",
    "people":      r"people|pedestrian|crowd|social|visitor|passer|occupan|human presence|activity|lively|busy",
    "openness":    r"\bopen|spacious|expansive|sightline|vista|wide|airy",
    "enclosure":   r"enclos|confin|narrow|cramp|claustro|hemmed|tight|boxed|walled",
    "decay":       r"litter|graffiti|neglect|worn|decay|dilapid|unkempt|dirty|grime|rust|crack|stain|derelict|run-down|rundown|weather|abandon|disrepair|trash|garbage|overgrown",
    "traffic":     r"traffic|\bcars?\b|vehicle|road|street|noise|noisy|parking|highway",
    "materials":   r"concrete|glass|brick|facade|façade|stone|wood|steel|metal|material|textur|paving|asphalt",
    "scale":       r"scale|monument|massive|towering|imposing|grand|height|tall|looming|vast",
    "safety":      r"\bsafe|safety|threat|danger|unsafe|secur|isolat|desert|empty|deserted|vulnerab|exposed",
    "comfort":     r"bench|seating|seat|comfort|shelter|amenit|rest|relax",
    "heat/glare":  r"heat|\bhot\b|glare|harsh|scorch|exposure",
    "aesthetic":   r"design|aesthetic|architect|beaut|elegant|striking|attractive|charm|character|heritage|historic|landmark",
    "monotony":    r"monoton|bland|sterile|barren|featureless|uniform|repetitive|dull|generic|utilitarian|bleak|stark",
}


def word_start(pat):
    """Match each word only at the start of a word (fixed 2026-12-03 in the verification).

    Before, a word also matched inside longer words: 'rest' counted 'interest(ed)' (a PANAS item, so the
    comfort-PA link was partly circular), 'comfort' counted 'discomfort', 'light' 'slightly', 'tree' 'street',
    'heat' 'theatre', 'shade' 'unshaded'. Same words; 'park' stops before 'parking' (a traffic word),
    'dim' before 'dimension', and 'rest' takes only rest, rests, rested, resting and restful.
    """
    alts = []
    for a in pat.split("|"):
        a = a if a.startswith(r"\b") else r"\b" + a
        alts.append({r"\bpark": r"\bpark(?!ing)", r"\bdim": r"\bdim(?!ension)", r"\brest": r"\brest(?:s|ed|ing|ful)?\b"}.get(a, a))
    return "|".join(alts)


THEMES = {t: word_start(p) for t, p in THEMES.items()}
SEATING = r"\bbench|\bseat"  # the seating words inside 'comfort' (bench, seat, seating): the abstract's 'seating', checked on their own (12-03)
HEDGE = r"\b(may|might|could|likely|somewhat|slight|slightly|mild|mildly|moderate|moderately|some viewers|for some)\b"
JARGON = r"restorat|biophil|prospect|refuge|arousal|legib|wayfind|environmental psycholog|affordanc|place attachment|coherence|mystery"
CALIB = {
    "floor/baseline": r"\bfloor\b|baseline|near (the )?(minimum|1\b|1\.0)|bottom of the scale|close to 1",
    "simulate/20 people": r"simulat|20 (typical )?(people|participants|individuals)|twenty|average (of|across)|typical (people|person|viewer|individual)",
    "moderate/avoid extremes": r"avoid (extreme|overstat)|not (too|overly) (high|extreme)|moderate|plausib|realistic|reasonabl",
    "AI disclaimer": r"as an ai|i (do not|don't|cannot|can't) (feel|experience)|language model|i am an ai",
    "numbers in thinking": r"\b[1-5]\.\d\b",
}


def load(cond, run, model):
    out = {}
    with open(ROOT / "data" / "runs" / f"results_{cond}{run}" / model / "all_images_panas.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("error") or not (r.get("reasoning") or "").strip() or not r.get("net_affect_score") or r["source_image"] not in POINT_SET:
                continue
            key = (r["source_image"], r["direction"])
            out[key] = dict(reasoning=r["reasoning"].strip(), thinking=(r.get("thinking") or "").strip(),
                            net=float(r["net_affect_score"]), NA=float(r["negative_affect_score"]),
                            PA=float(r["positive_affect_score"]))
    return out


def rate(text, pat):
    w = max(len(text.split()), 1)
    return 100 * len(re.findall(pat, text, flags=re.I)) / w


def has(text, pat):
    return 1.0 if re.search(pat, text, flags=re.I) else 0.0


D = {(m, c, r): load(c, r, m) for m in MODELS for c in INPUTS for r in RUNS}

theme_rows, style_rows, driver_rows, trig_rows, runtext_rows, think_rows = [], [], [], [], [], []
pa_rows, na_rows = [], []  # drivers against PA and NA (step 1)
seat_rows = []  # the seating words on their own (12-03)
pa_fmt, na_fmt, net_fmt, pct_fmt, seat_fmt = [], [], [], [], []  # step 2: the same within each format
sub_data = {}  # peer review F21 (2026-12-04): each model's single-photo texts, for the subsample in 7c
for m, ml in MODELS.items():
    recs = [(c, r, k, v) for c in INPUTS for r in RUNS for k, v in D[(m, c, r)].items()]
    texts = [v["reasoning"] for *_, v in recs]
    # 1 themes (per 100 words) and share of texts mentioning the theme
    row = dict(model=ml)
    for t, p in THEMES.items():
        row[t] = np.mean([has(x, p) for x in texts]) * 100
    theme_rows.append(row)
    # 2 style
    words = [len(x.split()) for x in texts]
    # templatedness: mean tf-idf cosine between reasoning texts of DIFFERENT places (8 views, run 1)
    sp = D[(m, "spot8", "")]
    tx = [v["reasoning"] for v in sp.values()]
    sim = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(tx))
    templ = sim[np.triu_indices_from(sim, 1)].mean()
    vocab = len({w.lower() for x in texts for w in re.findall(r"[a-zA-Z]+", x)})
    style_rows.append(dict(model=ml, words=np.mean(words), hedges_per100=np.mean([rate(x, HEDGE) for x in texts]),
                           jargon_pct=np.mean([has(x, JARGON) for x in texts]) * 100,
                           between_place_similarity=templ, vocabulary=vocab,
                           think_words=np.mean([len(v["thinking"].split()) for *_, v in recs if v["thinking"]] or [0])))
    # 3 drivers: theme mentioned (0/1) vs net, point-biserial r, pooled over inputs & runs
    nets = np.array([v["net"] for *_, v in recs])
    nas = np.array([v["NA"] for *_, v in recs])
    pas = np.array([v["PA"] for *_, v in recs])
    drow, trow, prow, nrow = dict(model=ml), dict(model=ml), dict(model=ml), dict(model=ml)
    X_t = {}  # step 2: each theme's 0/1 mentions, reused for the within-format drivers below
    for t, p in THEMES.items():
        x = np.array([has(v["reasoning"], p) for *_, v in recs])
        X_t[t] = x
        ok = 0 < x.mean() < 1
        drow[t] = stats.pearsonr(x, nets)[0] if ok else np.nan
        prow[t] = stats.pearsonr(x, pas)[0] if ok else np.nan
        nrow[t] = stats.pearsonr(x, nas)[0] if ok else np.nan
        # 4 neg triggers: how much more often the theme appears in the model's top-10% NA texts
        hi = nas >= np.quantile(nas, 0.9)
        base = x[~hi].mean()
        trow[t] = x[hi].mean() / base if base > 0 else np.nan
    driver_rows.append(drow)
    xs = np.array([has(v["reasoning"], SEATING) for *_, v in recs])
    seat_rows.append(dict(model=ml, pct_texts=100 * xs.mean(), r_PA=stats.pearsonr(xs, pas)[0], r_NA=stats.pearsonr(xs, nas)[0]))
    # 3c (step 2, 2026-12-03): the same drivers WITHIN each format. The pooled texts are about 80% single photos
    # (42,816 of 53,520), and pooling also mixes the formats' level differences into the theme-score links.
    fmt_of = np.array([c for c, *_ in recs])
    for c, cl in INPUTS.items():
        fm = fmt_of == c
        fp, fn, ft, fc = (dict(model=ml, format=cl) for _ in range(4))
        fc["n_texts"] = int(fm.sum())  # texts of this model in this format
        for t in THEMES:
            x = X_t[t][fm]
            ok = 0 < x.mean() < 1
            fp[t] = stats.pearsonr(x, pas[fm])[0] if ok else np.nan
            fn[t] = stats.pearsonr(x, nas[fm])[0] if ok else np.nan
            ft[t] = stats.pearsonr(x, nets[fm])[0] if ok else np.nan
            fc[t] = 100 * x.mean()
        pa_fmt.append(fp); na_fmt.append(fn); net_fmt.append(ft); pct_fmt.append(fc)
        seat_fmt.append(dict(model=ml, format=cl, pct_texts=100 * xs[fm].mean(), r_PA=stats.pearsonr(xs[fm], pas[fm])[0],
                             r_NA=stats.pearsonr(xs[fm], nas[fm])[0]))
    v2m = fmt_of == "v2"  # 7c: single-photo texts with their (point, run) group
    sub_data[ml] = dict(group=np.unique([f"{k[0]}|{r}" for c, r, k, _ in recs if c == "v2"], return_inverse=True)[1],
                        X=np.column_stack([X_t[t][v2m] for t in THEMES]), PA=pas[v2m], NA=nas[v2m])
    pa_rows.append(prow)
    na_rows.append(nrow)
    trig_rows.append(trow)
    # 5 run text: same place, different runs - text similarity and link to score change
    for c, cl in INPUTS.items():
        keys = sorted(set.intersection(*(set(D[(m, c, r)]) for r in RUNS)))
        allt = [D[(m, c, r)][k]["reasoning"] for k in keys for r in RUNS]
        X = TfidfVectorizer(stop_words="english").fit_transform(allt)
        same, dnet = [], []
        for i, k in enumerate(keys):
            S = cosine_similarity(X[3 * i:3 * i + 3])
            ns = [D[(m, c, r)][k]["net"] for r in RUNS]
            for a, b in combinations(range(3), 2):
                same.append(S[a, b])
                dnet.append(abs(ns[a] - ns[b]))
        same, dnet = np.array(same), np.array(dnet)
        rnd = np.random.default_rng(0).choice(len(keys), size=(500, 2))
        other = np.mean([cosine_similarity(X[3 * a], X[3 * b])[0, 0] for a, b in rnd if a != b])
        runtext_rows.append(dict(model=ml, input=cl, same_place_other_run=same.mean(), different_place=other,
                                 r_textchange_vs_scorechange=stats.spearmanr(1 - same, dnet)[0]))
    # 6 thinking: calibration talk
    th = [v["thinking"] for *_, v in recs if v["thinking"]]
    trw = dict(model=ml, n_thinking=len(th))
    for t, p in CALIB.items():
        trw[t] = np.mean([has(x, p) for x in th]) * 100 if th else np.nan
    think_rows.append(trw)


def save(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})  # 6 decimals: no double rounding (12-03)


def show(title, rows, fmt="{:7.1f}", width=8):
    print(f"\n=== {title} ===")
    cols = [k for k in rows[0] if k not in ("model", "input")]
    hdr = f"{'model':14}" + ("input        " if "input" in rows[0] else "")
    print(hdr + "".join(f"{c[:width-1]:>{width}}" for c in cols))
    for r in rows:
        s = f"{r['model']:14}" + (f"{r['input']:13}" if "input" in r else "")
        print(s + "".join((fmt.format(r[c]) if isinstance(r[c], (int, float)) and not np.isnan(r[c]) else f"{'-':>7}").rjust(width) for c in cols))


def profile_agreement(rows):
    """Do the models link the same themes to a score? Pearson r between two models' 15-theme
    driver profiles, over the 28 model pairs (a theme with no r for either model is skipped)."""
    M = np.array([[r[t] for t in THEMES] for r in rows], dtype=float)
    rr = []
    for a, b in combinations(range(len(M)), 2):
        ok = ~np.isnan(M[a]) & ~np.isnan(M[b])
        rr.append(np.corrcoef(M[a][ok], M[b][ok])[0, 1])
    return dict(mean_r=np.mean(rr), min_r=np.min(rr), max_r=np.max(rr), models=len(M))


profile_rows = [dict(score=sc, **profile_agreement(rws)) for sc, rws in (("PA", pa_rows), ("NA", na_rows), ("net", driver_rows))]


def within(rows_fmt, cols):
    """Per model: each column's mean over the 3 formats (each format counts once, whatever its number of texts)."""
    out = []
    for ml in MODELS.values():
        g = [r for r in rows_fmt if r["model"] == ml]
        out.append(dict(model=ml, **{t: float(np.nanmean([r[t] for r in g])) for t in cols}))
    return out


# step 2: theme profiles within format. Main basis: each theme's r averaged over the 3 formats; also each format alone.
pa_within, na_within, net_within = (within(f, THEMES) for f in (pa_fmt, na_fmt, net_fmt))
pct_within = within(pct_fmt, THEMES)
seat_within = within(seat_fmt, ["pct_texts", "r_PA", "r_NA"])
profile_fmt_rows = []
for sc, w_rows, f_rows in (("PA", pa_within, pa_fmt), ("NA", na_within, na_fmt), ("net", net_within, net_fmt)):
    profile_fmt_rows.append(dict(score=sc, basis="within format (mean of the 3 formats' r)", **profile_agreement(w_rows)))
    for cl in INPUTS.values():
        profile_fmt_rows.append(dict(score=sc, basis=cl, **profile_agreement([r for r in f_rows if r["format"] == cl])))
for n, rws in [("themes_pct_of_texts", theme_rows), ("style", style_rows), ("theme_vs_net_r", driver_rows),
               ("theme_vs_PA_r", pa_rows), ("theme_vs_NA_r", na_rows), ("theme_profile_agreement", profile_rows), ("seating_vs_score_r", seat_rows),
               ("neg_trigger_lift", trig_rows), ("run_text", runtext_rows), ("thinking_calibration_pct", think_rows),
               # step 2 (2026-12-03): within format
               ("theme_vs_PA_r_by_format", pa_fmt), ("theme_vs_NA_r_by_format", na_fmt), ("theme_vs_net_r_by_format", net_fmt),
               ("themes_pct_of_texts_by_format", pct_fmt), ("seating_vs_score_r_by_format", seat_fmt),
               ("theme_vs_PA_r_within_format", pa_within), ("theme_vs_NA_r_within_format", na_within),
               ("themes_pct_of_texts_within_format", pct_within), ("seating_vs_score_r_within_format", seat_within),
               ("theme_profile_agreement_by_format", profile_fmt_rows)]:
    save(n, rws)
show("1 THEMES: % of explanations mentioning", theme_rows, "{:7.0f}")
show("2 STYLE", style_rows, "{:7.2f}", 10)
show("3 DRIVERS: r between theme mentioned and net affect", driver_rows, "{:7.2f}")
show("3a DRIVERS: r between theme mentioned and PA", pa_rows, "{:7.2f}")
show("3b DRIVERS: r between theme mentioned and NA", na_rows, "{:7.2f}")
show("4 NEGATIVE TRIGGERS: how many x more often in top-10% NA texts", trig_rows, "{:7.1f}")
show("5 RUN TEXT: tf-idf similarity", runtext_rows, "{:7.2f}", 10)
show("6 THINKING: % of thought summaries containing", think_rows, "{:7.0f}", 12)
print("\n=== 7 PROFILE AGREEMENT: mean r between the models' theme-driver profiles (28 pairs) ===")
for r in profile_rows:
    print(f"{r['score']:4} mean r {r['mean_r']:.2f}  (range {r['min_r']:.2f} to {r['max_r']:.2f}, {r['models']} models)")
print("\n=== 7b PROFILE AGREEMENT WITHIN FORMAT (step 2): mean r between the models' theme-driver profiles (28 pairs) ===")
for r in profile_fmt_rows:
    print(f"{r['score']:4} {r['basis']:42} mean r {r['mean_r']:.2f}  (range {r['min_r']:.2f} to {r['max_r']:.2f})")
print("\n=== 8 SEATING WORDS (bench, seat, seating) on their own: % of texts, r with PA, r with NA ===")
for r in seat_rows:
    print(f"{r['model']:14} {r['pct_texts']:5.1f}%  PA {r['r_PA']:+.2f}  NA {r['r_NA']:+.2f}")
print(f"\nsaved CSVs in {OUT.relative_to(ROOT)}")

# 7c (peer review F20-F22, 2026-12-04): how robust is the within-format profile agreement? -> theme_profile_robustness.csv
#   F21  single photos with ONE random text per point and run (as many texts as 8 views and the panorama have),
#        200 draws: does the single-photo edge come from the number of texts?
#   F20  leave one theme out (the value without monotony, and the range over the 15 omissions); rank-based profiles
#   F22  each model against itself across formats (mean over the 3 format pairs); themes where all 8 models share the sign
# Everything above is unchanged; this section only adds a file.
TH = list(THEMES)
DRAWS = 200
rng7 = np.random.default_rng(51)


def r_cols(X, y):
    """Pearson r of each 0/1 theme column with y; NaN where a theme is always or never mentioned (as above)."""
    xc, yc = X - X.mean(0), y - y.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (xc * yc[:, None]).sum(0) / np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    r[(X.mean(0) == 0) | (X.mean(0) == 1)] = np.nan
    return r


def profile_r(rows, themes, rank=False):
    """profile_agreement's mean r over the 28 pairs, for a subset of themes, or on ranks (Spearman)."""
    M = np.array([[r[t] for t in themes] for r in rows], dtype=float)
    rr = []
    for a, b in combinations(range(len(M)), 2):
        ok = ~np.isnan(M[a]) & ~np.isnan(M[b])
        x, y = M[a][ok], M[b][ok]
        if rank:
            x, y = stats.rankdata(x), stats.rankdata(y)
        rr.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(rr))


for ml, sd in sub_data.items():  # r_cols on all single-photo texts reproduces the by-format rows above
    for sc, rows_f in (("PA", pa_fmt), ("NA", na_fmt)):
        ref = [r for r in rows_f if r["model"] == ml and r["format"] == "single photo"][0]
        assert np.allclose(r_cols(sd["X"], sd[sc]), [ref[t] for t in TH], equal_nan=True, atol=1e-9)
sub, n_sub = {"PA": [], "NA": []}, {}
for _ in range(DRAWS):
    rows_d = {"PA": [], "NA": []}
    for ml, sd in sub_data.items():
        g = sd["group"]
        order = np.lexsort((rng7.random(len(g)), g))  # random order within each (point, run) group
        gs = g[order]
        first = order[np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]]  # one text per group
        n_sub[ml] = len(first)
        for sc in rows_d:
            rows_d[sc].append(dict(model=ml, **dict(zip(TH, r_cols(sd["X"][first], sd[sc][first])))))
    for sc in rows_d:
        sub[sc].append(profile_agreement(rows_d[sc])["mean_r"])

rob = []
pfr = {(r["score"], r["basis"]): r["mean_r"] for r in profile_fmt_rows}
for sc, w_rows, f_rows in (("PA", pa_within, pa_fmt), ("NA", na_within, na_fmt)):
    allr = profile_r(w_rows, TH)
    assert abs(allr - profile_agreement(w_rows)["mean_r"]) < 1e-12
    loo = {t: profile_r(w_rows, [x for x in TH if x != t]) for t in TH}
    tmin, tmax = min(loo, key=loo.get), max(loo, key=loo.get)
    M = np.array([[r[t] for t in TH] for r in w_rows], dtype=float)
    shared = [t for j, t in enumerate(TH) if not np.isnan(M[:, j]).any() and abs(np.sign(M[:, j]).sum()) == len(M)]
    self_r = []
    for ml in MODELS.values():
        prof = {r["format"]: r for r in f_rows if r["model"] == ml}
        self_r.append(np.mean([profile_r([prof[a], prof[b]], TH) for a, b in combinations(INPUTS.values(), 2)]))
    lo, hi = np.percentile(sub[sc], [2.5, 97.5])
    rob += [dict(score=sc, check="within format, all 15 themes (the reported value)", value=allr),
            dict(score=sc, check="without monotony", value=loo["monotony"]),
            dict(score=sc, check="leave one theme out: range over the 15 omissions", lo=loo[tmin], hi=loo[tmax],
                 detail=f"lowest without {tmin}, highest without {tmax}"),
            dict(score=sc, check="rank-based (Spearman) profiles", value=profile_r(w_rows, TH, rank=True)),
            dict(score=sc, check="single photos, all texts", value=pfr[(sc, "single photo")]),
            dict(score=sc, check="single photos, one random text per point and run", value=float(np.mean(sub[sc])), lo=lo, hi=hi,
                 detail=f"{DRAWS} draws; {min(n_sub.values())}-{max(n_sub.values())} texts per model"),
            dict(score=sc, check="8 views", value=pfr[(sc, "8 views")]),
            dict(score=sc, check="panorama", value=pfr[(sc, "panorama")]),
            dict(score=sc, check="each model against itself across formats (mean of the 3 format pairs)",
                 value=float(np.mean(self_r)), lo=float(np.min(self_r)), hi=float(np.max(self_r)), detail="lo/hi: range over the 8 models"),
            dict(score=sc, check="themes where all 8 models share the sign (within format)", value=float(len(shared)),
                 detail=", ".join(shared))]
rob = [{"score": r["score"], "check": r["check"], "value": r.get("value", np.nan), "lo": r.get("lo", np.nan),
        "hi": r.get("hi", np.nan), "detail": r.get("detail", "")} for r in rob]
save("theme_profile_robustness", rob)
print("\n=== 7c ROBUSTNESS OF THE WITHIN-FORMAT PROFILE AGREEMENT (peer review, 2026-12-04) ===")
for r in rob:
    v = "" if np.isnan(r["value"]) else f"{r['value']:.3f}"
    rng_txt = "" if np.isnan(r["lo"]) else f" [{r['lo']:.3f}, {r['hi']:.3f}]"
    print(f"{r['score']:3} {r['check']:72} {v}{rng_txt}  {r['detail']}")
