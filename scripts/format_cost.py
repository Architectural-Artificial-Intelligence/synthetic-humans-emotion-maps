"""
RQ3 (peer-review fix F13/F15, 2026-12-04): what a point score costs in tokens, and how reliable each
format is for the same budget.

Step 2 compared the formats per request: the mean of 8 single photos costs 8 requests per run, so 8 views
and the panorama were given 8 runs (projected with Spearman-Brown). The peer review (F13) showed that a
request is not a fixed amount of tokens: one 8-views request carries all 8 images, so one single-photo run
costs only about 1.2-1.3 times one 8-views run in input tokens, while it writes 8 answers instead of one.

This script reads the token counts stored with every rating (input_tokens, output_tokens) and gives, per
model, score and input:
  tokens        mean input and output tokens per request, and per point and run (single photos: 8 requests)
  rel1          one run's reliability, ICC(A,1) over the points x 3 runs (as runs_needed.py; checked against it)
  runs_*        how many runs of 8 views or the panorama the budget of ONE single-photo run buys:
                  _requests  8 (the step-2 comparison)
                  _input     input tokens of a single-photo run / input tokens of one run of the format
                  _output    the same for output tokens
                  _in_out    input + output tokens, unpriced (one input token = one output token)
  rel_*         reliability of the format's point score at that budget: Spearman-Brown with fractional
                runs, k r / (1 + (k - 1) r). Beyond 3 runs this is a projection (runs assumed exchangeable).
  diff_*        single photos minus the format, with a 95% paired bootstrap CI over points: the same
                resample of points for all three formats, 2,000 draws, token means held fixed
  breakeven_ratio   the output/input price ratio p at which the format, bought with the money of one
                single-photo run, reaches the single-photo reliability; single_ahead_when says on which
                side of p single photos are ahead (or that one format is ahead at any price ratio)

Requests are the right unit for rate limits and the number of calls; tokens are the right unit for money.
The providers' prices are not in the repo, so the break-even ratio lets a reader plug in a provider's own
output/input price ratio. Reasoning tokens are counted inside output_tokens (checked below). Tokens come
from the valid ratings at the plan points (failed requests are left out).

Both reliabilities are test-retest reliabilities of each format's OWN point score (reproducibility), not
agreement with people or between formats.

No model is called: the data is final.

    python scripts/format_cost.py   -> output/results/rq3_runs/format_cost.csv + format_cost.txt
"""
from __future__ import annotations
import csv, math, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RQ3  # noqa: E402
from basis import POINT_SET  # noqa: E402

MODELS = {"gpt-5.4-2026-03-05": "GPT-5.4", "gpt-6.1-sol": "GPT Sol", "gemini-3.1-pro-preview": "Gemini 3.1",
          "gemini-4-carbon": "Gemini Carbon", "Qwen3.5-27B": "Qwen3.5", "Qwen3.8-27B": "Qwen3.8",
          "Kimi-K2.6": "Kimi K2.6", "Kimi-K3.1-Pro": "Kimi K3.1"}
RUNS = ["", "_run2", "_run3"]
FMTS = {"v2": "single photos (8 requests)", "spot8": "8 views", "pano": "panorama"}
REQ = {"v2": 8, "spot8": 1, "pano": 1}
SCORES = {"PA": "positive_affect_score", "NA": "negative_affect_score"}
BOOT = 2000
rng = np.random.default_rng(41)


def num(x):
    return float(x) if x not in (None, "") else np.nan


def load():
    rows = []
    for m, ml in MODELS.items():
        for fmt in FMTS:
            for k, run in enumerate(RUNS, 1):
                with open(ROOT / f"data/runs/results_{fmt}{run}/{m}/all_images_panas.csv", encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        # valid = no error and a model name (each file's AVERAGE summary row has none)
                        if r.get("error") or not r.get("model") or r["source_image"] not in POINT_SET:
                            continue
                        rows.append(dict(model=ml, fmt=fmt, run=k, point=r["source_image"], direction=r.get("direction") or "",
                                         PA=num(r.get(SCORES["PA"])), NA=num(r.get(SCORES["NA"])),
                                         in_tok=num(r.get("input_tokens")), out_tok=num(r.get("output_tokens")),
                                         reas_tok=num(r.get("reasoning_tokens"))))
    return pd.DataFrame(rows)


def matrix(t, s):
    """points x 3 runs; a point's score in a run is the mean over its valid views (as runs_needed.matrix)."""
    t = t[t[s].notna()]
    per = t.groupby(["point", "run"])[s].mean().unstack("run")
    return per.dropna()  # points with a score in all 3 runs


def icc_a1(X):
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def sb(r, k):
    return k * r / (1 + (k - 1) * r)


def breakeven(rs, rf, in_s, out_s, in_f, out_f):
    """Price ratio p (output/input) where SB(rf, k(p)) = rs, k(p) = (in_s + p out_s) / (in_f + p out_f).
    Single photos are ahead where k(p) < k*. k(p) runs from in_s/in_f (p = 0) to out_s/out_f (p -> inf)."""
    ks = rs * (1 - rf) / (rf * (1 - rs))
    k0, kinf = in_s / in_f, out_s / out_f
    lo, hi = min(k0, kinf), max(k0, kinf)
    if ks >= hi:
        return math.inf, "any price ratio"
    if ks <= lo:
        return 0.0, "never (this format is ahead at any price ratio)"
    p = (ks * in_f - in_s) / (out_s - ks * out_f)
    side = "below" if kinf > k0 else "above"
    return p, f"output/input price ratio {side} {p:.1f}"


d = load()
lines = []


def say(s=""):
    print(s)
    lines.append(s)


miss = d[["in_tok", "out_tok"]].isna().sum()
reas_ok = bool((d.out_tok >= d.reas_tok.fillna(0)).all())
say(f"Valid ratings at the plan points: {len(d):,}; missing input_tokens {miss.in_tok}, output_tokens {miss.out_tok}; "
    f"output_tokens >= reasoning_tokens in every row: {reas_ok} (so reasoning is counted inside output tokens)")

per_req = d.groupby(["model", "fmt"])[["in_tok", "out_tok"]].mean()
tok = per_req.copy()
for f, n in REQ.items():
    tok.loc[(slice(None), f), :] = per_req.loc[(slice(None), f), :].to_numpy() * n  # per point and run

rn = pd.read_csv(RQ3 / "runs_needed.csv", keep_default_na=False, na_values=[""])
RN_INPUT = {"v2": "single photo (mean of 8)", "spot8": "8 views", "pano": "panorama"}

rows, check = [], []
for ml in MODELS.values():
    for s in SCORES:
        mats = {f: matrix(d[(d.model == ml) & (d.fmt == f)], s) for f in FMTS}
        common = sorted(set.intersection(*(set(m.index) for m in mats.values())))
        X = {f: mats[f].loc[common].to_numpy() for f in FMTS}
        r1 = {f: icc_a1(X[f]) for f in FMTS}
        for f in FMTS:  # same points and the same rel1 as runs_needed.csv
            ref = rn[(rn.model == ml) & (rn.score == s) & (rn.input == RN_INPUT[f])].iloc[0]
            check.append((ml, s, f, len(common), int(ref.n_places), abs(r1[f] - ref.rel1)))
        in_s, out_s = tok.loc[(ml, "v2")]
        boots = []
        n = len(common)
        for _ in range(BOOT):
            idx = rng.integers(0, n, n)  # one resample of points, shared by the three formats
            boots.append({f: icc_a1(X[f][idx]) for f in FMTS})
        for f in FMTS:
            in_f, out_f = tok.loc[(ml, f)]
            row = dict(model=ml, score=s, input=FMTS[f], n_points=n, requests_per_run=REQ[f],
                       in_tok_per_request=per_req.loc[(ml, f), "in_tok"], out_tok_per_request=per_req.loc[(ml, f), "out_tok"],
                       in_tok_per_run=in_f, out_tok_per_run=out_f, rel1=r1[f])
            if f == "v2":
                rows.append(row)
                continue
            ks = {"requests": REQ["v2"] / REQ[f], "input": in_s / in_f, "output": out_s / out_f,
                  "in_out": (in_s + out_s) / (in_f + out_f)}
            for b, k in ks.items():
                row[f"runs_{b}"] = k
                row[f"rel_{b}"] = sb(r1[f], k)
                diff = r1["v2"] - sb(r1[f], k)
                bd = np.array([x["v2"] - sb(x[f], k) for x in boots])
                lo, hi = np.percentile(bd, [2.5, 97.5])
                row[f"diff_{b}"], row[f"diff_{b}_lo"], row[f"diff_{b}_hi"] = diff, lo, hi
            p, when = breakeven(r1["v2"], r1[f], in_s, out_s, in_f, out_f)
            row["breakeven_ratio"], row["single_ahead_when"] = p, when
            rows.append(row)

res = pd.DataFrame(rows)
out = RQ3 / "format_cost.csv"
res.to_csv(out, index=False, float_format="%.6f")
say(f"saved {out.relative_to(ROOT)}")

c = pd.DataFrame(check, columns=["model", "score", "fmt", "n", "n_file", "d_rel1"])
say(f"Check against runs_needed.csv: points {'equal' if (c.n == c.n_file).all() else 'DIFFER'} in all {len(c)} rows; "
    f"rel1 max |diff| {c.d_rel1.max():.2e}")

say("\nTokens per point and run (mean over valid ratings; single photos = 8 requests)")
say(f"{'model':14} | {'input: single':>13} {'8 views':>8} {'panorama':>9} | {'output: single':>14} {'8 views':>8} {'panorama':>9}")
for ml in MODELS.values():
    t = tok.loc[ml]
    say(f"{ml:14} | {t.loc['v2','in_tok']:13,.0f} {t.loc['spot8','in_tok']:8,.0f} {t.loc['pano','in_tok']:9,.0f} | "
        f"{t.loc['v2','out_tok']:14,.0f} {t.loc['spot8','out_tok']:8,.0f} {t.loc['pano','out_tok']:9,.0f}")
for f in ("spot8", "pano"):
    r = res[(res.input == FMTS[f]) & (res.score == "PA")]
    say(f"One single-photo run buys {r.runs_input.min():.2f}-{r.runs_input.max():.2f} runs of {FMTS[f]} in input tokens, "
        f"{r.runs_output.min():.2f}-{r.runs_output.max():.2f} in output tokens, {r.runs_in_out.min():.2f}-{r.runs_in_out.max():.2f} "
        f"in input + output tokens (8 in requests)")

for f in ("spot8", "pano"):
    say(f"\n== Single photos (one run) minus {FMTS[f]} at the same budget: reliability difference [95% paired bootstrap CI]")
    for s in SCORES:
        say(f"-- {s}")
        say(f"{'model':14} {'rel1 single':>11} | {'equal requests':>24} | {'equal input tokens':>24} | {'equal input+output':>24} | single ahead when")
        for _, r in res[(res.input == FMTS[f]) & (res.score == s)].iterrows():
            rs = res[(res.model == r.model) & (res.score == s) & (res.input == FMTS["v2"])].rel1.iloc[0]
            cells = [f"{r[f'diff_{b}']:+.3f} [{r[f'diff_{b}_lo']:+.3f}, {r[f'diff_{b}_hi']:+.3f}]" for b in ("requests", "input", "in_out")]
            say(f"{r.model:14} {rs:11.3f} | {cells[0]:>24} | {cells[1]:>24} | {cells[2]:>24} | {r.single_ahead_when}")
        t = res[(res.input == FMTS[f]) & (res.score == s)]
        for b, lab in (("requests", "equal requests"), ("input", "equal input tokens"), ("in_out", "equal input+output tokens")):
            ahead = int((t[f"diff_{b}"] > 0).sum())
            ci_pos, ci_neg = int((t[f"diff_{b}_lo"] > 0).sum()), int((t[f"diff_{b}_hi"] < 0).sum())
            say(f"   {lab:26}: single photos ahead in {ahead}/8 models (CI above 0 in {ci_pos}, below 0 in {ci_neg}); "
                f"difference {t[f'diff_{b}'].min():+.3f} to {t[f'diff_{b}'].max():+.3f}")

(RQ3 / "format_cost.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"saved {(RQ3 / 'format_cost.txt').relative_to(ROOT)}")
