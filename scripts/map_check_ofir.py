"""The hide-one-dot check (test S) on Ofir's glass marking, 2026-12-09 (rerun of the map check).

    python scripts/map_check_ofir.py
        -> output/results/rq1_maps_direction/map_check_ofir_2026-12-09/
           distances.npz, distances.txt, check_per_spot.csv, check_gains.csv, decision.json, CHECK_results.txt,
           COMPARE.md (12-05 against now), qa.txt; gate_12-05_lines/ (the gate run)

Rules: unchanged, map_check/rules.json and RULES_AMENDMENT_1.md (fixed 2026-12-05); every output repeats their
fingerprints. The scoring is map_check.tests() itself; only the folder and the plan lines differ.
Plan lines: data/site/glass_ofir_2026-12-09/<stem>.npz from scripts/ofir_glass.py (map_check.geometry() layout).
Only walk_closed is used (walls and glass both block), so only glass drawn where no wall or glass was before can
change a distance.

Gate, before the new lines are used: the same distance loop on the 12-05 plan lines (the DXF read through the 12-08
exec-loader in ofir_glass.py) must reproduce map_check/distances.npz exactly, and test S on them must reproduce the
12-05 decision.json and check_gains.csv. The 12-05 map_check/ files are hashed before and after and must not change.
map_check.geometry() is never called and make_check_assets / heatmap are never imported.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import map_check as mc  # noqa: E402
import ofir_glass as og  # noqa: E402  (exec-loader for the 12-05 lines; NAMES of the npz files)

OLD = mc.CHECK                                    # 12-05 outputs: read only
OUT = mc.RQ1 / "map_check_ofir_2026-12-09"
GATE = OUT / "gate_12-05_lines"
NPZ = ROOT / "data/site/glass_ofir_2026-12-09"


def tree_hash(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def ofir_geom(area):
    z = np.load(NPZ / f"{og.NAMES[area]}.npz")
    return {k: z[k] for k in z.files}


def distances(folder, geom_of, label):
    """map_check.distances(), line for line, with the plan lines passed in (no geometry() call)."""
    store, lines = {}, [mc.fingerprints(), f"Plan lines: {label}.", "Plans and positions only; no score is read here.", ""]
    for area in mc.RULES["check_areas"]:
        d = mc.rated_spots(area)
        xy = d[["x", "y"]].to_numpy()
        G = mc.area_grid(area, xy, geom=geom_of(area))
        n = len(d)
        D = np.zeros((n, n))
        for i, s in enumerate(G["starts"]):
            f = mc.field(G["bar"][mc.DRAWN], s, G["res"])
            D[i] = [f[t] for t in G["starts"]]
        D = np.where(np.isfinite(D) & np.isfinite(D.T), (D + D.T) / 2, np.inf)
        np.fill_diagonal(D, 0.0)
        groups = mc.hide_groups(xy)
        sealed = [d.code[i] for i in range(n) if not np.isfinite(np.delete(D[i], groups[i])).any()]
        edge = mc.usual_spacing(xy)
        store[f"{area}|{mc.DRAWN}"] = D
        store[f"{area}|codes"] = d.code.to_numpy().astype(str)
        store[f"{area}|xy"] = xy
        store[f"{area}|edge_cm"] = np.array(edge)
        lines.append(f"{area}: {n} spots; grid {G['shape'][1]} x {G['shape'][0]} cells of {G['res']:.1f} cm; "
                     f"usual spacing {edge / 100:.2f} m; spots that reach no other spot (guess = area mean): "
                     f"{len(sealed)} {sealed}")
        print(lines[-1], flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "distances.npz", **store)
    (folder / "distances.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tests(folder):
    mc.CHECK = folder  # tests() reads distances.npz from, and writes its outputs to, mc.CHECK
    try:
        mc.tests()
    finally:
        mc.CHECK = OLD


def same_npz(a, b):
    A, B = np.load(a), np.load(b)
    assert sorted(A.files) == sorted(B.files), (A.files, B.files)
    for k in A.files:
        x, y = A[k], B[k]
        assert x.shape == y.shape and (np.array_equal(x, y) if x.dtype.kind in "US" else np.array_equal(x, y, equal_nan=True)), k
    return len(A.files)


def main():
    before = tree_hash(OLD)
    OUT.mkdir(parents=True, exist_ok=True)
    qa = [mc.fingerprints()]

    # ---- gate: the 12-05 lines must reproduce the 12-05 outputs
    distances(GATE, og.geom_dxf, "the 12-05 lines (DXF via the 12-08 exec-loader), gate run")
    n = same_npz(GATE / "distances.npz", OLD / "distances.npz")
    qa.append(f"gate: distances.npz equals the 12-05 file in all {n} arrays")
    run_tests(GATE)
    d_old = json.loads((OLD / "decision.json").read_text(encoding="utf-8"))
    d_gate = json.loads((GATE / "decision.json").read_text(encoding="utf-8"))
    assert d_gate == d_old, "gate: decision.json differs from 12-05"
    for f in ("check_gains.csv", "check_per_spot.csv", "CHECK_results.txt"):
        assert (OLD / f).read_bytes() == (GATE / f).read_bytes(), f"gate: {f} differs from 12-05"
    qa.append("gate: decision.json equal to 12-05; check_gains.csv, check_per_spot.csv, CHECK_results.txt "
              "byte-identical to 12-05")
    print("\n".join(qa[1:]), flush=True)

    # ---- the check on Ofir's lines
    distances(OUT, ofir_geom, "Ofir's glass marking, data/site/glass_ofir_2026-12-09 (scripts/ofir_glass.py)")
    run_tests(OUT)
    d_new = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    g_old = pd.read_csv(OLD / "check_gains.csv", keep_default_na=False)  # keep the score label "NA" as text
    g_new = pd.read_csv(OUT / "check_gains.csv", keep_default_na=False)

    # ---- 12-05 against now
    rows = ["# Map check: the 12-05 lines against Ofir's glass (2026-12-09)", "",
            f"Rules unchanged: {mc.fingerprints()}.",
            "Test S as on 12-05: a pass needs a gain of at least 0.10 in at least 6 of the 8 models. "
            "Walls and glass both block, so only glass drawn where nothing was drawn before can change a distance.", "",
            "| Score | Area | Models reaching the margin, 12-05 | Now | Shading, 12-05 | Now |", "|---|---|---|---|---|---|"]
    for s in ("PA", "NA"):
        for area in mc.RULES["check_areas"]:
            a, b = d_old[s][area], d_new[s][area]
            rows.append(f"| {s} | {area} | {a['ais_reaching_margin']} of 8 | {b['ais_reaching_margin']} of 8 | "
                        f"{'yes' if a['shading'] else 'no'} | {'yes' if b['shading'] else 'no'} |")
    rows += ["", "Gains by model (12-05 -> now; * = reaches the margin of 0.10):", ""]
    key = ["score", "area", "target"]
    m = g_old.merge(g_new, on=key, suffixes=("_old", "_new"))
    for (s, area), x in m.groupby(["score", "area"], sort=False):
        rows.append(f"- {s}, {area}: " + "; ".join(
            f"{mc.RULES_SHORT.get(t, t)} {r.gain_old:+.3f}{'*' if r.gain_old >= mc.RULES['margin_gain'] else ''}"
            f" -> {r.gain_new:+.3f}{'*' if r.gain_new >= mc.RULES['margin_gain'] else ''}"
            for t, r in zip(x.target, x.itertuples())))
    rows += ["", "Distances (plans and positions only):", "", "12-05:", "```",
             (OLD / "distances.txt").read_text(encoding="utf-8").strip(), "```", "", "Now:", "```",
             (OUT / "distances.txt").read_text(encoding="utf-8").strip(), "```"]
    dn, do = np.load(OUT / "distances.npz"), np.load(OLD / "distances.npz")
    rows += ["", "Walking distances that changed (pairs of spots, both directions counted once):", ""]
    for area in mc.RULES["check_areas"]:
        A, B = do[f"{area}|{mc.DRAWN}"], dn[f"{area}|{mc.DRAWN}"]
        iu = np.triu_indices_from(A, 1)
        a, b = A[iu], B[iu]
        fin = np.isfinite(a) & np.isfinite(b)
        ch = fin & (np.abs(a - b) > 1e-6)
        lost = np.isfinite(a) & ~np.isfinite(b)
        rel = np.abs(b[ch] - a[ch]) / a[ch] if ch.any() else np.array([0.0])
        rows.append(f"- {area}: {int(ch.sum())} of {len(a)} pairs changed (median change {np.median(rel):.1%}, "
                    f"largest {rel.max():.1%}); {int(lost.sum())} pairs no longer connected")
    (OUT / "COMPARE.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    after = tree_hash(OLD)
    assert after == before, "12-05 map_check files changed"
    qa.append(f"12-05 map_check/ files unchanged: {len(before)} files, sha256 compared before and after")
    qa.append(f"heatmap loaded: {'heatmap' in sys.modules}; make_check_assets loaded: {'make_check_assets' in sys.modules}")
    assert "heatmap" not in sys.modules and "make_check_assets" not in sys.modules
    (OUT / "qa.txt").write_text("\n".join(qa) + "\n", encoding="utf-8")
    print("\n".join(rows[:16]))
    print("\n".join(qa))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
