"""The chapter's supplement, in the drawing style of Figs. 4 to 8 (2026-12-13).

    python scripts/supplement_chapter.py [--out DIR]
        -> DIR/Supplement.pdf, DIR/figures/S01..S15 *.png, DIR/tables/turning_per_point.csv and scene_*.csv
        (default DIR: output/supplement)

Same numbers as supplement_carbon.py (Gemini Carbon, three-run means; existing run files only, no model is called).
What changes is the drawing (white unmapped buildings, dashed covered areas, darker inner plan lines, as in
affect_maps_darker.py), the figure numbers in the captions, and the scene tables, typeset instead of plain text.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import affect_maps_darker as ad  # noqa: E402
import supplement_carbon as sc  # noqa: E402

ab, am, ar, em, mc, pd = ad.ab, ad.am, sc.ar, sc.em, sc.mc, sc.pd
TITLE = "Emotion Maps of Built Urban and Architectural Space: Vision-Language Models Chart Positive and Negative Affect"
CSS = """
* {font-family: 'Times New Roman', serif;} body {font-size: 10pt; line-height: 1.25;}
h1 {font-size: 16pt; margin: 0 0 8pt 0;} h2 {font-size: 12pt; margin: 14pt 0 5pt 0;}
h3 {font-size: 11pt; font-style: italic; margin: 12pt 0 4pt 0;} p {margin: 0 0 6pt 0;}
.cap {font-size: 8.5pt; margin-top: 4pt;} .pg {page-break-before: always;}
table {font-size: 8pt; border-collapse: collapse; margin: 2pt 0 8pt 0;} td, th {padding: 1.5pt 6pt; text-align: left;
border-bottom: 0.4pt solid #bbbbbb;} li {margin-bottom: 3pt;}
"""


def inline(s):
    s = html.escape(s, quote=False)
    return re.sub(r"`([^`]+)`", r"\1", re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s))


def scene_text():
    t = (ROOT / "output/results/creative_qs/SCENE_RESULTS.md").read_text(encoding="utf-8")
    for a, b in (("Garden minus building", "Square minus building"), ("Garden vs building", "Square and building"),
                 ("garden mean", "square mean"),
                 ("Rules: RULES.md (sha256 5558d0f1e2b0…, fixed before the numbers). ", ""),
                 (" (AMENDMENT_1.md)", ""), ("words_check_judged.csv, ", "")):
        t = t.replace(a, b)
    return t.splitlines()


def md_html(lines):
    out, i, n = [], 0, 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            body = [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>")
            continue
        if ln.startswith("## "):
            n += 1
            out.append(f"<h3{' class=pg' if n == 8 else ''}>4.{n} {inline(re.sub(r'^[0-9]+[.] ', '', ln[3:]))}</h3>")
        elif ln.startswith("- "):
            out.append(f"<p>• {inline(ln[2:])}</p>")
        elif ln.strip() and not ln.startswith(("# ", "Checks:")):
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "".join(out)


def draw_maps(out):
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    dec = json.loads(am.DECISION.read_text(encoding="utf-8"))
    assert dec["fingerprints"] == mc.fingerprints()
    mp = pd.read_csv(em.RQ1 / "map_points.csv", dtype={"code": str})
    allc = pd.read_csv(sc.POINT_POSITIONS, dtype={"code": str}).code
    d, G, _, _ = am.prepare(ab.AREA, mp, dec, {})
    ab.STATE.update(dashed=ab.dashed_garden(), mask=ab.masks(G, d))
    am.draw_lines = ad.draw_lines
    ar.draw = ab.draw  # Culture Square only; the other areas fall through to the usual drawing
    items, k, tmp = [], 0, out / "_tmp"
    for f in ("spot8", "v2"):
        name_f, mb = sc.FORMAT_NAME[f], sc.fmt_means(f)
        rng = sc.set_scale(mb, allc)
        for area in sc.AREAS:
            k += 1
            ab.STATE["area"] = area
            info = sc.amu.draw_area_units(area, mp, dec, mb, tmp)
            p = fig / f"S{k:02d}_{name_f}_{info['file']}"
            shutil.move(tmp / info["file"], p)
            items.append((p, f"<b>Fig. S{k}</b> Gemini Carbon's {name_f} maps of {am.NAME[area]} ({info['points']} points), "
                          f"with (a) PA and (b) NA, each the mean of three runs, drawn as Figs. 4 to 8 of the chapter. The "
                          f"colour runs from the lowest to the highest {name_f} score over the 223 points, "
                          f"{rng['PA'][0]:.1f} to {rng['PA'][1]:.1f} for PA and {rng['NA'][0]:.1f} to {rng['NA'][1]:.1f} "
                          f"for NA. The hide-one-point check does not cover this format"))
            print(p.name, info["points"], rng, flush=True)
    gap = sc.turning()
    gap.index = gap.index.astype(str)
    (out / "tables").mkdir(exist_ok=True)
    gap.round(3).to_csv(out / "tables" / "turning_per_point.csv")
    vmax = {"PA": 10.0, "NA": 5.0}
    for area in sc.AREAS:
        k += 1
        name = am.NAME[area]
        p = fig / f"S{k:02d}_turning_{name.replace(',', '').replace(' ', '_')}.png"
        sc.turning_map(area, mp, dec, gap, vmax, p)
        items.append((p, f"<b>Fig. S{k}</b> How much Gemini Carbon's ratings change as a visitor turns on the spot in {name}: "
                      f"at each point, the highest minus the lowest of the four level views, for (a) PA and (b) NA, in PANAS "
                      f"points (single photos, each view the mean of three runs). Darker means a larger change, and points "
                      f"above 10 (PA) or 5 (NA) take the end colour"))
        print(p.name, flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return items


def build_pdf(out, items):
    import fitz
    from PIL import Image
    small = out / "_small"
    small.mkdir(exist_ok=True)
    heads = {0: "1 Maps of the 8-View Format", 5: "2 Maps of the Single-Photo Format", 10: "3 Change Between the Four Level Views"}
    intro = {0: "The main maps of the chapter use panoramas. These maps show the 8-view format, in which a model rates all eight "
                "views of a point in one request.",
             5: "In the single-photo format, a point's score is the mean of the ratings of its eight views.",
             10: "Each dot is one point. The values are in tables/turning_per_point.csv."}
    h = [f"<h1>Supplementary Material</h1><p><b>{html.escape(TITLE)}</b></p>"]
    for i, (p, cap) in enumerate(items):
        im = Image.open(p).convert("RGB")
        w = 1950  # 16.5 cm at 300 dpi
        im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).save(small / (p.stem + ".jpg"), quality=93)
        if i in heads:
            h.append(f"<h2{' class=pg' if i else ''}>{heads[i]}</h2><p>{intro[i]}</p>")
        wpt = 400 if im.height / im.width > 0.5 else 468  # two tall figures and their captions fit one page
        h.append(f"<div><img src='{p.stem}.jpg' width='{wpt}'><p class='cap'>{cap}</p></div>")
    h.append("<h2 class='pg'>4 Scene Features: Full Results</h2><p>M0 compares the square with the building alone. "
             "M1 adds the five scene features to the same regression. In the tables of checks, the sign gives the direction of "
             "the effect and the number counts the models with a clear effect.</p>" + md_html(scene_text()))
    story = fitz.Story(html="".join(h), user_css=CSS, archive=fitz.Archive(str(small)))
    w = fitz.DocumentWriter(str(out / "_s.pdf"))
    box, where, more, n = fitz.paper_rect("a4"), fitz.Rect(63, 57, 533, 785), 1, 0
    while more:
        dev = w.begin_page(box)
        more, _ = story.place(where)
        story.draw(dev)
        w.end_page()
        n += 1
        assert n < 60
    w.close()
    doc = fitz.open(out / "_s.pdf")
    for i, pg in enumerate(doc):
        pg.wrap_contents()
        pg.insert_text((295, 815), str(i + 1), fontsize=8.5, fontname="tiro")
    doc.set_metadata({"title": "Supplementary Material: " + TITLE})
    doc.save(out / "Supplement.pdf", garbage=4, deflate=True)
    doc.close()
    del story, w, dev
    (out / "_s.pdf").unlink(missing_ok=True)
    shutil.rmtree(small, ignore_errors=True)
    print("pages", n)


def main():
    a = sys.argv
    out = Path(a[a.index("--out") + 1]) if "--out" in a else ROOT / "output/supplement"
    if "--pdf-only" in a:  # figures exist already; captions are kept in _items.json
        items = [(out / "figures" / n, c) for n, c in json.loads((out / "_items.json").read_text(encoding="utf-8"))]
    else:
        items = draw_maps(out)
        (out / "_items.json").write_text(json.dumps([[p.name, c] for p, c in items]), encoding="utf-8")
    for n in ("scene_estimates", "scene_items", "scene_views", "scene_disagreement", "scene_words", "scene_features_pano"):
        shutil.copy2(ROOT / f"output/results/creative_qs/{n}.csv", out / "tables" / f"{n}.csv")
    build_pdf(out, items)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
