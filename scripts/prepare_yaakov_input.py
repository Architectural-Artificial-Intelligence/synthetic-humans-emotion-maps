#!/usr/bin/env python3
"""Stage deduplicated input images for the "yaakov" site.

data/site/raw_images_square/ mixes two layouts:
  - flat, already-stitched frames named "<code>.jpg" (e.g. "1.jpg", "21ב.jpg")
  - burst folders "<code>/" holding ~15 near-duplicate frames of the same
    static shot (continuous shooting from a fixed tripod position)

Both flat files and burst frames are already-stitched 2:1 equirectangular
panoramas, NOT dual-fisheye frames. Run index.js with PANAS_INPUT_LAYOUT=auto
(or equirect) so they are used as panoramas rather than re-stitched. This
script just picks ONE representative frame per burst folder (the sharpest,
by Laplacian variance) and copies every location's chosen frame into a flat
staging directory named "<code>.jpg", ready to hand to `node index.js`.

It also cross-checks the resulting location codes against the grid-name
MTEXT entities in a DXF file (yaakov.dxf by default) so mismatches surface
before any GPT-4o calls are made.

Usage:
    python scripts/prepare_yaakov_input.py [--dry-run]
        [--src data/site/raw_images_square] [--dest data/site/raw_images_yaakov]
        [--dxf data/site/dxf/yaakov.dxf]
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".insp"}


def normalize_code(name: str) -> str:
    """Collapse whitespace/ordering differences between filenames and DXF text.

    Filenames consistently put the Hebrew suffix after the number
    ("125 ב", "107 ב"), but yaakov.dxf's MTEXT stores at least one point
    ("75") with the letter run first ("ב75") due to how it was typed --
    each color/font run in the rich text is a separate character group, so
    plain_text() returns them in on-disk order, not display order. Re-sort
    digits before letters so "ב75" and "75 ב" normalize to the same code.
    """
    stripped = re.sub(r"\s+", "", name)
    digits = "".join(re.findall(r"\d", stripped))
    letters = "".join(re.findall(r"\D", stripped))
    return digits + letters if digits else stripped


def sharpness(path: Path) -> float:
    """Laplacian-variance sharpness score; higher = sharper (less blur)."""
    # Downsample for speed -- these are multi-megapixel frames and we only
    # need a relative sharpness ranking between ~15 near-identical shots.
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float64)[::4, ::4]
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(lap.var())


def pick_sharpest(frames: list[Path]) -> Path:
    scored = [(sharpness(f), f) for f in frames]
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def load_dxf_grid_codes(dxf_path: Path) -> set[str]:
    import ezdxf  # noqa: PLC0415

    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()
    codes = set()
    for e in msp:
        if e.dxftype() == "MTEXT" and e.dxf.layer in {"GRID NAMES", "OUTSIDE NAMES GRID", "POINTS"}:
            text = e.plain_text() if hasattr(e, "plain_text") else e.dxf.text
            codes.add(normalize_code(text.strip()))
    return codes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/site/raw_images_square", type=Path)
    ap.add_argument("--dest", default="data/site/raw_images_yaakov", type=Path)
    ap.add_argument("--dxf", default="data/site/dxf/yaakov.dxf", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="Report only, don't copy files")
    args = ap.parse_args()

    src: Path = args.src
    if not src.is_dir():
        raise SystemExit(f"Source folder not found: {src}")

    locations: dict[str, list[Path]] = {}
    for entry in sorted(src.iterdir()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
            code = normalize_code(entry.stem)
            locations.setdefault(code, []).append(entry)
        elif entry.is_dir():
            frames = sorted(
                p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if frames:
                code = normalize_code(entry.name)
                locations.setdefault(code, []).extend(frames)

    print(f"Scanned {src}: {len(locations)} location codes found.")

    chosen: dict[str, Path] = {}
    for code, files in sorted(locations.items()):
        if len(files) == 1:
            chosen[code] = files[0]
        else:
            best = pick_sharpest(files)
            chosen[code] = best
            print(f"  {code}: {len(files)} frames -> picked {best.name}")

    if args.dxf.exists():
        dxf_codes = load_dxf_grid_codes(args.dxf)
        image_codes = set(chosen)
        missing_in_dxf = sorted(image_codes - dxf_codes)
        missing_images = sorted(dxf_codes - image_codes)
        print(f"\nDXF grid-name codes: {len(dxf_codes)} (from {args.dxf})")
        if missing_in_dxf:
            print(f"  Image codes with NO matching DXF grid point ({len(missing_in_dxf)}): {missing_in_dxf}")
        if missing_images:
            print(f"  DXF grid points with NO image ({len(missing_images)}): {missing_images}")
        if not missing_in_dxf and not missing_images:
            print("  All image codes and DXF grid points match exactly.")
    else:
        print(f"\nDXF file not found at {args.dxf}, skipping cross-check.")

    if args.dry_run:
        print(f"\nDry run: would stage {len(chosen)} files into {args.dest} (not writing).")
        return

    args.dest.mkdir(parents=True, exist_ok=True)
    for code, src_file in chosen.items():
        dest_file = args.dest / f"{code}{src_file.suffix.lower()}"
        shutil.copy2(src_file, dest_file)

    print(f"\nStaged {len(chosen)} files into {args.dest}")


if __name__ == "__main__":
    main()
