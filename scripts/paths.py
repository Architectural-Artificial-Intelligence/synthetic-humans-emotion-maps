"""Where the results live since the 2026-12-03 reorganisation: one folder per chapter RQ.

Every script takes its folders from here, so a later move needs one edit.
"""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "output" / "results"
RQ1 = RESULTS / "rq1_maps_direction"   # maps, coherence, direction
RQ2 = RESULTS / "rq2_format"           # image format
RQ3 = RESULTS / "rq3_runs"             # runs needed
RQ4 = RESULTS / "rq4_agreement"        # model agreement and cited features
ARCHIVE = ROOT / "output" / "archive"  # analyses the chapter no longer reports
HEADING = ROOT / "output" / "heading_check" / "heading"
POINT_POSITIONS = RQ1 / "point_positions.csv"  # the points on the plans: code, area, x, y (cm)


def result(name: str) -> Path:
    """Find a results file by name in the RQ folders, then the archive (for the old report scripts)."""
    for d in (RQ1, RQ2, RQ3, RQ4, ARCHIVE):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"{name} is not in any RQ folder under {RESULTS} or in {ARCHIVE}")
