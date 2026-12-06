"""Read the application tracker export (applications.csv)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TRACKER = Path("data/incoming/inboxsignal_v0/data/raw_tracker/applications.csv")


@dataclass(frozen=True)
class TrackerRow:
    row_id: int  # 1-based position in the CSV, stable for a given export
    company: str
    role: str
    term: str
    location: str
    date_applied: str
    status: str


def load_tracker(path: Path = DEFAULT_TRACKER) -> list[TrackerRow]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            TrackerRow(
                row_id=i,
                company=r["company"].strip(),
                role=r["role"].strip(),
                term=r.get("term", "").strip(),
                location=r.get("location", "").strip(),
                date_applied=r.get("date_applied", "").strip(),
                status=r.get("status", "").strip(),
            )
            for i, r in enumerate(csv.DictReader(f), 1)
        ]
