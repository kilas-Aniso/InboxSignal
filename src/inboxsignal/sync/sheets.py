"""Where the tracker lives. Two backends with the same interface:

- CsvTracker: a local CSV export (used for dry runs and tests).
- GoogleSheetTracker: the real Google Sheet, via the free Google Sheets API
  (gspread, OAuth on this machine). Only `update` writes, and only after the
  caller has asked me to confirm the row.

Columns are found by their header names (default "Status" and "Notes").
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from inboxsignal.data.tracker import TrackerRow


def _rows_from_records(records: list[dict], status_col: str) -> list[TrackerRow]:
    lower = lambda d: {k.strip().lower(): v for k, v in d.items()}  # noqa: E731
    out = []
    for i, r in enumerate(records, 1):
        r = lower(r)
        out.append(
            TrackerRow(
                row_id=i,
                company=str(r.get("company", "")).strip(),
                role=str(r.get("role", "")).strip(),
                term=str(r.get("term", "")).strip(),
                location=str(r.get("location", "")).strip(),
                date_applied=str(r.get("date_applied", r.get("date applied", ""))).strip(),
                status=str(r.get(status_col.lower(), "")).strip(),
            )  # fmt: skip
        )
    return out


def note_text(label_display: str, email_date: str, today: date | None = None) -> str:
    today = today or date.today()
    return f"{today.isoformat()}: InboxSignal: {label_display} email ({email_date})"


class CsvTracker:
    def __init__(self, path: Path, status_col: str = "status", notes_col: str = "notes"):
        self.path, self.status_col, self.notes_col = path, status_col, notes_col

    def _read(self) -> tuple[list[str], list[dict]]:
        with self.path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader.fieldnames or []), list(reader)

    def rows(self) -> list[TrackerRow]:
        return _rows_from_records(self._read()[1], self.status_col)

    def update(self, row_id: int, status: str, note: str) -> None:
        fields, records = self._read()
        if self.notes_col not in fields:
            fields.append(self.notes_col)
        rec = records[row_id - 1]
        rec[self.status_col] = status
        old = rec.get(self.notes_col) or ""
        rec[self.notes_col] = f"{old} | {note}" if old else note
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)


class GoogleSheetTracker:
    """Needs `pip install -e ".[sheets]"` and an OAuth client file (see README)."""

    def __init__(self, sheet_id: str, worksheet: str | None = None,
                 status_col: str = "Status", notes_col: str = "Notes"):  # fmt: skip
        import gspread

        book = gspread.oauth().open_by_key(sheet_id)
        self.ws = book.worksheet(worksheet) if worksheet else book.sheet1
        self.status_col, self.notes_col = status_col, notes_col
        self.header = [h.strip() for h in self.ws.row_values(1)]

    def _col(self, name: str) -> int:
        lowered = [h.lower() for h in self.header]
        if name.lower() not in lowered:
            raise KeyError(f"no '{name}' column in the sheet header: {self.header}")
        return lowered.index(name.lower()) + 1

    def rows(self) -> list[TrackerRow]:
        return _rows_from_records(self.ws.get_all_records(), self.status_col)

    def update(self, row_id: int, status: str, note: str) -> None:
        sheet_row = row_id + 1  # header is row 1
        self.ws.update_cell(sheet_row, self._col(self.status_col), status)
        notes_col = self._col(self.notes_col)
        old = self.ws.cell(sheet_row, notes_col).value or ""
        self.ws.update_cell(sheet_row, notes_col, f"{old} | {note}" if old else note)
