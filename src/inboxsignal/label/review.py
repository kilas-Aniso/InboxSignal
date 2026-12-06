"""Day 3: check each suggested label by hand, record gold fields and the tracker row.

The review file is a CSV (data/labeling/review.csv) that is saved after every
email, so you can stop and resume. It can also be opened in a spreadsheet.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from inboxsignal.data.companies import company_groups
from inboxsignal.data.tracker import TrackerRow
from inboxsignal.labels import DISPLAY_NAMES, LABELS

FIELDS = [
    "id", "origin", "received_at", "sender_domain", "subject", "body",
    "suggested_label", "suggested_reason", "suggested_company", "suggested_role",
    "suggested_requisition",
    "label", "company", "role", "requisition", "tracker_row", "reviewed",
]  # fmt: skip
LOCAL_TZ = ZoneInfo("America/Toronto")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(path)


def merge(existing: list[dict], new: list[dict]) -> list[dict]:
    """Add new rows; never overwrite a row that is already in the file."""
    seen = {r["id"] for r in existing}
    return existing + [r for r in new if r["id"] not in seen]


def tracker_candidates(row: dict, tracker: list[TrackerRow], limit: int = 8) -> list[TrackerRow]:
    """Requisition matches first, then rows from the same company group."""
    req = (row.get("requisition") or row.get("suggested_requisition") or "").lower()
    company = row.get("company") or row.get("suggested_company") or ""
    by_req = [t for t in tracker if req and req in t.role.lower()]
    groups = company_groups([company, *(t.company for t in tracker)]) if company else {}
    same = [t for t in tracker if company and groups.get(t.company) == groups.get(company)]
    out = []
    for t in by_req + same:
        if t not in out:
            out.append(t)
    return out[:limit]


def review(
    rows: list[dict],
    tracker: list[TrackerRow],
    save: Callable[[list[dict]], None],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Walk through unreviewed rows. Returns how many were reviewed this session."""
    keys = {str(i): label for i, label in enumerate(LABELS, 1)}
    menu = "  ".join(f"{i}={DISPLAY_NAMES[lbl]}" for i, lbl in keys.items())
    done = 0
    todo = [r for r in rows if r.get("reviewed") != "yes"]
    for n, row in enumerate(todo, 1):
        show(f"\n=== {n}/{len(todo)}  {row['id']}  ({row['sender_domain']}) ===")
        show(f"Subject: {row['subject']}")
        body = row["body"]
        show(body if len(body) <= 1500 else body[:1500] + " [...]")
        show(f"\nSuggested: {row['suggested_label']}  ({row['suggested_reason']})")
        answer = ask(f"Label? Enter=accept  {menu}  s=skip  q=quit: ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        if answer and answer not in keys:
            show("Not a choice; skipping this email for now.")
            continue
        row["label"] = keys[answer] if answer else row["suggested_label"]
        for field in ("company", "role", "requisition"):
            default = row.get(field) or row.get(f"suggested_{field}", "")
            typed = ask(f"{field.capitalize()} [{default}] (Enter=keep, -=blank): ").strip()
            row[field] = "" if typed == "-" else (typed or default)
        cands = tracker_candidates(row, tracker)
        for i, t in enumerate(cands, 1):
            show(f"  {i}. row {t.row_id}: {t.company} | {t.role} | {t.status}")
        default_row = str(cands[0].row_id) if cands else "0"
        typed = ask(f"Tracker row? Enter={default_row}, a list number, r<row id>, 0=none: ").strip()
        if not typed:
            row["tracker_row"] = default_row
        elif typed.startswith("r") and typed[1:].isdigit():
            row["tracker_row"] = typed[1:]
        elif typed.isdigit() and 1 <= int(typed) <= len(cands):
            row["tracker_row"] = str(cands[int(typed) - 1].row_id)
        else:
            row["tracker_row"] = "0"
        row["tracker_row"] = "" if row["tracker_row"] == "0" else row["tracker_row"]
        row["reviewed"] = "yes"
        done += 1
        save(rows)
    return done


def label_quality(rows: list[dict]) -> str:
    """Markdown: how often the model's suggested label was changed. Counts only, no text."""
    checked = [r for r in rows if r.get("reviewed") == "yes" and r.get("origin") == "new"]
    lines = ["# Label quality", "", "Generated by `inboxsignal-label export`.", ""]
    if not checked:
        return "\n".join(lines + ["No model-suggested labels have been reviewed yet."]) + "\n"
    changed = [r for r in checked if r["label"] != r["suggested_label"]]
    lines += [
        f"- Emails reviewed: {len(checked)}",
        f"- Labels I changed: {len(changed)} ({len(changed) / len(checked):.0%})",
        "",
        "| Suggested | Final | Count |",
        "|---|---|---:|",
    ]
    pairs = Counter((r["suggested_label"], r["label"]) for r in changed)
    for (s, f), n in sorted(pairs.items()):
        lines.append(f"| {DISPLAY_NAMES[s]} | {DISPLAY_NAMES[f]} | {n} |")
    return "\n".join(lines) + "\n"


REAL_FIELDS = [
    "id", "source", "company", "role", "requisition", "sender", "sender_domain",
    "received_local", "subject", "body", "label", "template_parts", "tracker_row",
]  # fmt: skip
GOLD_FIELDS = ["id", "label", "company", "role", "requisition", "tracker_row"]


def export(rows: list[dict], real_csv: Path, gold_csv: Path) -> tuple[int, int]:
    """Write reviewed new emails in the real-email CSV format, and gold fields for all."""
    reviewed = [r for r in rows if r.get("reviewed") == "yes"]
    new = [r for r in reviewed if r.get("origin") == "new"]
    missing = [r["id"] for r in new if not r.get("company")]
    if missing:
        raise ValueError(f"set a company for: {missing[:5]} (the split groups by company)")
    real_csv.parent.mkdir(parents=True, exist_ok=True)
    with real_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REAL_FIELDS)
        w.writeheader()
        for r in new:
            when = datetime.fromisoformat(r["received_at"]).astimezone(LOCAL_TZ)
            w.writerow(
                {
                    "id": r["id"],
                    "source": "real",
                    "company": r["company"],
                    "role": r["role"],
                    "requisition": r["requisition"],
                    "sender": "",
                    "sender_domain": r["sender_domain"],
                    "received_local": when.strftime("%Y-%m-%d %H:%M"),
                    "subject": r["subject"],
                    "body": r["body"],
                    "label": r["label"].lower(),
                    "template_parts": "",
                    "tracker_row": r["tracker_row"],
                }  # fmt: skip
            )
    with gold_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=GOLD_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(reviewed)
    return len(new), len(reviewed)
