"""Day 10: propose tracker updates for a folder of .eml files, and apply only the
ones you approve.

  inboxsignal-sync emails/ --tracker-csv my_tracker.csv        # local CSV copy
  inboxsignal-sync emails/ --sheet-id <id>                     # Google Sheet
  inboxsignal-sync emails/ --tracker-csv t.csv --dry-run       # show, never write

Each proposal is shown with its reason and the matched row; nothing is written
unless you answer "y". OTHER emails, Offer rows and downgrades are never proposed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from inboxsignal.ingest.eml_loader import load_dir
from inboxsignal.sync.pipeline import Classify, Result, process
from inboxsignal.sync.sheets import note_text

MODEL_DIR = Path("models/serve")


def onnx_classify(model_dir: Path = MODEL_DIR) -> Classify:
    from inboxsignal.serve.onnx_model import OnnxClassifier

    clf = OnnxClassifier(model_dir)

    def classify(text: str) -> tuple[str, float]:
        label, conf, _ = clf.predict([text])[0]
        return label, conf

    return classify


def describe(subject: str, r: Result) -> str:
    row = (f"row {r.row.row_id}: {r.row.company} | {r.row.role} | status {r.row.status or 'blank'}"
           if r.row else "no tracker row")  # fmt: skip
    change = f"{r.current_status or 'blank'} -> {r.new_status}" if r.new_status else "no change"
    return (
        f"\nSubject: {subject}\n"
        f"  type:   {r.label_display} ({r.confidence:.0%})\n"
        f"  fields: company={r.fields.company} role={r.fields.role} req={r.fields.requisition}\n"
        f"  match:  {row} (score {r.match.score:.0f}, {r.match.method})\n"
        f"  change: {change} ({r.reason})"
    )


def run(
    emails,
    tracker_backend,
    classify: Classify,
    dry_run: bool,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> dict:
    counts = {"emails": 0, "proposed": 0, "applied": 0, "skipped": 0}
    tracker = tracker_backend.rows()
    for e in sorted(emails, key=lambda x: x.received_at):
        counts["emails"] += 1
        domain = e.from_address.rsplit("@", 1)[-1]
        r = process(e.subject, e.body_text, domain, classify, tracker)
        show(describe(e.subject, r))
        if not r.new_status:
            continue
        counts["proposed"] += 1
        if dry_run or ask("  Apply this change? [y/N] ").strip().lower() != "y":
            counts["skipped"] += 1
            continue
        note = note_text(r.label_display, e.received_at[:10])
        tracker_backend.update(r.row.row_id, r.new_status, note)
        counts["applied"] += 1
        tracker = tracker_backend.rows()  # later emails see the new status
    show(f"\n{counts}")
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-sync")
    parser.add_argument("folder", type=Path, help="folder of .eml files")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--tracker-csv", type=Path)
    where.add_argument("--sheet-id")
    parser.add_argument("--worksheet")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--dry-run", action="store_true", help="show proposals, write nothing")
    args = parser.parse_args(argv)

    if args.tracker_csv:
        from inboxsignal.sync.sheets import CsvTracker

        backend = CsvTracker(args.tracker_csv)
    else:
        from inboxsignal.sync.sheets import GoogleSheetTracker

        backend = GoogleSheetTracker(args.sheet_id, args.worksheet)
    run(load_dir(args.folder), backend, onnx_classify(args.model_dir), args.dry_run)


if __name__ == "__main__":
    main()
