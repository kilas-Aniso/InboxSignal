"""Labeling commands (Day 3).

inboxsignal-label prelabel [--raw data/raw]      Claude suggests labels for new emails
inboxsignal-label seed-real                       add the v0 real emails (already labeled)
inboxsignal-label review                          check each row by hand
inboxsignal-label export                          write data/labeled/*.csv + report
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inboxsignal.data.tracker import DEFAULT_TRACKER, load_tracker
from inboxsignal.label import review as rv

REVIEW = Path("data/labeling/review.csv")
REAL_V0 = Path("data/incoming/inboxsignal_v0/data/real/emails_real.csv")


def cmd_prelabel(args) -> None:
    from inboxsignal.label.prelabel import load_raw, prelabel
    from inboxsignal.llm import Spend, make_client

    raw = rv.read_rows(args.review)
    known = {r["id"] for r in raw}
    emails = [e for e in load_raw(args.raw) if "real_" + e["id"] not in known]
    keep = sorted({t.company for t in load_tracker(args.tracker)})
    spend = Spend()
    rows = prelabel(emails, make_client(), keep=keep, model=args.model, spend=spend)
    rv.write_rows(rv.merge(raw, rows), args.review)
    print(f"Added {len(rows)} emails to {args.review}. Cost: ${spend.dollars:.3f}")


def cmd_seed_real(args) -> None:
    from inboxsignal.data.dataset import load_csv

    rows = []
    for e in load_csv(args.source, "real"):
        rows.append(
            {
                "id": e.id,
                "origin": "v0",
                "received_at": e.received_at,
                "sender_domain": e.sender_domain,
                "subject": e.subject,
                "body": e.body_text,
                "suggested_label": e.label,
                "suggested_reason": "label from dataset v0",
                "suggested_company": e.company,
                "suggested_role": e.role,
                "suggested_requisition": e.requisition,
            }  # fmt: skip
        )
    existing = rv.read_rows(args.review)
    merged = rv.merge(existing, rows)
    rv.write_rows(merged, args.review)
    print(f"Added {len(merged) - len(existing)} v0 real emails to {args.review}.")


def cmd_review(args) -> None:
    rows = rv.read_rows(args.review)
    tracker = load_tracker(args.tracker)
    n = rv.review(rows, tracker, save=lambda r: rv.write_rows(r, args.review))
    left = sum(r.get("reviewed") != "yes" for r in rows)
    print(f"\nReviewed {n} this session; {left} left.")


def cmd_export(args) -> None:
    rows = rv.read_rows(args.review)
    n_new, n_all = rv.export(rows, args.real_out, args.gold_out)
    report = rv.label_quality(rows)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/label_quality.md").write_text(report)
    print(f"Wrote {n_new} new real emails to {args.real_out} and gold fields for {n_all}.")
    print(report)


def main(argv: list[str] | None = None) -> None:
    from inboxsignal.llm import FAST_MODEL

    parser = argparse.ArgumentParser(prog="inboxsignal-label")
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prelabel")
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--model", default=FAST_MODEL)
    p.set_defaults(func=cmd_prelabel)
    s = sub.add_parser("seed-real")
    s.add_argument("--source", type=Path, default=REAL_V0)
    s.set_defaults(func=cmd_seed_real)
    sub.add_parser("review").set_defaults(func=cmd_review)
    e = sub.add_parser("export")
    e.add_argument("--real-out", type=Path, default=Path("data/labeled/emails_real_new.csv"))
    e.add_argument("--gold-out", type=Path, default=Path("data/labeled/real_gold.csv"))
    e.set_defaults(func=cmd_export)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
