"""The whole flow for one email: classify -> extract -> match -> propose.

Nothing here writes anywhere. Writing is done by `inboxsignal-sync` after the
user approves each proposal (PLAN.md rule 6).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

from inboxsignal.data.tracker import TrackerRow
from inboxsignal.extract.rules import extract_rules
from inboxsignal.extract.schema import Extraction
from inboxsignal.labels import DISPLAY_NAMES
from inboxsignal.redact import redact
from inboxsignal.sync.matcher import Match, load_threshold, match
from inboxsignal.sync.status import propose

# (text) -> (label, confidence)
Classify = Callable[[str], tuple[str, float]]
MIN_CONFIDENCE = 0.6  # below this the label is shown but no change is proposed


@dataclass
class Result:
    label: str
    label_display: str
    confidence: float
    fields: Extraction
    match: Match
    row: TrackerRow | None
    current_status: str | None
    new_status: str | None
    reason: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fields"] = self.fields.to_dict()
        d["row"] = asdict(self.row) if self.row else None
        return d


def process(
    subject: str,
    body: str,
    sender_domain: str,
    classify: Classify,
    tracker: list[TrackerRow],
    threshold: float | None = None,
) -> Result:
    known = sorted({t.company for t in tracker})
    subject, body = redact(subject, keep=known), redact(body, keep=known)
    label, conf = classify(f"{subject}\n\n{body}")
    fields = extract_rules(subject, body, sender_domain, known)
    m = match(fields, tracker)
    row_id = m.accepted(load_threshold() if threshold is None else threshold)
    row = next((t for t in tracker if t.row_id == row_id), None)
    if row is None:
        new, reason = None, "no confident tracker match"
    elif conf < MIN_CONFIDENCE:
        new, reason = None, f"label confidence {conf:.2f} is below {MIN_CONFIDENCE}"
    else:
        p = propose(row.status, label)
        new, reason = p.new_status, p.reason
    return Result(label, DISPLAY_NAMES[label], conf, fields, m, row,
                  row.status if row else None, new, reason)  # fmt: skip
