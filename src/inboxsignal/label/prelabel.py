"""Day 3: suggest a label and the key fields for new real emails, for free.

- Label: our own classifier (the fine-tuned DistilBERT in models/distilbert/best if
  it exists, otherwise TF-IDF trained on the train split), with its confidence.
- Company, role, requisition: looked up in the tracker. A tracker requisition ID
  that appears in the email wins; otherwise the longest tracker company name in it.
Everything runs locally. Every suggestion is checked by hand in `review`.
"""

from __future__ import annotations

import re
from pathlib import Path

from inboxsignal.data.companies import company_key
from inboxsignal.data.dataset import Example, read_jsonl
from inboxsignal.data.tracker import TrackerRow
from inboxsignal.labels import LABELS
from inboxsignal.redact import redact

REQ_IN_ROLE = re.compile(
    r"\((?:req(?:uisition)?\.?\s*|id\s*|job\s*id\s*)?#?\s*([A-Z0-9_-]*\d[A-Z0-9_-]*)\)", re.I
)


def tracker_requisition(row: TrackerRow) -> str:
    m = REQ_IN_ROLE.search(row.role)
    return m.group(1) if m and len(m.group(1)) >= 4 else ""


def suggest_fields(text: str, tracker: list[TrackerRow]) -> dict:
    """Best guess at company/role/requisition from the tracker, or blanks."""
    for row in tracker:
        req = tracker_requisition(row)
        if req and re.search(rf"(?<![\w]){re.escape(req)}(?![\w])", text, re.I):
            return {"company": row.company, "role": row.role, "requisition": req}
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    hits = [
        r for r in tracker if len(company_key(r.company)) >= 3 and company_key(r.company) in flat
    ]
    if hits:
        best = max(hits, key=lambda r: len(company_key(r.company)))
        return {"company": best.company, "role": "", "requisition": ""}
    return {"company": "", "role": "", "requisition": ""}


class Suggester:
    """Wraps whichever local classifier is available; returns (label, confidence)."""

    def __init__(self, model_dir: Path, splits: Path):
        self.model_dir = model_dir
        if (model_dir / "config.json").exists():
            self.kind = "DistilBERT"
        else:
            from inboxsignal.baselines.tfidf import TfidfLogReg

            self.kind = "TF-IDF"
            self.tfidf = TfidfLogReg().fit(read_jsonl(splits / "train.jsonl"))

    def __call__(self, examples: list[Example]) -> list[tuple[str, float]]:
        if self.kind == "DistilBERT":
            from inboxsignal.train.finetune import predict

            labels, probs = predict(self.model_dir, examples)
            return [(lbl, float(p.max())) for lbl, p in zip(labels, probs, strict=True)]
        from inboxsignal.baselines.base import email_text

        probs = self.tfidf.model.predict_proba([email_text(e) for e in examples])
        classes = list(self.tfidf.model.classes_)
        return [(classes[p.argmax()], float(p.max())) for p in probs]


def prelabel(
    raw: list[dict], tracker: list[TrackerRow], suggest, kind: str = "model"
) -> list[dict]:
    """Return review rows (see label.review.FIELDS) with suggestions filled in."""
    keep = sorted({t.company for t in tracker})
    rows, examples = [], []
    for email in raw:
        subject = redact(email["subject"], keep=keep)
        body = redact(email["body_text"], keep=keep)
        domain = email["from_address"].rpartition("@")[2]
        examples.append(
            Example(
                id="real_" + email["id"],
                source="real",
                company="",
                company_key="",
                role="",
                requisition="",
                sender_domain=domain,
                received_at=email["received_at"],
                subject=subject,
                body_text=body,
                label=LABELS[-1],
            )  # fmt: skip
        )
    for e, (label, conf) in zip(examples, suggest(examples) if examples else [], strict=True):
        fields = suggest_fields(f"{e.subject}\n{e.body_text}", tracker)
        rows.append(
            {
                "id": e.id,
                "origin": "new",
                "received_at": e.received_at,
                "sender_domain": e.sender_domain,
                "subject": e.subject,
                "body": e.body_text,
                "suggested_label": label,
                "suggested_reason": f"{kind}, confidence {conf:.2f}",
                "suggested_company": fields["company"],
                "suggested_role": fields["role"],
                "suggested_requisition": fields["requisition"],
            }  # fmt: skip
        )
    return rows


def load_raw(raw_dir: Path) -> list[dict]:
    import json

    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw_dir.glob("*.json"))]
