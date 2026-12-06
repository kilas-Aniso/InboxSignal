"""Day 3: Claude suggests a label and the key fields for new real emails.

Input: RawEmail JSON files from `inboxsignal-ingest` (data/raw/). Each email is
redacted before it is sent (tracker company names are kept). The suggestion is
only a starting point: every row is checked by hand in `review`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from inboxsignal.labels import LABELS
from inboxsignal.llm import FAST_MODEL, Spend, structured_call
from inboxsignal.redact import redact

GUIDE = Path(__file__).resolve().parents[3] / "LABELING_GUIDE.md"

INSTRUCTIONS = """You label recruiting emails for an internship application tracker. \
Follow the labeling guide below exactly. Also pull out the company, the role title \
and the requisition ID if the email states them (null if it does not). Give a \
one-sentence reason for the label.

"""


class Prelabel(BaseModel):
    label: Literal["REJECTED", "INTERVIEW", "ASSESSMENT", "RECEIVED", "OTHER"]
    reason: str
    company: str | None
    role: str | None
    requisition: str | None


assert set(Prelabel.model_fields["label"].annotation.__args__) == set(LABELS)


def system_prompt() -> str:
    return INSTRUCTIONS + GUIDE.read_text(encoding="utf-8")


def email_prompt(subject: str, body: str, sender_domain: str) -> str:
    return f"Sender domain: {sender_domain}\nSubject: {subject}\n\n{body}"


def load_raw(raw_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw_dir.glob("*.json"))]


def prelabel(
    raw: list[dict],
    client,
    *,
    keep: list[str],
    model: str = FAST_MODEL,
    spend: Spend | None = None,
) -> list[dict]:
    """Return review rows (see label.review.FIELDS) with suggestions filled in."""
    system = system_prompt()
    rows = []
    for email in raw:
        subject = redact(email["subject"], keep=keep)
        body = redact(email["body_text"], keep=keep)
        domain = email["from_address"].rpartition("@")[2]
        s = structured_call(
            client,
            model=model,
            system=system,
            user=email_prompt(subject, body, domain),
            schema=Prelabel,
            max_tokens=1024,
            spend=spend,
        )
        rows.append(
            {
                "id": "real_" + email["id"],
                "origin": "new",
                "received_at": email["received_at"],
                "sender_domain": domain,
                "subject": subject,
                "body": body,
                "suggested_label": s.label,
                "suggested_reason": s.reason,
                "suggested_company": s.company or "",
                "suggested_role": s.role or "",
                "suggested_requisition": s.requisition or "",
            }
        )
    return rows
