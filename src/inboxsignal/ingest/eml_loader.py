"""Fallback loader: read .eml files exported from Outlook.

Used if Queen's blocks consent for the Graph app. Produces the same RawEmail
shape as graph_client.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

from inboxsignal.ingest.schema import RawEmail, html_to_text, make_id, normalize_whitespace


def _body_text(msg: EmailMessage) -> str:
    part = msg.get_body(preferencelist=("plain",))
    if part is not None:
        return part.get_content()
    part = msg.get_body(preferencelist=("html",))
    if part is not None:
        return html_to_text(part.get_content())
    return ""


def _received_at(msg: EmailMessage) -> str:
    raw = msg.get("Date")
    if raw:
        try:
            dt = parsedate_to_datetime(str(raw))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.isoformat()
        except (TypeError, ValueError):
            pass
    return datetime.fromtimestamp(0, tz=UTC).isoformat()


def load_eml(path: Path) -> RawEmail:
    with path.open("rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    name, address = parseaddr(str(msg.get("From", "")))
    native_id = str(msg.get("Message-ID") or path.name)
    return RawEmail(
        id=make_id("eml", native_id.strip()),
        source="eml",
        received_at=_received_at(msg),
        from_name=name,
        from_address=address.lower(),
        subject=str(msg.get("Subject", "")),
        body_text=normalize_whitespace(_body_text(msg)),
    )


def load_dir(folder: Path) -> Iterator[RawEmail]:
    for path in sorted(folder.rglob("*.eml")):
        yield load_eml(path)
