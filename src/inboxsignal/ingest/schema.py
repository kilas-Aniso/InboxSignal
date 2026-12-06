"""The one JSON shape every loader writes to data/raw/.

Both the Graph loader and the .eml fallback produce RawEmail records, so the
rest of the pipeline never needs to know where an email came from.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

REQUIRED_FIELDS = (
    "id",
    "source",
    "received_at",
    "from_name",
    "from_address",
    "subject",
    "body_text",
)
SOURCES = ("graph", "eml")


@dataclass(frozen=True)
class RawEmail:
    id: str
    source: str  # "graph" or "eml"
    received_at: str  # ISO 8601 with timezone
    from_name: str
    from_address: str
    subject: str
    body_text: str

    def to_dict(self) -> dict:
        return asdict(self)


def validate(record: dict) -> list[str]:
    """Return a list of problems with a raw email record (empty means valid)."""
    problems = []
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        problems.append(f"missing fields: {missing}")
    extra = sorted(set(record) - set(REQUIRED_FIELDS))
    if extra:
        problems.append(f"unexpected fields: {extra}")
    for field in REQUIRED_FIELDS:
        if field in record and not isinstance(record[field], str):
            problems.append(f"{field} must be a string")
    if not problems:
        if not record["id"]:
            problems.append("id is empty")
        if record["source"] not in SOURCES:
            problems.append(f"source must be one of {SOURCES}")
        try:
            parsed = datetime.fromisoformat(record["received_at"])
            if parsed.tzinfo is None:
                problems.append("received_at has no timezone")
        except ValueError:
            problems.append("received_at is not ISO 8601")
    return problems


def make_id(source: str, native_id: str) -> str:
    """Stable, filename-safe id derived from the source's own message id."""
    digest = hashlib.sha256(f"{source}:{native_id}".encode()).hexdigest()[:16]
    return f"{source}-{digest}"


def save(email: RawEmail, out_dir: Path) -> Path:
    """Write one email as JSON. Re-running overwrites, so ingest is idempotent."""
    problems = validate(email.to_dict())
    if problems:
        raise ValueError(f"invalid email {email.id}: {problems}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{email.id}.json"
    path.write_text(json.dumps(email.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class _TextExtractor(HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "table"}
    _SKIP = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return normalize_whitespace("".join(parser.parts))


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
