"""Load the InboxSignal_dataset_v0 export into one record shape.

Expected layout (the dataset lives under data/, which is gitignored):
  <root>/data/synthetic/emails_synthetic.csv
  <root>/data/real/emails_real.csv
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from inboxsignal.data.companies import company_key
from inboxsignal.ingest.schema import normalize_whitespace
from inboxsignal.labels import normalize_label
from inboxsignal.redact import redact

LOCAL_TZ = ZoneInfo("America/Toronto")
SYNTHETIC_CSV = Path("data/synthetic/emails_synthetic.csv")
REAL_CSV = Path("data/real/emails_real.csv")
SOURCES = ("synthetic", "real")


@dataclass(frozen=True)
class Example:
    id: str
    source: str  # "synthetic" or "real"
    company: str
    company_key: str
    role: str
    requisition: str
    sender_domain: str
    received_at: str  # ISO 8601, America/Toronto
    subject: str
    body_text: str
    label: str  # one of labels.LABELS

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(**d)


def _received_at(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        return ""
    return datetime.strptime(raw, "%Y-%m-%d %H:%M").replace(tzinfo=LOCAL_TZ).isoformat()


def load_csv(path: Path, expected_source: str) -> list[Example]:
    if expected_source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    examples = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = row["source"].strip()
            if source != expected_source:
                raise ValueError(f"{path}: row {row['id']} has source {source!r}")
            company = row["company"].strip()
            key = company_key(company)
            keep = [company, *re.findall(r"\(([^)]*)\)", company)]
            if not key:
                raise ValueError(f"{path}: row {row['id']} has no usable company name")
            examples.append(
                Example(
                    id=row["id"].strip(),
                    source=source,
                    company=company,
                    company_key=key,
                    role=row["role"].strip(),
                    requisition=row["requisition"].strip(),
                    sender_domain=row["sender_domain"].strip().lower(),
                    received_at=_received_at(row["received_local"]),
                    subject=redact(normalize_whitespace(row["subject"]), keep=keep),
                    body_text=redact(normalize_whitespace(row["body"]), keep=keep),
                    label=normalize_label(row["label"]),
                )
            )
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return examples


def load_v0(root: Path) -> tuple[list[Example], list[Example]]:
    """Return (synthetic, real) examples from a dataset v0 folder."""
    return (
        load_csv(root / SYNTHETIC_CSV, "synthetic"),
        load_csv(root / REAL_CSV, "real"),
    )


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in sorted(examples, key=lambda e: e.id):
            f.write(json.dumps(e.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as f:
        return [Example.from_dict(json.loads(line)) for line in f if line.strip()]
