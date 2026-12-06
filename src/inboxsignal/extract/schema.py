"""What the extractor returns for one email. Every field may be missing (None)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

FIELDS = ("company", "role", "requisition", "deadline", "interview_time")


@dataclass
class Extraction:
    company: str | None = None
    role: str | None = None
    requisition: str | None = None
    deadline: str | None = None
    interview_time: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def merged_with(self, other: Extraction) -> Extraction:
        """Keep my fields; fill the gaps from `other`."""
        return Extraction(**{f: getattr(self, f) or getattr(other, f) for f in FIELDS})
