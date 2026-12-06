"""Day 10: turn a label into a proposed tracker Status, following PLAN.md rule 6.

- OTHER emails never change the Status.
- A row marked Offer is never touched.
- A row marked Rejected is closed: later emails do not reopen it.
- Otherwise the Status only moves forward (no downgrades); a rejection may close
  a row at any stage.
"""

from __future__ import annotations

from dataclasses import dataclass

STATUS_FOR_LABEL = {
    "REJECTED": "Rejected",
    "INTERVIEW": "Interview",
    "ASSESSMENT": "Assessment",
    "RECEIVED": "Applied",
    "OTHER": None,
}
# How far along a row is. Statuses not listed (for example blank) rank lowest.
RANK = {
    "": 0,
    "applied": 1,
    "in progress": 2,
    "assessment": 3,
    "online assessment": 3,
    "recruiter interview": 4,
    "interview": 4,
    "final interview": 5,
    "offer": 6,
}


@dataclass
class Proposal:
    new_status: str | None  # None: leave the row alone
    reason: str


def propose(current: str, label: str) -> Proposal:
    cur = current.strip().lower()
    new = STATUS_FOR_LABEL[label]
    if new is None:
        return Proposal(None, "email type does not change the status")
    if cur == "offer":
        return Proposal(None, "row is at Offer: never touched")
    if cur == "rejected":
        return Proposal(None, "row is already Rejected")
    if new == "Rejected":
        return Proposal("Rejected", f"{current or 'blank'} -> Rejected")
    if RANK.get(new.lower(), 0) <= RANK.get(cur, 0):
        return Proposal(None, f"would not move {current} forward")
    return Proposal(new, f"{current or 'blank'} -> {new}")
