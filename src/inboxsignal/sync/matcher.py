"""Day 9: find the tracker row an email is about, or say "no confident match".

Order: (1) a requisition ID that names exactly one tracker row; (2) rows of the
same company (normalized names and aliases, else a fuzzy company name), then
the best fuzzy role match among them. The score is 0-100. Below the threshold
the answer is "no confident match": a wrong row is worse than no row.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from inboxsignal.data.companies import company_groups, company_key
from inboxsignal.data.tracker import TrackerRow
from inboxsignal.extract.schema import Extraction
from inboxsignal.label.prelabel import tracker_requisition

COMPANY_FUZZY_MIN = 90  # for company names that are not an exact or alias match
AMBIGUOUS_MARGIN = 5  # best role score must beat the runner-up by this much
DEFAULT_THRESHOLD = 80


@dataclass
class Match:
    row_id: int | None
    score: float
    method: str  # requisition | company+role | company-only | none

    def accepted(self, threshold: float) -> int | None:
        return self.row_id if self.row_id is not None and self.score >= threshold else None


def _role_core(role: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", role).strip().lower()


def _company_rows(company: str, tracker: list[TrackerRow]) -> list[TrackerRow]:
    groups = company_groups([company, *(t.company for t in tracker)])
    same = [t for t in tracker if groups[t.company] == groups[company]]
    if same:
        return same
    key = company_key(company)
    return [t for t in tracker if fuzz.ratio(key, company_key(t.company)) >= COMPANY_FUZZY_MIN]


def match(ext: Extraction, tracker: list[TrackerRow]) -> Match:
    if ext.requisition:
        req = ext.requisition.lower()
        rows = [t for t in tracker if tracker_requisition(t).lower() == req]
        if len(rows) == 1:
            return Match(rows[0].row_id, 100.0, "requisition")
    if not ext.company:
        return Match(None, 0.0, "none")
    rows = _company_rows(ext.company, tracker)
    if not rows:
        return Match(None, 0.0, "none")
    if not ext.role:
        if len(rows) == 1:
            return Match(rows[0].row_id, 85.0, "company-only")
        return Match(rows[0].row_id, 0.0, "company-only")  # several rows: no way to choose
    role = _role_core(ext.role)
    scored = sorted(
        ((fuzz.token_set_ratio(role, _role_core(t.role)), t) for t in rows),
        key=lambda x: -x[0],
    )
    best_score, best = scored[0]
    if len(scored) > 1 and best_score - scored[1][0] < AMBIGUOUS_MARGIN:
        best_score = min(best_score, 50.0)  # two rows look the same: don't guess
    return Match(best.row_id, float(best_score), "company+role")


def pick_threshold(matches: list[Match], gold: list[int | None]) -> float:
    """Lowest threshold with zero wrong rows on these emails (chosen on validation)."""
    wrong_scores = [m.score for m, g in zip(matches, gold, strict=True)
                    if m.row_id is not None and m.row_id != g]  # fmt: skip
    return max(wrong_scores, default=-1.0) + 1e-9 if wrong_scores else 0.0


def evaluate_matches(matches: list[Match], gold: list[int | None], threshold: float) -> dict:
    """correct: right row, or "no match" when the email has no row. wrong: a wrong row.
    no_match: "no confident match" although the email does have a row."""
    correct = wrong = no_match = 0
    for m, g in zip(matches, gold, strict=True):
        got = m.accepted(threshold)
        if got == g:
            correct += 1
        elif got is None:
            no_match += 1
        else:
            wrong += 1
    n = len(gold)
    return {"n": n, "correct": correct, "wrong": wrong, "no_match": no_match,
            "top1_accuracy": correct / n if n else None, "threshold": threshold}  # fmt: skip


def load_threshold(path=None) -> float:
    """The threshold chosen on validation by `inboxsignal-match`, else the default."""
    import json
    from pathlib import Path

    path = Path(path or "reports/matching_results.json")
    try:
        return float(json.loads(path.read_text())["val"]["threshold"])
    except (OSError, KeyError, ValueError):
        return DEFAULT_THRESHOLD
