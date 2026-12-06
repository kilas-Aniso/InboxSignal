"""Day 8: score extractors field by field.

What counts as the right answer (fixed before scoring):
- company: the labeled company; correct if the prediction is the same company
  (same normalized key or alias group). Scored on every email.
- role: the labeled role title (without a trailing requisition in brackets), but
  only where that title is written in the email. Correct if the fuzzy
  token-sort similarity is at least ROLE_CUTOFF.
- requisition: the labeled ID, only where it is written in the email; exact
  match (case-insensitive). On emails without one, predicting an ID counts as a
  false fill.
- deadline / interview_time: no labels exist, so they are extracted but not scored.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from inboxsignal.data.companies import company_groups, company_key
from inboxsignal.data.dataset import Example
from inboxsignal.extract.schema import Extraction

ROLE_CUTOFF = 85


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def role_core(role: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", role).strip()


def gold_fields(e: Example) -> dict:
    text = f"{e.subject}\n{e.body_text}"
    role = role_core(e.role)
    return {
        "company": e.company,
        "role": role if role and _squash(role) in _squash(text) else None,
        "requisition": (
            e.requisition if e.requisition and e.requisition.lower() in text.lower() else None
        ),
    }


def same_company(pred: str | None, gold: str) -> bool:
    if not pred:
        return False
    if company_key(pred) == company_key(gold):
        return True
    groups = company_groups([pred, gold])
    return groups[pred] == groups[gold]


def same_role(pred: str | None, gold: str) -> bool:
    return bool(pred) and fuzz.token_sort_ratio(pred.lower(), gold.lower()) >= ROLE_CUTOFF


def score(examples: list[Example], preds: list[Extraction]) -> dict:
    n = len(examples)
    company_ok = role_n = role_ok = req_n = req_ok = no_req_n = false_fill = 0
    for e, p in zip(examples, preds, strict=True):
        g = gold_fields(e)
        company_ok += same_company(p.company, g["company"])
        if g["role"]:
            role_n += 1
            role_ok += same_role(p.role, g["role"])
        if g["requisition"]:
            req_n += 1
            req_ok += bool(p.requisition) and p.requisition.lower() == g["requisition"].lower()
        else:
            no_req_n += 1
            false_fill += bool(p.requisition)
    rate = lambda a, b: a / b if b else None  # noqa: E731
    return {
        "n": n,
        "company_accuracy": rate(company_ok, n),
        "role_n": role_n,
        "role_accuracy": rate(role_ok, role_n),
        "requisition_n": req_n,
        "requisition_accuracy": rate(req_ok, req_n),
        "requisition_false_fill": rate(false_fill, no_req_n),
        "deadline_found": sum(bool(p.deadline) for p in preds),
        "interview_time_found": sum(bool(p.interview_time) for p in preds),
    }
