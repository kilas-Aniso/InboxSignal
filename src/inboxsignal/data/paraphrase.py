"""Day 2: Claude rewrites synthetic emails so the training text is less template-like.

Rules (PLAN.md section 2):
- Only synthetic emails go in. Real emails are never shown to the model.
- Synthetic emails from companies in the real test set are skipped (they are
  dropped from training anyway, so paraphrasing them would only cost money).
- Facts must survive: company, role title, requisition ID and [CANDIDATE].
  A rewrite that loses one is retried once, then skipped and counted.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace

from pydantic import BaseModel

from inboxsignal.data.companies import company_groups, company_key
from inboxsignal.data.dataset import Example
from inboxsignal.ingest.schema import normalize_whitespace
from inboxsignal.labels import DISPLAY_NAMES
from inboxsignal.llm import DEFAULT_MODEL, LLMError, Spend, structured_call
from inboxsignal.redact import redact

STYLES = [
    "a short, plain automated message from an applicant tracking system",
    "a warm, personal note from a university recruiter, a little informal",
    "a formal corporate message with a long legal or privacy footer",
    "a very brief message of two or three sentences",
    "a detailed message with bullet points and practical instructions",
    "a friendly startup tone with casual wording",
    "a message that opens with company news or values before the main point",
    "a bilingual Canadian message with a short French version after the English",
]

SYSTEM = """You rewrite synthetic recruiting emails for a machine learning dataset.

Rewrite the email in the requested style so the wording, sentence structure, order and \
length are clearly different from the original. Rules:
- Keep the meaning: it must stay the same type of email (given below). Do not add a \
second decision or a different request.
- Copy these facts exactly as written: the company name, the role title, the \
requisition ID (if any), dates, times and deadlines.
- Keep placeholders exactly: [CANDIDATE] for the applicant, [LINK] for links, [NAME] \
for recruiters. Never invent real-looking personal names, emails, phone numbers or URLs.
- Return a subject line and a plain-text body."""


class Rewrite(BaseModel):
    subject: str
    body: str


@dataclass
class ParaphraseStats:
    attempted: int = 0
    written: int = 0
    retried: int = 0
    skipped: int = 0
    skipped_test_company: int = 0


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _role_core(role: str) -> str:
    """Role title without a trailing requisition in parentheses."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", role).strip()


def missing_facts(original: Example, subject: str, body: str) -> list[str]:
    text = f"{subject}\n{body}"
    flat = _squash(text)
    missing = []
    if company_key(original.company) not in flat:
        missing.append(f"company name '{original.company}'")
    role = _role_core(original.role)
    if role and _squash(role) not in flat:
        missing.append(f"role title '{role}'")
    if original.requisition and original.requisition.lower() not in text.lower():
        missing.append(f"requisition ID '{original.requisition}'")
    if "[CANDIDATE]" in original.body_text and "[CANDIDATE]" not in text:
        missing.append("the [CANDIDATE] placeholder")
    return missing


def _prompt(e: Example, style: str, missing: list[str] | None) -> str:
    lines = [
        f"Email type: {DISPLAY_NAMES[e.label]} ({e.label})",
        f"Style: {style}",
        f"Company: {e.company}",
        f"Role title: {_role_core(e.role) or '(none)'}",
        f"Requisition ID: {e.requisition or '(none)'}",
        "",
        f"Original subject: {e.subject}",
        "Original body:",
        e.body_text,
    ]
    if missing:
        lines += ["", "Your last rewrite dropped: " + "; ".join(missing) + ". Include them."]
    return "\n".join(lines)


def paraphrase(
    synthetic: list[Example],
    real: list[Example],
    client,
    *,
    per_email: int = 1,
    seed: int = 42,
    model: str = DEFAULT_MODEL,
    limit: int | None = None,
    spend: Spend | None = None,
    progress=None,
) -> tuple[list[Example], ParaphraseStats]:
    if any(e.source != "synthetic" for e in synthetic):
        raise ValueError("only synthetic emails may be paraphrased")
    stats = ParaphraseStats()
    group = company_groups([e.company for e in synthetic + real])
    test_groups = {group[e.company] for e in real}
    todo = []
    for e in sorted(synthetic, key=lambda e: e.id):
        if group[e.company] in test_groups:
            stats.skipped_test_company += 1
        else:
            todo.append(e)
    if limit is not None:
        todo = todo[:limit]

    out: list[Example] = []
    for n, e in enumerate(todo, 1):
        for k in range(1, per_email + 1):
            stats.attempted += 1
            style = random.Random(f"{seed}:{e.id}:{k}").choice(STYLES)
            missing = None
            result = None
            for attempt in range(2):
                try:
                    rewrite = structured_call(
                        client,
                        model=model,
                        system=SYSTEM,
                        user=_prompt(e, style, missing),
                        schema=Rewrite,
                        spend=spend,
                    )
                except LLMError:
                    break
                missing = missing_facts(e, rewrite.subject, rewrite.body)
                if not missing:
                    result = rewrite
                    break
                if attempt == 0:
                    stats.retried += 1
            if result is None:
                stats.skipped += 1
                continue
            keep = [e.company, *re.findall(r"\(([^)]*)\)", e.company)]
            out.append(
                replace(
                    e,
                    id=f"{e.id}_p{k}",
                    subject=redact(normalize_whitespace(result.subject), keep=keep),
                    body_text=redact(normalize_whitespace(result.body), keep=keep),
                )
            )
            stats.written += 1
        if progress:
            progress(n, len(todo))
    return out, stats
