"""Day 2: reword synthetic emails by round-trip translation.

English -> French (or German) -> English with the free Helsinki-NLP MarianMT
models, run locally for free. Rules (PLAN.md section 2):
- only synthetic emails, never real ones; real-test companies are skipped;
- facts (company, role, requisition ID, placeholders) are swapped for stand-in
  tokens like ZZB before translation and put back after, so they cannot be
  garbled. A sentence that loses a stand-in keeps its original wording;
- a rewrite that still loses a fact is dropped and counted.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable
from dataclasses import dataclass, replace

from inboxsignal.data.companies import company_groups, company_key
from inboxsignal.data.dataset import Example
from inboxsignal.ingest.schema import normalize_whitespace
from inboxsignal.redact import redact


@dataclass
class RewriteStats:
    attempted: int = 0
    written: int = 0
    skipped: int = 0
    skipped_test_company: int = 0


def select_for_rewrite(
    synthetic: list[Example], real: list[Example], limit: int | None, stats: RewriteStats
) -> list[Example]:
    """Synthetic emails only, minus companies in the real test set, in id order."""
    if any(e.source != "synthetic" for e in synthetic):
        raise ValueError("only synthetic emails may be reworded")
    group = company_groups([e.company for e in synthetic + real])
    test_groups = {group[e.company] for e in real}
    todo = []
    for e in sorted(synthetic, key=lambda e: e.id):
        if group[e.company] in test_groups:
            stats.skipped_test_company += 1
        else:
            todo.append(e)
    return todo[:limit] if limit is not None else todo


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _role_core(role: str) -> str:
    """Role title without a trailing requisition in parentheses."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", role).strip()


def missing_facts(original: Example, subject: str, body: str) -> list[str]:
    """Facts that were in the original email but are gone from the rewrite."""
    before = _squash(f"{original.subject}\n{original.body_text}")
    before_raw = f"{original.subject}\n{original.body_text}".lower()
    text = f"{subject}\n{body}"
    flat = _squash(text)
    missing = []
    key = company_key(original.company)
    if key and key in before and key not in flat:
        missing.append(f"company name '{original.company}'")
    role = _squash(_role_core(original.role))
    if role and role in before and role not in flat:
        missing.append(f"role title '{_role_core(original.role)}'")
    req = original.requisition.lower()
    if req and req in before_raw and req not in text.lower():
        missing.append(f"requisition ID '{original.requisition}'")
    for ph in ("[CANDIDATE]", "[LINK]"):
        if ph.lower() in before_raw and ph not in text:
            missing.append(f"the {ph} placeholder")
    return missing


PLACEHOLDERS = ["[CANDIDATE_ID]", "[CANDIDATE]", "[LINK]", "[NAME]", "[EMAIL]", "[PHONE]"]
MASKS = [f"ZZ{a}" for a in string.ascii_uppercase] + [
    f"ZZ{a}{b}" for a in "QXY" for b in string.ascii_uppercase
]
# translate(texts, src, tgt, sample, seed) -> texts
Translator = Callable[[list[str], str, str, bool, int], list[str]]


def protected_terms(e: Example) -> list[str]:
    terms = set(PLACEHOLDERS)
    for part in re.split(r"[()|]", e.company):
        if len(part.strip()) > 1:
            terms.add(part.strip())
    terms.add(e.company.strip())
    for role in (e.role, _role_core(e.role)):
        if role.strip():
            terms.add(role.strip())
    if e.requisition:
        terms.add(e.requisition)
    return sorted((t for t in terms if t), key=len, reverse=True)


def mask(text: str, terms: list[str]) -> tuple[str, dict[str, str]]:
    found: dict[str, str] = {}
    for term in terms:
        pattern = re.compile(rf"(?<![\w]){re.escape(term)}(?![\w])", re.I)
        if not pattern.search(text):
            continue
        token = MASKS[len(found)]
        found[token] = term
        text = pattern.sub(token, text)
    return text, found


def unmask(text: str, found: dict[str, str]) -> str | None:
    """Put facts back; None if a stand-in went missing or got duplicated oddly."""
    for token in sorted(found, key=len, reverse=True):
        if token not in text:
            return None
        text = text.replace(token, found[token])
    if re.search(r"\bZZ[A-Z]{1,2}\b", text):
        return None
    return text


def segments(text: str) -> list[list[str]]:
    """One list of sentences per line; a blank line is an empty list."""
    return [
        [s for s in re.split(r"(?<=[.!?])\s+", line.strip()) if s] if line.strip() else []
        for line in text.split("\n")
    ]


def _worth_translating(seg: str) -> bool:
    words = re.findall(r"[A-Za-z]{2,}", re.sub(r"\bZZ[A-Z]{1,2}\b", "", seg))
    return len(words) >= 3


def backtranslate_text(text: str, terms: list[str], translate: Translator, pivot: str,
                       seed: int) -> str:  # fmt: skip
    masked, found = mask(text, terms)
    lines = segments(masked)
    flat = [(li, si) for li, line in enumerate(lines) for si in range(len(line))]
    todo = [(li, si) for li, si in flat if _worth_translating(lines[li][si])]
    if todo:
        there = translate([lines[li][si] for li, si in todo], "en", pivot, False, seed)
        back = translate(there, pivot, "en", True, seed)
        for (li, si), new in zip(todo, back, strict=True):
            # keep the original sentence if a stand-in got lost in translation
            needed = re.findall(r"\bZZ[A-Z]{1,2}\b", lines[li][si])
            if new.strip() and all(tok in new for tok in needed):
                lines[li][si] = new.strip()
    restored = unmask("\n".join(" ".join(line) for line in lines), found)
    return restored if restored is not None else text


def backtranslate(
    synthetic: list[Example],
    real: list[Example],
    translate: Translator,
    *,
    pivots: tuple[str, ...] = ("fr",),
    seed: int = 42,
    limit: int | None = None,
    progress=None,
) -> tuple[list[Example], RewriteStats]:
    stats = RewriteStats()
    todo = select_for_rewrite(synthetic, real, limit, stats)
    out = []
    for n, e in enumerate(todo, 1):
        terms = protected_terms(e)
        keep = [e.company, *re.findall(r"\(([^)]*)\)", e.company)]
        for pivot in pivots:
            stats.attempted += 1
            subject = backtranslate_text(e.subject, terms, translate, pivot, seed)
            body = backtranslate_text(e.body_text, terms, translate, pivot, seed + 1)
            subject = redact(normalize_whitespace(subject), keep=keep)
            body = redact(normalize_whitespace(body), keep=keep)
            if missing_facts(e, subject, body) or (subject, body) == (e.subject, e.body_text):
                stats.skipped += 1
                continue
            out.append(replace(e, id=f"{e.id}_bt{pivot}", subject=subject, body_text=body))
            stats.written += 1
        if progress:
            progress(n, len(todo))
    return out, stats


def marian_translator(batch_size: int = 16, device: str | None = None) -> Translator:
    """Free local translator using Helsinki-NLP/opus-mt-{src}-{tgt} models."""
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache: dict[tuple[str, str], tuple] = {}

    def get(src: str, tgt: str):
        if (src, tgt) not in cache:
            name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
            cache[(src, tgt)] = (
                MarianTokenizer.from_pretrained(name),
                MarianMTModel.from_pretrained(name).to(dev).eval(),
            )
        return cache[(src, tgt)]

    @torch.no_grad()
    def translate(texts, src, tgt, sample, seed):
        tok, model = get(src, tgt)
        out = []
        for start in range(0, len(texts), batch_size):
            torch.manual_seed(seed + start)
            batch = tok(
                texts[start : start + batch_size], return_tensors="pt", padding=True,
                truncation=True, max_length=400,
            ).to(dev)  # fmt: skip
            kwargs = {"do_sample": True, "top_p": 0.9} if sample else {"num_beams": 4}
            gen = model.generate(**batch, max_new_tokens=400, **kwargs)
            out += tok.batch_decode(gen, skip_special_tokens=True)
        return out

    return translate
