"""Remove personal details from email text (PLAN.md section 2, rule 1).

Replaced:  email addresses -> [EMAIL], phone numbers -> [PHONE], URLs -> [LINK],
           candidate/applicant IDs -> [CANDIDATE_ID], my own name -> [CANDIDATE],
           the greeting name -> [CANDIDATE], recruiter names in sign-offs and
           "Recruiter: ..." lines -> [NAME].
Kept:      company names (pass them in `keep`), role titles, requisition IDs,
           dates. Extraction and matching need these.

Name detection is rule-based, so it is conservative: it only redacts a name
where emails put names (greeting, sign-off, "My name is", "Recruiter:").
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LINK_PLACEHOLDER = re.compile(r"\bhttps?://\[LINK\]", re.I)
URL = re.compile(r"\bhttps?://[^\s<>\"')\[\]]+|\bwww\.[^\s<>\"')\[\]]+", re.I)
PHONE = re.compile(
    r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
    r"(?:\s*(?:x|ext\.?|extension)\s*\d{1,6})?(?![\w-])",
    re.I,
)
CANDIDATE_ID = re.compile(
    r"(?i)\b((?:candidate|applicant|application)\s*(?:id|number|no\.?|#)\s*[:#]?\s*)"
    r"(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}"
)

_NAME_WORD = r"[A-Z][a-zA-Z'\u00c0-\u017f-]+"
_PERSON = rf"{_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,2}}"  # one line only

GREETING = re.compile(rf"\b(Hi|Hello|Hey|Dear|Bonjour|Greetings)([ \t]+)({_PERSON})([ \t]*[,!:])")
SIGN_OFF = re.compile(
    r"\b(Best regards|Kind regards|Warm regards|Warmest regards|Regards|Sincerely|"
    r"Best wishes|All the best|Many thanks|Thanks again|Thank you|Thanks|Cheers|Best)"
    rf"([,!]?)([ \t]*\n[ \t]*|[ \t]+)({_PERSON})\b"
)
LABELLED_NAME = re.compile(
    rf"(?i:\b(recruiter|recruiting contact|contact|hiring manager|coordinator|"
    rf"interviewer|talent partner)\s*:\s*)({_PERSON})\b"
)
MY_NAME_IS = re.compile(rf"\b(?i:my name is|i am|i'm)([ \t]+)({_PERSON})\b")

# Words that mean "this is a team or company, not a person".
NOT_A_PERSON = {
    w.lower()
    for w in """
    team teams recruiting recruitment recruiter recruiters talent acquisition careers career
    hr human resources people university campus student students early program programs
    hiring staffing inc ltd llc corp corporation company group bank financial canada
    the our your all everyone there candidate candidates applicant applicants
    you again for so very much in advance sir madam whom concern
    """.split()
}


def _my_names() -> list[str]:
    from dotenv import load_dotenv

    load_dotenv()  # INBOXSIGNAL_MY_NAMES may live in .env
    raw = os.environ.get("INBOXSIGNAL_MY_NAMES", "")
    return [n.strip() for n in raw.split(",") if n.strip()]


def _keep_words(keep: Iterable[str]) -> set[str]:
    words = set()
    for name in keep:
        words.update(w.lower() for w in re.findall(r"[A-Za-z0-9'&-]+", name))
    return words


def _is_person(name: str, keep_words: set[str]) -> bool:
    words = [w.lower() for w in name.split()]
    if not words:
        return False
    return not any(w in NOT_A_PERSON or w in keep_words for w in words)


def redact(text: str, keep: Iterable[str] = (), my_names: Iterable[str] | None = None) -> str:
    """Return text with personal details replaced by placeholders.

    keep: company names (and similar) that must survive even where a name is
          expected, e.g. "Thank you, Sun Life".
    my_names: the candidate's own names; defaults to INBOXSIGNAL_MY_NAMES (comma list).
    """
    if not text:
        return text
    keep_words = _keep_words(keep)
    names = list(my_names) if my_names is not None else _my_names()

    text = EMAIL.sub("[EMAIL]", text)
    text = LINK_PLACEHOLDER.sub("[LINK]", text)
    text = URL.sub("[LINK]", text)
    text = CANDIDATE_ID.sub(lambda m: m.group(1) + "[CANDIDATE_ID]", text)
    text = PHONE.sub("[PHONE]", text)

    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", "[CANDIDATE]", text)

    def greeting(m: re.Match) -> str:
        if not _is_person(m.group(3), keep_words):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}[CANDIDATE]{m.group(4)}"

    def sign_off(m: re.Match) -> str:
        if not _is_person(m.group(4), keep_words):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(3)}[NAME]"

    def labelled(m: re.Match) -> str:
        if not _is_person(m.group(2), keep_words):
            return m.group(0)
        return m.group(0)[: m.start(2) - m.start(0)] + "[NAME]"

    def my_name_is(m: re.Match) -> str:
        if not _is_person(m.group(2), keep_words):
            return m.group(0)
        return m.group(0)[: m.start(2) - m.start(0)] + "[NAME]"

    text = GREETING.sub(greeting, text)
    text = SIGN_OFF.sub(sign_off, text)
    text = LABELLED_NAME.sub(labelled, text)
    text = MY_NAME_IS.sub(my_name_is, text)
    return text
