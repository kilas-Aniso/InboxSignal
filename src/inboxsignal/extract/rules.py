"""Rule-based extraction: regex plus the list of known tracker companies.

Written from training emails and LABELING_GUIDE.md only; not tuned on validation
or test emails.
"""

from __future__ import annotations

import re

from inboxsignal.data.companies import company_key
from inboxsignal.extract.schema import Extraction

_ID = r"(?:[A-Z]{1,6}[-_]?)?\d{4,12}(?:-\d{1,3})?"
REQ_PATTERNS = [
    # "(R-6671)", "(Req R-6671)", "(JR2029155-1)", "(ID 10553947)"
    re.compile(rf"\((?:req(?:uisition)?\.?|job\s*id|id)?\s*#?\s*({_ID})\)", re.I),
    # "Requisition: R_1512131", "Job ID 200067926", "Reference Role: R00371984"
    re.compile(
        rf"\b(?:req(?:uisition)?|job\s*(?:id|#|number)|posting\s*(?:id|#)|reference\s*role)"
        rf"\s*(?:id|#|no\.?|number)?\s*[:#]?\s*({_ID})\b",
        re.I,
    ),
    # bare ATS-style IDs: R_1512131, JR113162, R-0000187401, REQ12345
    re.compile(r"\b((?:JR|REQ|R)[-_]?\d{5,12}(?:-\d{1,3})?)\b"),
]
YEAR = re.compile(r"^(?:19|20)\d{2}$")

MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
DATE = (
    rf"(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,?\s+)?{MONTH}\.?\s+\d{{1,2}}(?:,?\s+\d{{4}})?"
)
TIME = r"\d{1,2}(?::\d{2})?\s*(?:AM|PM|a\.m\.|p\.m\.)(?:\s*(?:ET|EST|EDT|PT|PST|PDT|CT|MT))?"
DEADLINE = re.compile(
    rf"\b(?:by|before|no later than|deadline(?: is|:)?|due(?: by| on)?|expires? on|within)\s+"
    rf"({DATE}(?:\s+at\s+{TIME})?|\d+\s+(?:business\s+)?(?:days|hours))",
    re.I,
)
INTERVIEW_TIME = re.compile(
    rf"\b(?:interview|call|screen|conversation|meeting|chat)\b[^.\n]{{0,80}}?\b(?:on|for)\s+"
    rf"({DATE}(?:\s+at\s+{TIME})?)",
    re.I,
)

_REQ_PREFIX = r"(?:(?:JR|REQ|R)[-_]?\d{4,}\s*[-–:]\s*)?"
_STOP = r"(?:\s+\(|\s+on\s+|\s+at\s+|\s+has\s+|\s+was\s+|\s+is\s+|[.!]\s|\.$|$)"
ROLE_PATTERNS = [
    # subjects: "Application status: X", "Thank you for applying - X"
    re.compile(
        r"^(?:application (?:submitted|received|status|update)|thank you for applying|your application(?: for| to)?)\s*[:\-–]\s*"
        + _REQ_PREFIX
        + r"(.+)$",
        re.I,
    ),
    # subjects: "Your coding challenge for X", "Application Status for JR168222 - X"
    re.compile(
        r"\b(?:online assessment|assessment|coding challenge|interview(?: update)?|invitation|application status|update|next steps?)\s+(?:for|-|–)\s+"
        + _REQ_PREFIX
        + r"(.+)$",
        re.I,
    ),
    # body: "your application for the X role"
    re.compile(
        r"\b(?:application for|applying (?:to|for)|interest in)\s+(?:the\s+|our\s+)?(.+?)\s+(?:role|position|opportunity|posting)\b",
        re.I,
    ),
    # body: "interview for X on Monday", "joining Acme as a X."
    re.compile(
        r"\b(?:application for|interview for|applying for the|joining \S+(?: \S+)? as an?)\s+(?:the\s+)?(.+?)"
        + _STOP,
        re.I | re.M,
    ),
]


def find_requisition(text: str) -> str | None:
    for pattern in REQ_PATTERNS:
        for m in pattern.finditer(text):
            value = m.group(1)
            if not YEAR.match(value):
                return value
    return None


def find_company(text: str, sender_domain: str, known: list[str]) -> str | None:
    """Longest known (tracker) company name in the text; else from the sender domain."""
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    hits = [c for c in known if len(company_key(c)) >= 3 and company_key(c) in flat]
    if hits:
        return max(hits, key=lambda c: len(company_key(c)))
    ats = ("myworkday", "workday", "greenhouse", "lever", "ashby", "icims", "taleo",
           "smartrecruiters", "successfactors", "bamboohr", "jobvite", "recruitee")  # fmt: skip
    parts = [p for p in sender_domain.lower().split(".") if p not in ("com", "ca", "net", "io")]
    for p in parts:
        if p and not any(a in p for a in ats):
            return p
    return None


def _clean_role(role: str, known_keys: set[str]) -> str | None:
    role = re.sub(r"\s+\((?:this posting|R[-_]?\d.*|JR\d.*|Req.*)\)$", "", role.strip(), flags=re.I)
    role = re.split(r"\s+(?:has been|was|is|have been)\s+", role)[0]
    role = role.strip(" .,:;-–")
    if not (3 <= len(role) <= 120) or "[" in role or company_key(role) in known_keys:
        return None
    return role


def find_role(subject: str, body: str, known: list[str] = ()) -> str | None:
    known_keys = {company_key(c) for c in known}
    for text in (subject, body):
        for pattern in ROLE_PATTERNS:
            for m in pattern.finditer(text):
                role = _clean_role(m.group(1), known_keys)
                if role:
                    return role
    return None


def extract_rules(subject: str, body: str, sender_domain: str, known: list[str]) -> Extraction:
    text = f"{subject}\n{body}"
    deadline = DEADLINE.search(text)
    interview = INTERVIEW_TIME.search(text)
    return Extraction(
        company=find_company(text, sender_domain, known),
        role=find_role(subject, body, known),
        requisition=find_requisition(text),
        deadline=deadline.group(1) if deadline else None,
        interview_time=interview.group(1) if interview else None,
    )
