"""Keyword rules written from LABELING_GUIDE.md, checked in a fixed order.

Written once from the guide and not tuned on validation data, so it stays an
honest baseline. Order matters: a rejection that mentions an interview is still
a rejection, so REJECTED is checked first.
"""

import re

from inboxsignal.baselines.base import Classifier, email_text

RULES: list[tuple[str, list[str]]] = [
    (
        "REJECTED",
        [
            r"not (?:be )?moving forward", r"decided not to (?:move|proceed|pursue)",
            r"not to proceed", r"will not be proceeding", r"other candidates",
            r"(?:have )?not been selected", r"were not selected", r"unable to (?:move|offer)",
            r"regret to inform", r"position has (?:now )?been filled",
            r"no longer (?:under consideration|being considered)", r"unsuccessful",
            r"not (?:a|the right) (?:match|fit)", r"decided to pursue",
        ],
    ),
    (
        "ASSESSMENT",
        [
            r"hackerrank", r"codility", r"codesignal", r"coding (?:challenge|test|assessment)",
            r"online assessment", r"take[- ]home", r"complete (?:the|an|this|your|a) .{0,40}"
            r"(?:assessment|test|challenge)", r"assessment link",
        ],
    ),
    (
        "INTERVIEW",
        [
            r"interview", r"schedule a (?:call|chat|time|meeting)", r"phone screen",
            r"your availability", r"(?:speak|chat|connect) with you", r"calendly",
            r"book a (?:time|slot)", r"hirevue",
        ],
    ),
    (
        "RECEIVED",
        [
            r"thank(?:s| you) for (?:applying|your application|submitting)",
            r"(?:received|receipt of) your application", r"application (?:has been|was) "
            r"(?:received|submitted)", r"successfully submitted", r"application submitted",
        ],
    ),
]  # fmt: skip

_COMPILED = [(label, [re.compile(p, re.I) for p in pats]) for label, pats in RULES]


def keyword_label(text: str) -> str:
    for label, patterns in _COMPILED:
        if any(p.search(text) for p in patterns):
            return label
    return "OTHER"


class Keywords(Classifier):
    name = "keywords"

    def predict(self, examples):
        return [keyword_label(email_text(e)) for e in examples]

    def params(self):
        return {"rules": sum(len(p) for _, p in RULES), "order": "/".join(lbl for lbl, _ in RULES)}
