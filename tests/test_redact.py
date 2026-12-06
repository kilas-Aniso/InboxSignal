"""Day 2: redaction on tricky made-up examples. No real people or emails here."""

import pytest

from inboxsignal.redact import redact

CASES = [
    # 1. email address, including plus-addressing and subdomains
    (
        "Questions? Write to jane.doe+jobs@talent.acme-corp.example.com today.",
        "Questions? Write to [EMAIL] today.",
        (),
    ),
    # 2. phone formats, but requisition IDs and dates must survive
    (
        "Call (416) 555-0199 or +1 647.555.0123 ext. 42 about R_1504711 on 2026-11-18.",
        "Call [PHONE] or [PHONE] about R_1504711 on 2026-11-18.",
        (),
    ),
    # 3. greeting name, while "Hi [CANDIDATE]," is left alone
    ("Hi Sam Rivera,\nThanks for applying.", "Hi [CANDIDATE],\nThanks for applying.", ()),
    # 4. greetings to teams or generic recipients are not names
    ("Dear Candidate,\nHello there!", "Dear Candidate,\nHello there!", ()),
    # 5. recruiter name in a multi-line sign-off
    (
        "Best regards,\nPriya Natarajan\nTalent Acquisition",
        "Best regards,\n[NAME]\nTalent Acquisition",
        (),
    ),
    # 6. company in the sign-off must be kept (OCR text is one line)
    (
        "We wish you well. Thank you, Sun Life Talent Acquisition",
        "We wish you well. Thank you, Sun Life Talent Acquisition",
        ("Sun Life",),
    ),
    # 7. company-only sign-off without team words, saved by `keep`
    ("Thanks, Globex Dynamics", "Thanks, Globex Dynamics", ("Globex Dynamics",)),
    # 8. labelled recruiter line and "my name is"
    (
        "Recruiter: Marco Bianchi. My name is Lena Fischer and I coordinate interviews.",
        "Recruiter: [NAME]. My name is [NAME] and I coordinate interviews.",
        (),
    ),
    # 9. candidate IDs go, requisition IDs stay
    (
        "Candidate ID: 00482913 for requisition JR2030447.",
        "Candidate ID: [CANDIDATE_ID] for requisition JR2030447.",
        (),
    ),
    # 10. tracking URLs and bare www links
    (
        "Start here: https://acme.example/apply?token=abc123&cid=99 or www.acme.example/jobs.",
        "Start here: [LINK] or [LINK]",
        (),
    ),
    # 11. existing placeholders are stable (synthetic emails already use them)
    ("Hi [CANDIDATE], open https://[LINK] now.", "Hi [CANDIDATE], open [LINK] now.", ()),
    # 12. "Thank you for ..." is a sentence, not a sign-off
    (
        "Thank you for your interest. Thank you So Much!",
        "Thank you for your interest. Thank you So Much!",
        (),
    ),
]


@pytest.mark.parametrize("text, expected, keep", CASES)
def test_redaction_cases(text, expected, keep):
    assert redact(text, keep=keep, my_names=[]) == expected


def test_my_names_are_replaced_case_insensitively():
    text = "Dear ALEX, we reviewed alex quinn's application. Alex Quinn, good luck."
    out = redact(text, my_names=["Alex Quinn", "Alex"])
    assert "alex" not in out.lower()
    assert out.count("[CANDIDATE]") == 3


def test_my_names_from_environment(monkeypatch):
    monkeypatch.setenv("INBOXSIGNAL_MY_NAMES", "Robin, Okafor")
    assert redact("Robin Okafor applied") == "[CANDIDATE] [CANDIDATE] applied"


def test_redaction_is_idempotent():
    text = "Hi Sam,\nCall 416-555-0199.\nBest regards,\nPriya Natarajan"
    once = redact(text, my_names=[])
    assert redact(once, my_names=[]) == once


def test_empty_text():
    assert redact("", my_names=[]) == ""
