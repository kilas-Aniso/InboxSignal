"""Days 9-10: matcher, status rules, the pipeline and the approve-before-write loop."""

import csv

import pytest

from inboxsignal.data.tracker import TrackerRow
from inboxsignal.extract.schema import Extraction
from inboxsignal.ingest.schema import RawEmail
from inboxsignal.sync import cli as sync_cli
from inboxsignal.sync.matcher import Match, evaluate_matches, match, pick_threshold
from inboxsignal.sync.pipeline import process
from inboxsignal.sync.sheets import CsvTracker
from inboxsignal.sync.status import propose

ROWS = [
    TrackerRow(1, "Initech", "Data Intern (Req R-12345)", "W27", "TO", "2026-10-01", "Applied"),
    TrackerRow(2, "Initech", "Backend Developer Co-op", "W27", "TO", "2026-10-02", "Applied"),
    TrackerRow(3, "Globex Bank", "ML Intern", "S27", "Remote", "2026-10-03", "Offer"),
    TrackerRow(4, "Umbrella (Hooli)", "QA Co-op", "S27", "Remote", "2026-10-04", "Recruiter Interview"),  # noqa: E501
]  # fmt: skip


def test_requisition_wins():
    m = match(Extraction(company="Wrong Co", requisition="r-12345"), ROWS)
    assert (m.row_id, m.method, m.score) == (1, "requisition", 100.0)


def test_company_and_role():
    m = match(Extraction(company="initech", role="Backend Developer Co-op"), ROWS)
    assert m.row_id == 2 and m.score >= 90


def test_alias_company_only():
    m = match(Extraction(company="Hooli"), ROWS)
    assert (m.row_id, m.method) == (4, "company-only") and m.score == 85.0


def test_several_rows_and_no_role_is_not_a_match():
    m = match(Extraction(company="Initech"), ROWS)
    assert m.accepted(50) is None


def test_unknown_company():
    assert match(Extraction(company="Nobody Inc", role="Intern"), ROWS).row_id is None


def test_threshold_and_scoring():
    ms = [Match(1, 90, "x"), Match(2, 60, "x"), Match(None, 0, "none")]
    gold = [1, 3, None]
    t = pick_threshold(ms, gold)
    assert 60 < t <= 61
    r = evaluate_matches(ms, gold, t)
    assert (r["correct"], r["wrong"], r["no_match"]) == (2, 0, 1)


@pytest.mark.parametrize(
    ("current", "label", "new"),
    [
        ("Applied", "INTERVIEW", "Interview"),
        ("Applied", "ASSESSMENT", "Assessment"),
        ("Applied", "REJECTED", "Rejected"),
        ("Recruiter Interview", "REJECTED", "Rejected"),
        ("Recruiter Interview", "ASSESSMENT", None),  # no downgrade
        ("Final Interview", "INTERVIEW", None),
        ("Applied", "RECEIVED", None),
        ("", "RECEIVED", "Applied"),
        ("Offer", "REJECTED", None),  # Offer rows are never touched
        ("Rejected", "INTERVIEW", None),
        ("Applied", "OTHER", None),
    ],
)
def test_status_rules(current, label, new):
    assert propose(current, label).new_status == new


def fixed(label, conf=0.95):
    return lambda text: (label, conf)


def test_pipeline_proposes():
    r = process("Interview for Backend Developer Co-op", "Hi Jane Doe, let's talk. Initech",
                "initech.com", fixed("INTERVIEW"), ROWS, threshold=80)  # fmt: skip
    assert r.row.row_id == 2 and r.new_status == "Interview"


def test_pipeline_low_confidence_and_offer():
    r = process("Interview for Backend Developer Co-op", "Initech", "initech.com",
                fixed("INTERVIEW", 0.4), ROWS, threshold=80)  # fmt: skip
    assert r.new_status is None and "confidence" in r.reason
    r = process("Update on ML Intern", "Not moving forward. Globex Bank", "globex.com",
                fixed("REJECTED"), ROWS, threshold=80)  # fmt: skip
    assert r.row.row_id == 3 and r.new_status is None


@pytest.fixture
def tracker_csv(tmp_path):
    path = tmp_path / "tracker.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["company", "role", "term", "location", "date_applied", "status"])
        for r in ROWS:
            w.writerow([r.company, r.role, r.term, r.location, r.date_applied, r.status])
    return path


def email(subject, body, when="2026-11-20T10:00:00+00:00"):
    return RawEmail(id="x", source="eml", received_at=when, from_name="", subject=subject,
                    from_address="jobs@initech.com", body_text=body)  # fmt: skip


def test_sync_writes_only_when_approved(tracker_csv, monkeypatch):
    monkeypatch.setattr("inboxsignal.sync.pipeline.load_threshold", lambda: 80)
    backend = CsvTracker(tracker_csv)
    emails = [email("Interview for Backend Developer Co-op", "Initech")]
    out = sync_cli.run(emails, backend, fixed("INTERVIEW"), dry_run=False,
                       ask=lambda q: "n", show=lambda s: None)  # fmt: skip
    assert out["skipped"] == 1 and backend.rows()[1].status == "Applied"
    out = sync_cli.run(emails, backend, fixed("INTERVIEW"), dry_run=False,
                       ask=lambda q: "y", show=lambda s: None)  # fmt: skip
    assert out["applied"] == 1 and backend.rows()[1].status == "Interview"
    with tracker_csv.open() as f:
        assert "InboxSignal: Interview email (2026-11-20)" in list(csv.DictReader(f))[1]["notes"]


def test_dry_run_never_asks_or_writes(tracker_csv):
    backend = CsvTracker(tracker_csv)

    def no_ask(q):
        raise AssertionError("dry run must not ask")

    emails = [email("Interview for Backend Developer Co-op", "Initech")]
    out = sync_cli.run(emails, backend, fixed("INTERVIEW"), dry_run=True,
                       ask=no_ask, show=lambda s: None)  # fmt: skip
    assert out["applied"] == 0 and backend.rows()[1].status == "Applied"
