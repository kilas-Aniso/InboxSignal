"""Day 3 labeling tools, with a fake Claude client and made-up emails."""

import csv

import pytest

from inboxsignal.data.dataset import load_csv
from inboxsignal.data.tracker import TrackerRow
from inboxsignal.label import review as rv
from inboxsignal.label.prelabel import prelabel, system_prompt
from tests.fakes import FakeClient

TRACKER = [
    TrackerRow(1, "Globex Bank", "Data Intern (R_111)", "S27", "Toronto", "2026-10-01", "Applied"),
    TrackerRow(2, "Globex", "ML Intern (R_222)", "S27", "Toronto", "2026-10-02", "Applied"),
    TrackerRow(3, "Initech", "SWE Co-op", "W27", "Ottawa", "2026-10-03", "Applied"),
]

RAW = {
    "id": "eml-abc",
    "source": "eml",
    "received_at": "2026-11-20T14:00:00+00:00",
    "from_name": "Globex Careers",
    "from_address": "no-reply@globex.example",
    "subject": "Your Globex application",
    "body_text": "Hi Sam,\nPlease complete the HackerRank test for R_222.\n"
    "Best regards,\nJordan Blake\nCall 416-555-0101",
}


def suggest(kwargs):
    return {
        "label": "ASSESSMENT", "reason": "asks for a coding test",
        "company": "Globex", "role": "ML Intern", "requisition": "R_222",
    }  # fmt: skip


def test_prelabel_redacts_before_sending(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(suggest)
    rows = prelabel([RAW], client, keep=["Globex"])
    sent = client.messages.calls[0]["messages"][0]["content"]
    for secret in ("Sam", "Jordan Blake", "416-555-0101", "no-reply@"):
        assert secret not in sent
    assert "Globex" in sent and "R_222" in sent
    assert "Hard cases" in client.messages.calls[0]["system"]  # the labeling guide
    row = rows[0]
    assert row["id"] == "real_eml-abc" and row["origin"] == "new"
    assert row["suggested_label"] == "ASSESSMENT" and row["sender_domain"] == "globex.example"


def test_guide_has_every_label():
    text = system_prompt()
    for label in ("REJECTED", "INTERVIEW", "ASSESSMENT", "RECEIVED", "OTHER"):
        assert f"`{label}`" in text


def new_row(**over):
    row = {
        "id": "real_eml-abc", "origin": "new", "received_at": RAW["received_at"],
        "sender_domain": "globex.example", "subject": "s", "body": "b",
        "suggested_label": "ASSESSMENT", "suggested_reason": "r",
        "suggested_company": "Globex", "suggested_role": "ML Intern",
        "suggested_requisition": "R_222",
    }  # fmt: skip
    row.update(over)
    return row


def scripted(*answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_candidates_put_requisition_match_first_and_group_company():
    cands = rv.tracker_candidates(new_row(), TRACKER)
    assert [t.row_id for t in cands] == [2, 1]  # R_222 first, then Globex Bank (same group)


def test_review_accepts_defaults():
    rows = [new_row()]
    saves = []
    n = rv.review(
        rows, TRACKER, save=saves.append, ask=scripted("", "", "", "", ""), show=lambda s: None
    )
    assert n == 1 and len(saves) == 1
    r = rows[0]
    assert (r["label"], r["company"], r["requisition"], r["tracker_row"]) == (
        "ASSESSMENT", "Globex", "R_222", "2",
    )  # fmt: skip
    assert r["reviewed"] == "yes"


def test_review_override_and_no_tracker_row():
    rows = [new_row()]
    ask = scripted("2", "Initech", "-", "", "0")
    rv.review(rows, TRACKER, save=lambda r: None, ask=ask, show=lambda s: None)
    r = rows[0]
    assert r["label"] == "INTERVIEW" and r["company"] == "Initech"
    assert r["role"] == "" and r["requisition"] == "R_222" and r["tracker_row"] == ""


def test_review_skip_quit_and_resume():
    rows = [new_row(id="a"), new_row(id="b")]
    rv.review(rows, TRACKER, save=lambda r: None, ask=scripted("s", "q"), show=lambda s: None)
    assert all(r.get("reviewed") != "yes" for r in rows)


def test_csv_round_trip_and_merge_keeps_existing(tmp_path):
    path = tmp_path / "review.csv"
    rows = [new_row(label="REJECTED", reviewed="yes")]
    rv.write_rows(rows, path)
    merged = rv.merge(rv.read_rows(path), [new_row(), new_row(id="other")])
    assert [r["id"] for r in merged] == ["real_eml-abc", "other"]
    assert merged[0]["label"] == "REJECTED"


def test_export_feeds_the_dataset_loader(tmp_path):
    rows = [
        new_row(label="INTERVIEW", company="Globex", role="ML Intern", requisition="R_222",
                tracker_row="2", reviewed="yes"),
        new_row(id="real_v0", origin="v0", label="REJECTED", company="Initech", role="",
                requisition="", tracker_row="3", reviewed="yes"),
        new_row(id="real_todo"),
    ]  # fmt: skip
    real_csv, gold_csv = tmp_path / "new.csv", tmp_path / "gold.csv"
    assert rv.export(rows, real_csv, gold_csv) == (1, 2)
    [e] = load_csv(real_csv, "real")
    assert e.label == "INTERVIEW" and e.company_key == "globex"
    assert e.received_at == "2026-11-20T09:00:00-05:00"
    gold = list(csv.DictReader(gold_csv.open()))
    assert [(g["id"], g["tracker_row"]) for g in gold] == [("real_eml-abc", "2"), ("real_v0", "3")]


def test_export_requires_company(tmp_path):
    rows = [new_row(label="OTHER", company="", reviewed="yes")]
    with pytest.raises(ValueError, match="company"):
        rv.export(rows, tmp_path / "a.csv", tmp_path / "b.csv")


def test_label_quality_counts_only_claude_suggestions():
    rows = [
        new_row(id="1", label="ASSESSMENT", reviewed="yes"),
        new_row(id="2", label="INTERVIEW", reviewed="yes"),
        new_row(id="3", origin="v0", label="REJECTED", suggested_label="REJECTED", reviewed="yes"),
    ]
    report = rv.label_quality(rows)
    assert "Emails reviewed: 2" in report and "(50%)" in report
    assert "| Online Assessment | Interview | 1 |" in report
