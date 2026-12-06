"""Day 2 paraphrase pass, with a fake Claude client. All data is made up."""

import re

import pytest

from inboxsignal.data.dataset import Example
from inboxsignal.data.paraphrase import missing_facts, paraphrase
from inboxsignal.llm import Spend
from tests.fakes import FakeClient


def ex(i, company, source="synthetic", label="ASSESSMENT", req="JR1234"):
    return Example(
        id=f"syn_{i:04d}" if source == "synthetic" else f"real_{i}",
        source=source, company=company, company_key=company.lower().split()[0],
        role="Data Intern (JR1234)" if req else "Data Intern", requisition=req,
        sender_domain="example.com", received_at="2026-11-18T09:02:00-05:00",
        subject="Next step", body_text="Hi [CANDIDATE], please complete the test.",
        label=label,
    )  # fmt: skip


def faithful(kwargs):
    user = kwargs["messages"][0]["content"]
    company = re.search(r"^Company: (.*)$", user, re.M).group(1)
    role = re.search(r"^Role title: (.*)$", user, re.M).group(1)
    req = re.search(r"^Requisition ID: (.*)$", user, re.M).group(1)
    req = "" if req == "(none)" else req
    return {
        "subject": f"{company}: {role} assessment {req}",
        "body": f"Hello [CANDIDATE],\nPlease finish the {role} assessment for {company}.\n"
        "Best regards,\nMorgan Ellis",
    }


def test_rewrites_keep_facts_ids_and_redact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep the LLM cache inside tmp
    syn = [ex(1, "Globex"), ex(2, "Initech")]
    spend = Spend()
    out, stats = paraphrase(syn, [], FakeClient(faithful), per_email=2, spend=spend)
    assert stats.written == 4 and stats.skipped == 0
    assert sorted(e.id for e in out) == ["syn_0001_p1", "syn_0001_p2", "syn_0002_p1", "syn_0002_p2"]
    assert all(e.label == "ASSESSMENT" and e.source == "synthetic" for e in out)
    assert all("Morgan Ellis" not in e.body_text and "[NAME]" in e.body_text for e in out)
    assert spend.dollars > 0


def test_test_companies_are_never_sent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(faithful)
    syn = [ex(1, "Globex"), ex(2, "Acme Bank")]
    real = [ex(9, "Acme", source="real", label="REJECTED")]
    out, stats = paraphrase(syn, real, client)
    assert stats.skipped_test_company == 1
    sent = " ".join(c["messages"][0]["content"] for c in client.messages.calls)
    assert "Acme" not in sent
    assert [e.id for e in out] == ["syn_0001_p1"]


def test_real_emails_are_refused():
    with pytest.raises(ValueError, match="only synthetic"):
        paraphrase([ex(1, "Globex", source="real")], [], FakeClient(faithful))


def test_lost_facts_retry_then_skip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sloppy = FakeClient(lambda kw: {"subject": "Hi", "body": "Please do the test."})
    out, stats = paraphrase([ex(1, "Globex")], [], sloppy)
    assert out == [] and stats.skipped == 1 and stats.retried == 1
    assert len(sloppy.messages.calls) == 2
    assert "dropped" in sloppy.messages.calls[1]["messages"][0]["content"]


def test_missing_facts_lists_each_fact():
    e = ex(1, "Globex")
    assert missing_facts(e, "Globex Data Intern JR1234", "Hi [CANDIDATE]") == []
    lost = missing_facts(e, "Hello", "Hi there")
    assert len(lost) == 4
