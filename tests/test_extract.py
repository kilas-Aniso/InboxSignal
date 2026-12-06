"""Day 7-8: rule-based extraction and how extraction is scored (made-up emails)."""

from inboxsignal.data.dataset import Example
from inboxsignal.eval.extraction import gold_fields, same_company, score
from inboxsignal.extract.rules import extract_rules, find_requisition, find_role
from inboxsignal.extract.schema import Extraction

KNOWN = ["Globex Bank", "Initech", "Umbrella (Hooli)"]


def test_requisition_formats():
    assert find_requisition("the Data Intern role (R-6671).") == "R-6671"
    assert find_requisition("Requisition: R_1512131") == "R_1512131"
    assert find_requisition("Job ID 200067926 is closed") == "200067926"
    assert find_requisition("Status for JR168222 - Analyst") == "JR168222"
    assert find_requisition("Summer (2027) internship") is None  # a year is not an ID
    assert find_requisition("Thanks for applying!") is None


def test_role_from_subject_and_body():
    assert find_role("Next step: online assessment for Data Analyst Intern", "") == (
        "Data Analyst Intern"
    )
    assert find_role("Hello", "we received your application for the ML Intern role (R-1).") == (
        "ML Intern"
    )
    assert find_role("Application status: Solutions Co-op", "") == "Solutions Co-op"
    assert find_role("Thank you for applying to Initech", "", KNOWN) is None  # company, not role


def test_full_extraction():
    ext = extract_rules(
        "Interview for Backend Intern",
        "We'd like to invite you to an interview on Tuesday, December 8 at 2:00 PM ET.\n"
        "Please complete the form by December 1, 2026. Globex Bank Talent Team",
        "globexbank.myworkday.com",
        KNOWN,
    )
    assert ext.company == "Globex Bank"
    assert ext.role == "Backend Intern"
    assert ext.deadline == "December 1, 2026"
    assert ext.interview_time == "Tuesday, December 8 at 2:00 PM ET"


def test_company_from_domain_when_unknown():
    ext = extract_rules("Update", "We will not move forward.", "careers.acmecorp.com", KNOWN)
    assert ext.company == "careers"  # first non-ATS label; scored as wrong for "Acme Corp"
    assert not same_company(ext.company, "Acme Corp")


def test_merge_keeps_own_fields():
    a = Extraction(company="Initech", role=None)
    b = Extraction(company="Other", role="Intern", requisition="R-1")
    m = a.merged_with(b)
    assert (m.company, m.role, m.requisition) == ("Initech", "Intern", "R-1")


def _ex(subject, body, company="Initech", role="Data Intern (Req R-12345)", req="R-12345"):
    return Example(
        id="syn_1", source="synthetic", company=company, company_key="initech", role=role,
        requisition=req, sender_domain="initech.com", received_at="", subject=subject,
        body_text=body, label="RECEIVED",
    )  # fmt: skip


def test_gold_only_counts_fields_written_in_the_email():
    g = gold_fields(_ex("Thanks", "We got your application."))
    assert g == {"company": "Initech", "role": None, "requisition": None}
    g = gold_fields(_ex("Thanks", "Your application for Data Intern (R-12345) is in."))
    assert g["role"] == "Data Intern" and g["requisition"] == "R-12345"


def test_score_counts_false_fills_and_aliases():
    examples = [_ex("a", "Data Intern R-12345"), _ex("b", "nothing", company="Umbrella (Hooli)")]
    preds = [Extraction(company="initech", role="data intern", requisition="R-12345"),
             Extraction(company="Hooli", requisition="R-999")]  # fmt: skip
    r = score(examples, preds)
    assert r["company_accuracy"] == 1.0
    assert r["role_accuracy"] == 1.0 and r["requisition_accuracy"] == 1.0
    assert r["requisition_false_fill"] == 1.0
