"""Day 1: both loaders produce the same JSON shape. All emails here are made up."""

import json
from email.message import EmailMessage

import pytest

from inboxsignal.ingest import eml_loader, graph_client
from inboxsignal.ingest.schema import REQUIRED_FIELDS, html_to_text, save, validate

GRAPH_MSG = {
    "id": "AAMkADExample==",
    "receivedDateTime": "2026-11-03T14:22:05Z",
    "from": {"emailAddress": {"name": "Acme Recruiting", "address": "Careers@Acme.example"}},
    "subject": "Thank you for applying to Acme",
    "body": {"contentType": "text", "content": "Hi Sam,\r\n\r\n\r\nWe received your application."},
}


def make_eml(tmp_path, name="a.eml", html=False, date="Tue, 03 Nov 2026 09:00:00 -0500"):
    msg = EmailMessage()
    msg["From"] = "Globex Talent <no-reply@globex.example>"
    msg["To"] = "sam@student.example"
    msg["Subject"] = "Online assessment: Software Intern"
    msg["Message-ID"] = f"<{name}@globex.example>"
    if date:
        msg["Date"] = date
    if html:
        msg.set_content(
            "<html><style>p{}</style><body><p>Please complete the "
            "<b>assessment</b>.</p><p>Thanks</p></body></html>",
            subtype="html",
        )
    else:
        msg.set_content("Please complete the assessment within 7 days.")
    path = tmp_path / name
    path.write_bytes(bytes(msg))
    return path


def test_graph_message_has_required_shape():
    record = graph_client.to_raw_email(GRAPH_MSG).to_dict()
    assert tuple(record) == REQUIRED_FIELDS
    assert validate(record) == []
    assert record["source"] == "graph"
    assert record["from_address"] == "careers@acme.example"
    assert record["received_at"] == "2026-11-03T14:22:05+00:00"
    assert record["body_text"] == "Hi Sam,\n\nWe received your application."


def test_graph_html_body_is_converted_to_text():
    msg = {**GRAPH_MSG, "body": {"contentType": "html", "content": "<p>Hello</p><p>World</p>"}}
    assert graph_client.to_raw_email(msg).body_text == "Hello\n\nWorld"


def test_graph_message_with_missing_sender():
    msg = {**GRAPH_MSG, "from": None}
    record = graph_client.to_raw_email(msg).to_dict()
    assert validate(record) == []
    assert record["from_address"] == ""


def test_eml_plain_has_required_shape(tmp_path):
    record = eml_loader.load_eml(make_eml(tmp_path)).to_dict()
    assert tuple(record) == REQUIRED_FIELDS
    assert validate(record) == []
    assert record["source"] == "eml"
    assert record["from_name"] == "Globex Talent"
    assert record["received_at"] == "2026-11-03T09:00:00-05:00"
    assert "assessment" in record["body_text"]


def test_eml_html_only_body(tmp_path):
    record = eml_loader.load_eml(make_eml(tmp_path, html=True)).to_dict()
    assert record["body_text"] == "Please complete the assessment.\n\nThanks"


def test_eml_without_date_still_valid(tmp_path):
    record = eml_loader.load_eml(make_eml(tmp_path, date=None)).to_dict()
    assert validate(record) == []


def test_both_loaders_produce_identical_keys(tmp_path):
    g = graph_client.to_raw_email(GRAPH_MSG).to_dict()
    e = eml_loader.load_eml(make_eml(tmp_path)).to_dict()
    assert list(g) == list(e)


def test_ids_are_stable_and_distinct(tmp_path):
    a = eml_loader.load_eml(make_eml(tmp_path, "a.eml")).id
    assert a == eml_loader.load_eml(make_eml(tmp_path, "a.eml")).id
    assert a != eml_loader.load_eml(make_eml(tmp_path, "b.eml")).id


def test_load_dir_reads_all(tmp_path):
    make_eml(tmp_path, "a.eml")
    (tmp_path / "sub").mkdir()
    make_eml(tmp_path / "sub", "b.eml")
    assert len(list(eml_loader.load_dir(tmp_path))) == 2


def test_save_round_trips(tmp_path):
    email = graph_client.to_raw_email(GRAPH_MSG)
    path = save(email, tmp_path / "raw")
    assert json.loads(path.read_text()) == email.to_dict()


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"source": "gmail"}, "source"),
        ({"received_at": "yesterday"}, "ISO"),
        ({"received_at": "2026-11-03T14:22:05"}, "timezone"),
        ({"id": ""}, "id is empty"),
        ({"subject": None}, "subject must be a string"),
        ({"extra": "x"}, "unexpected"),
    ],
)
def test_validate_rejects_bad_records(change, problem):
    record = {**graph_client.to_raw_email(GRAPH_MSG).to_dict(), **change}
    assert any(problem in p for p in validate(record))


def test_html_to_text_skips_scripts():
    assert html_to_text("<script>x()</script><div>Hi</div>") == "Hi"
