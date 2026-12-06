"""Split rules from PLAN.md section 2. All companies and emails here are made up."""

import csv
import json

import pytest

from inboxsignal.data.dataset import load_v0, read_jsonl
from inboxsignal.data.split import check_split, dataset_report, file_hash, make_split, write_split
from inboxsignal.labels import LABELS

FIELDS = [
    "id", "source", "company", "role", "requisition", "sender", "sender_domain",
    "received_local", "subject", "body", "label", "template_parts",
]  # fmt: skip
SYN_COMPANIES = [f"Synthco {chr(65 + i)}" for i in range(20)] + [
    "Acme Bank",
    "Globex",
    "Umbrella (Initech)",  # parent/alias of the real-test company "Initech"
]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def row(i, source, company, label):
    return {
        "id": f"{source[:3]}_{i:04d}", "source": source, "company": company,
        "role": "Software Intern", "requisition": f"R_{i}", "sender": "",
        "sender_domain": "Example.COM", "received_local": "2026-11-18 09:02",
        "subject": "Your application", "body": f"Hi [CANDIDATE],\n\n\n{label} email {i}",
        "label": label.lower(), "template_parts": "",
    }  # fmt: skip


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "inboxsignal_v0"
    syn = []
    i = 0
    for company in SYN_COMPANIES:
        for label in LABELS:
            syn.append(row(i, "synthetic", company, label))
            i += 1
    real = [
        row(900, "real", "Acme", "REJECTED"),  # same company as synthetic "Acme Bank"
        row(901, "real", "Globex (via recruiting partner)", "INTERVIEW"),
        row(902, "real", "Initech", "REJECTED"),
    ]
    write_csv(root / "data/synthetic/emails_synthetic.csv", syn)
    write_csv(root / "data/real/emails_real.csv", real)
    return root


def test_loader_normalizes_fields(dataset):
    synthetic, real = load_v0(dataset)
    assert len(synthetic) == len(SYN_COMPANIES) * len(LABELS)
    assert len(real) == 3
    e = real[0]
    assert e.label == "REJECTED"
    assert e.company_key == "acme"
    assert e.sender_domain == "example.com"
    assert e.received_at == "2026-11-18T09:02:00-05:00"
    assert e.body_text == "Hi [CANDIDATE],\n\nREJECTED email 900"


def test_loader_rejects_unknown_label(dataset):
    path = dataset / "data/real/emails_real.csv"
    write_csv(path, [row(1, "real", "Initech", "OFFER")])
    with pytest.raises(ValueError, match="unknown label"):
        load_v0(dataset)


def test_loader_rejects_wrong_source(dataset):
    path = dataset / "data/real/emails_real.csv"
    write_csv(path, [row(1, "synthetic", "Initech", "REJECTED")])
    with pytest.raises(ValueError, match="source"):
        load_v0(dataset)


def test_split_follows_every_rule(dataset):
    result = make_split(*load_v0(dataset))
    assert check_split(result.as_dict()) == []
    assert {e.source for e in result.test} == {"real"}
    assert {e.source for e in result.train + result.val} == {"synthetic"}


def test_test_companies_are_dropped_from_synthetic(dataset):
    result = make_split(*load_v0(dataset))
    train_val_keys = {e.company_key for e in result.train + result.val}
    assert "acme" not in train_val_keys
    assert "globex" not in train_val_keys
    assert "umbrella" not in train_val_keys  # linked to real "Initech" via its alias
    assert {e.company_key for e in result.dropped} == {"acme", "globex", "umbrella"}
    assert len(result.dropped) == 3 * len(LABELS)


def test_val_is_grouped_and_covers_every_label(dataset):
    result = make_split(*load_v0(dataset))
    assert not {e.company_key for e in result.train} & {e.company_key for e in result.val}
    assert {e.label for e in result.val} == set(LABELS)
    assert 0.1 < len(result.val) / (len(result.train) + len(result.val)) < 0.3


def test_split_is_deterministic(dataset):
    synthetic, real = load_v0(dataset)
    a = make_split(synthetic, real, seed=7)
    b = make_split(list(reversed(synthetic)), real, seed=7)
    assert [e.id for e in a.val] == [e.id for e in b.val]


def test_check_split_catches_leaks(dataset):
    synthetic, real = load_v0(dataset)
    leaked = next(e for e in synthetic if e.company_key == "acme")
    problems = check_split({"train": [leaked], "val": [], "test": real})
    assert any("acme" in p for p in problems)
    alias = next(e for e in synthetic if e.company_key == "umbrella")
    assert any("initech" in p for p in check_split({"train": [alias], "test": real}))
    assert any("non-real" in p for p in check_split({"test": [leaked]}))
    assert any("non-synthetic" in p for p in check_split({"train": real[:1]}))


def test_write_and_report(dataset, tmp_path):
    result = make_split(*load_v0(dataset))
    paths = write_split(result, tmp_path / "splits")
    assert [e.id for e in read_jsonl(paths["test"])] == [e.id for e in result.test]
    first = json.loads(paths["train"].read_text().splitlines()[0])
    assert first["source"] == "synthetic"
    report = dataset_report(result, "inboxsignal_v0", file_hash(paths["test"]))
    assert "Synthco" not in report and "Acme" not in report  # counts only, no names
    assert "| **Total** | **" in report
    assert "fewer than 5" in report
