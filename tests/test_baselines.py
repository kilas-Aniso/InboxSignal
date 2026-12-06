"""Day 4 baselines. Made-up emails."""

import json

import pytest

from inboxsignal.baselines import run
from inboxsignal.baselines.keywords import keyword_label
from inboxsignal.baselines.majority import Majority
from inboxsignal.baselines.tfidf import TfidfLogReg
from inboxsignal.baselines.zero_shot import HYPOTHESES, ZeroShotNLI
from inboxsignal.data.dataset import Example, write_jsonl
from inboxsignal.labels import LABELS

TEXTS = {
    "REJECTED": "Unfortunately we have decided to move forward with other candidates.",
    "INTERVIEW": "We would like to schedule a call. Please share your availability.",
    "ASSESSMENT": "Please complete the HackerRank coding challenge within 5 days.",
    "RECEIVED": "Thank you for applying. We have received your application.",
    "OTHER": "Join our talent community newsletter for upcoming events.",
}


def ex(i, label, company="Globex", text=None):
    return Example(
        id=f"syn_{i:04d}", source="synthetic", company=company, company_key=company.lower(),
        role="Intern", requisition="", sender_domain="example.com",
        received_at="2026-11-18T09:02:00-05:00", subject="Update",
        body_text=text or TEXTS[label], label=label,
    )  # fmt: skip


@pytest.mark.parametrize(
    "text, label",
    [
        (TEXTS["REJECTED"], "REJECTED"),
        ("Thank you for interviewing with us. Unfortunately we will not be moving forward.",
         "REJECTED"),
        (TEXTS["ASSESSMENT"], "ASSESSMENT"),
        (TEXTS["INTERVIEW"], "INTERVIEW"),
        (TEXTS["RECEIVED"], "RECEIVED"),
        (TEXTS["OTHER"], "OTHER"),
    ],
)  # fmt: skip
def test_keyword_rules(text, label):
    assert keyword_label(text) == label


def test_majority_breaks_ties_by_label_order():
    train = [ex(1, "OTHER"), ex(2, "OTHER"), ex(3, "REJECTED"), ex(4, "REJECTED")]
    assert Majority().fit(train).predict([ex(9, "INTERVIEW")]) == ["REJECTED"]


def test_tfidf_learns_simple_signal():
    train = [ex(i * 5 + j, lbl) for i in range(4) for j, lbl in enumerate(TEXTS)]
    clf = TfidfLogReg().fit(train)
    assert clf.predict([ex(99, lbl) for lbl in TEXTS]) == list(TEXTS)


def test_zero_shot_picks_highest_entailment(monkeypatch):
    clf = ZeroShotNLI()
    fake = {"e1": [0.1, 0.9, 0.2, 0.1, 0.0], "e2": [0.0, 0.1, 0.1, 0.1, 0.8]}
    monkeypatch.setattr(clf, "scores", lambda exs: [fake[e.body_text] for e in exs])
    assert clf.predict([ex(1, "OTHER", text="e1"), ex(2, "OTHER", text="e2")]) == [
        "INTERVIEW",
        "OTHER",
    ]


def test_zero_shot_has_one_hypothesis_per_label():
    assert list(HYPOTHESES) == list(LABELS)
    assert all(h.startswith("This email") for h in HYPOTHESES.values())


def test_run_writes_report_json_figures_and_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    train = [ex(i * 5 + j, lbl, company=f"Co{i}") for i in range(4) for j, lbl in enumerate(TEXTS)]
    val = [ex(100 + j, lbl, company="Val Co") for j, lbl in enumerate(TEXTS)]
    write_jsonl(train, tmp_path / "splits" / "train.jsonl")
    write_jsonl(val, tmp_path / "splits" / "val.jsonl")
    run.main(["--splits", str(tmp_path / "splits"), "--reports", str(tmp_path / "reports")])
    report = (tmp_path / "reports" / "baselines.md").read_text()
    assert "| Keyword rules | 1.000 |" in report
    assert "not run yet" in report
    results = json.loads((tmp_path / "reports" / "baselines_val.json").read_text())
    assert set(results) == {"majority", "keywords", "tfidf_logreg"}
    assert (tmp_path / "reports" / "figures" / "keywords_val.png").exists()

    import mlflow

    runs = mlflow.search_runs(experiment_names=["inboxsignal-baselines"])
    assert len(runs) == 3


def test_run_refuses_test_split():
    with pytest.raises(SystemExit):
        run.main(["--split", "test"])
