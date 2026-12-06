import pytest

from inboxsignal.eval.metrics import evaluate, per_label_table, plot_confusion


def test_perfect_predictions():
    y = ["REJECTED", "INTERVIEW", "OTHER"]
    r = evaluate(y, y)
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0
    assert r["labels_in_macro"] == ["REJECTED", "INTERVIEW", "OTHER"]


def test_known_values():
    y_true = ["REJECTED", "REJECTED", "INTERVIEW", "INTERVIEW"]
    y_pred = ["REJECTED", "INTERVIEW", "INTERVIEW", "INTERVIEW"]
    r = evaluate(y_true, y_pred)
    assert r["accuracy"] == 0.75
    rej, inter = r["per_label"]["REJECTED"], r["per_label"]["INTERVIEW"]
    assert (rej["precision"], rej["recall"]) == (1.0, 0.5)
    assert inter["precision"] == pytest.approx(2 / 3) and inter["recall"] == 1.0
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert r["confusion"][0][:2] == [1, 1] and r["confusion"][1][:2] == [0, 2]


def test_absent_labels_do_not_count_in_macro():
    r = evaluate(["REJECTED"] * 3, ["REJECTED", "REJECTED", "OTHER"])
    assert r["labels_in_macro"] == ["REJECTED"]
    assert r["macro_f1"] == pytest.approx(0.8)
    assert r["per_label"]["OTHER"]["support"] == 0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluate([], [])
    with pytest.raises(ValueError, match="unknown"):
        evaluate(["OFFER"], ["OTHER"])


def test_plot_and_table(tmp_path):
    r = evaluate(["REJECTED", "OTHER"], ["REJECTED", "REJECTED"])
    path = plot_confusion(r, tmp_path / "cm.png", "test")
    assert path.stat().st_size > 1000
    assert "| Online Assessment | 0.000 | 0.000 | 0.000 | 0 |" in per_label_table(r)
