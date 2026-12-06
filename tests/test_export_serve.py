"""Days 11-12: ONNX export of a tiny model, the ONNX classifier, and the API."""

import json

import numpy as np
import pytest

from inboxsignal.labels import LABELS

torch = pytest.importorskip("torch")
pytest.importorskip("onnxscript")

from tests.test_finetune import TEXTS, tiny_model_and_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from inboxsignal.export.onnx_export import export_onnx, quantize

    src = tmp_path_factory.mktemp("model")
    out = tmp_path_factory.mktemp("serve")
    torch.manual_seed(0)
    model, tok = tiny_model_and_tokenizer()
    model.save_pretrained(src)
    tok.save_pretrained(src)
    quantize(export_onnx(src, out))
    return src, out, model, tok


def test_onnx_matches_pytorch(exported):
    from inboxsignal.serve.onnx_model import OnnxClassifier

    _, out, model, tok = exported
    texts = list(TEXTS.values())
    clf = OnnxClassifier(out, quantized=False)
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        expected = torch.softmax(model.eval()(**enc).logits, -1).numpy()
    np.testing.assert_allclose(clf.predict_proba(texts), expected, atol=1e-4)
    assert json.loads((out / "labels.json").read_text()) == list(LABELS)


def test_quantized_model_loads_and_predicts(exported):
    from inboxsignal.serve.onnx_model import OnnxClassifier

    clf = OnnxClassifier(exported[1], quantized=True)
    assert clf.model_file == "model.int8.onnx"
    label, conf, scores = clf.predict(["please book an interview time"])[0]
    assert label in LABELS and 0 < conf <= 1 and abs(sum(scores.values()) - 1) < 1e-5


@pytest.fixture
def client(exported, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from inboxsignal.serve import app as app_mod

    tracker = tmp_path / "t.csv"
    tracker.write_text("company,role,term,location,date_applied,status\n"
                       "Initech,Backend Developer Co-op,W27,TO,2026-10-01,Applied\n")  # fmt: skip
    monkeypatch.setenv("INBOXSIGNAL_MODEL_DIR", str(exported[1]))
    monkeypatch.setenv("INBOXSIGNAL_TRACKER_CSV", str(tracker))
    app_mod.classifier.cache_clear()
    app_mod.tracker.cache_clear()
    yield TestClient(app_mod.app)
    app_mod.classifier.cache_clear()
    app_mod.tracker.cache_clear()


def test_api(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/classify", json={"subject": "Interview", "body": "book a time"})
    assert r.status_code == 200 and r.json()["label"] in LABELS
    body = {"subject": "Interview for Backend Developer Co-op", "body": "Initech",
            "sender_domain": "initech.com"}  # fmt: skip
    r = client.post("/process", json=body)
    assert r.status_code == 200 and r.json()["row"]["row_id"] == 1
    assert client.post("/classify", json={"subject": "x", "body": ""}).status_code == 422
    r = client.post("/extract", json={"subject": "Interview for Backend Developer Co-op",
                                      "body": "See you, Initech"})  # fmt: skip
    assert r.json()["company"] == "Initech" and r.json()["role"] == "Backend Developer Co-op"
    assert client.get("/version").json()["model_file"] == "model.int8.onnx"
