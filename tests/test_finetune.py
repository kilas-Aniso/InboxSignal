"""Day 5 training loop, on a tiny DistilBERT built in memory (no download, seconds)."""

import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from inboxsignal.data.dataset import Example  # noqa: E402
from inboxsignal.labels import LABELS  # noqa: E402
from inboxsignal.train import finetune as ft  # noqa: E402

TEXTS = {
    "REJECTED": "we will not move forward with your application",
    "INTERVIEW": "please book an interview time with our recruiter",
    "ASSESSMENT": "complete the online coding assessment this week",
    "RECEIVED": "thank you for applying we received your application",
    "OTHER": "join our talent community newsletter and events",
}


def ex(i, label):
    return Example(
        id=f"syn_{i:04d}", source="synthetic", company=f"Co{i}", company_key=f"co{i}",
        role="Intern", requisition="", sender_domain="example.com",
        received_at="2026-11-18T09:02:00-05:00", subject=label.lower(),
        body_text=TEXTS[label], label=label,
    )  # fmt: skip


def tiny_model_and_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    words = sorted({w for t in TEXTS.values() for w in t.split()} | {lbl.lower() for lbl in LABELS})
    vocab = {"[PAD]": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")
    config = DistilBertConfig(
        vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
        max_position_embeddings=64, num_labels=len(LABELS),
        id2label=ft.ID2LABEL, label2id=ft.LABEL2ID, pad_token_id=0,
    )  # fmt: skip
    return DistilBertForSequenceClassification(config), tokenizer


@pytest.fixture
def data():
    train = [ex(i * 5 + j, lbl) for i in range(6) for j, lbl in enumerate(LABELS)]
    val = [ex(100 + j, lbl) for j, lbl in enumerate(LABELS)]
    return train, val


def cfg(tmp_path, **over):
    base = dict(
        epochs=3, lr=5e-3, batch_size=8, max_length=32, patience=5,
        out_dir=str(tmp_path / "model"), warmup_ratio=0.0,
    )  # fmt: skip
    base.update(over)
    return ft.TrainConfig(**base)


def test_class_weights_balance_counts():
    train = [ex(1, "REJECTED")] * 3 + [ex(2, "OTHER")]
    w = ft.class_weights(train)
    assert w[LABELS.index("REJECTED")] == pytest.approx(4 / (5 * 3))
    assert w[LABELS.index("OTHER")] == pytest.approx(4 / 5)
    assert w[LABELS.index("INTERVIEW")] == 0.0


def test_linear_schedule_warms_up_then_decays():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = ft.linear_schedule(opt, warmup_steps=2, total_steps=10)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.5) and lrs[1] == pytest.approx(1.0)
    assert lrs[2] == pytest.approx(1.0) and lrs[-1] == pytest.approx(0.125)


def test_training_learns_saves_and_predicts(tmp_path, data):
    train, val = data
    model, tok = tiny_model_and_tokenizer()
    summary = ft.train(cfg(tmp_path), train, val, model=model, tokenizer=tok, log=lambda s: None)
    hist = summary["history"]
    assert len(hist) == 3
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert summary["best_val_macro_f1"] == max(h["val_macro_f1"] for h in hist)
    best_dir = tmp_path / "model" / "best"
    assert (best_dir / "config.json").exists() and (best_dir / "val_result.json").exists()
    labels, probs = ft.predict(best_dir, val, max_length=32)
    assert len(labels) == 5 and set(labels) <= set(LABELS)
    assert probs.shape == (5, 5) and all(math.isclose(r, 1, rel_tol=1e-4) for r in probs.sum(1))
    saved = json.loads((tmp_path / "model" / "summary.json").read_text())
    assert saved["best_epoch"] == summary["best_epoch"]


def test_seeded_runs_are_identical(tmp_path, data):
    train, val = data
    runs = []
    for name in ("a", "b"):
        torch.manual_seed(0)  # same tiny init
        model, tok = tiny_model_and_tokenizer()
        s = ft.train(cfg(tmp_path / name, epochs=2), train, val, model=model, tokenizer=tok,
                     log=lambda s: None)  # fmt: skip
        runs.append([round(h["train_loss"], 6) for h in s["history"]])
    assert runs[0] == runs[1]


def test_early_stopping(tmp_path, data):
    train, val = data
    model, tok = tiny_model_and_tokenizer()
    s = ft.train(cfg(tmp_path, epochs=8, lr=0.0, patience=2), train, val, model=model,
                 tokenizer=tok, log=lambda s: None)  # fmt: skip
    assert len(s["history"]) == 3  # epoch 1 sets the best, 2 and 3 do not improve


def test_resume_continues_from_checkpoint(tmp_path, data):
    train, val = data
    model, tok = tiny_model_and_tokenizer()
    ft.train(cfg(tmp_path, epochs=1), train, val, model=model, tokenizer=tok, log=lambda s: None)
    model2, tok2 = tiny_model_and_tokenizer()
    msgs = []
    s = ft.train(cfg(tmp_path, epochs=2), train, val, model=model2, tokenizer=tok2,
                 resume=True, log=msgs.append)  # fmt: skip
    assert msgs[0] == "Resumed after epoch 1"
    assert [h["epoch"] for h in s["history"]] == [1, 2]
