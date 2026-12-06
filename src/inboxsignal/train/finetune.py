"""Day 5: fine-tune DistilBERT with a plain PyTorch training loop (no HF Trainer).

- Text: subject + body, at most 256 tokens.
- Loss: cross-entropy weighted by inverse class frequency (switchable).
- Schedule: AdamW, linear warm-up then linear decay, gradient clipping.
- Early stopping on validation macro F1 (ties go to lower validation loss).
- A checkpoint every epoch (resumable, e.g. after a Colab disconnect) and the
  best model saved with save_pretrained, ready for Day 6 and the ONNX export.
- Every run is logged to MLflow. Only train and val are read here.

  inboxsignal-train --epochs 5 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inboxsignal.baselines.base import email_text
from inboxsignal.data.dataset import Example, read_jsonl
from inboxsignal.eval.metrics import evaluate, plot_confusion
from inboxsignal.labels import LABELS

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    lr: float = 3e-5
    epochs: int = 5
    batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    class_weights: bool = True
    patience: int = 2
    seed: int = 42
    out_dir: str = "models/distilbert"
    run_name: str = ""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(train: list[Example]) -> torch.Tensor:
    """w_c = N / (K * n_c); a label missing from train gets weight 0."""
    counts = Counter(e.label for e in train)
    n, k = len(train), len(LABELS)
    return torch.tensor(
        [n / (k * counts[lbl]) if counts[lbl] else 0.0 for lbl in LABELS], dtype=torch.float
    )


def encode(examples: list[Example], tokenizer, max_length: int) -> list[dict]:
    enc = tokenizer([email_text(e) for e in examples], truncation=True, max_length=max_length)
    return [
        {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
         "labels": LABEL2ID[e.label]}
        for i, e in enumerate(examples)
    ]  # fmt: skip


def make_loader(items: list[dict], tokenizer, batch_size: int, shuffle: bool, seed: int):
    def collate(batch):
        labels = torch.tensor([b["labels"] for b in batch])
        padded = tokenizer.pad(
            [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
            return_tensors="pt",
        )
        return {"input_ids": padded["input_ids"], "attention_mask": padded["attention_mask"],
                "labels": labels}  # fmt: skip

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=gen)  # fmt: skip


def linear_schedule(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def run_eval(model, loader, loss_fn, device) -> tuple[float, list[int], np.ndarray]:
    model.eval()
    total, n, preds, probs = 0.0, 0, [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total += loss_fn(logits, batch["labels"]).item() * len(batch["labels"])
        n += len(batch["labels"])
        p = torch.softmax(logits.float(), dim=-1).cpu()
        probs.append(p.numpy())
        preds += p.argmax(dim=-1).tolist()
    return total / max(1, n), preds, np.concatenate(probs) if probs else np.zeros((0, len(LABELS)))


def load_model_and_tokenizer(model_name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    return model, tokenizer


def train(
    cfg: TrainConfig,
    train_set: list[Example],
    val_set: list[Example],
    model=None,
    tokenizer=None,
    mlflow=None,
    resume: bool = False,
    log=print,
) -> dict:
    """Train, keep the best epoch by validation macro F1, return a summary dict."""
    set_seed(cfg.seed)
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer(cfg.model_name)
    device = pick_device()
    model.to(device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_items = encode(train_set, tokenizer, cfg.max_length)
    val_items = encode(val_set, tokenizer, cfg.max_length)
    train_loader = make_loader(train_items, tokenizer, cfg.batch_size, True, cfg.seed)
    val_loader = make_loader(val_items, tokenizer, cfg.batch_size, False, cfg.seed)

    weights = class_weights(train_set) if cfg.class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]  # fmt: skip
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    total_steps = cfg.epochs * math.ceil(len(train_items) / cfg.batch_size)
    scheduler = linear_schedule(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)

    history: list[dict] = []
    best = {"macro_f1": -1.0, "val_loss": math.inf, "epoch": 0}
    start_epoch, bad_epochs = 1, 0
    ckpt_path = out / "checkpoint.pt"
    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, bad_epochs = state["history"], state["best"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        torch.set_rng_state(state["rng"])
        log(f"Resumed after epoch {state['epoch']}")

    y_val = [e.label for e in val_set]
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            loss = loss_fn(logits, batch["labels"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(batch["labels"])
            seen += len(batch["labels"])

        val_loss, pred_ids, _ = run_eval(model, val_loader, loss_fn, device)
        result = evaluate(y_val, [ID2LABEL[i] for i in pred_ids])
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, seen),
            "val_loss": val_loss,
            "val_macro_f1": result["macro_f1"],
            "val_accuracy": result["accuracy"],
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        log(
            f"epoch {epoch}: train_loss {row['train_loss']:.4f}  val_loss {val_loss:.4f}  "
            f"val_macro_f1 {result['macro_f1']:.4f}  ({row['seconds']}s)"
        )
        if mlflow:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

        improved = result["macro_f1"] > best["macro_f1"] or (
            result["macro_f1"] == best["macro_f1"] and val_loss < best["val_loss"]
        )
        if improved:
            best = {"macro_f1": result["macro_f1"], "val_loss": val_loss, "epoch": epoch}
            bad_epochs = 0
            model.save_pretrained(out / "best")
            tokenizer.save_pretrained(out / "best")
            (out / "best" / "val_result.json").write_text(json.dumps(result, indent=2))
        else:
            bad_epochs += 1
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history,
                "best": best, "bad_epochs": bad_epochs, "rng": torch.get_rng_state(),
            },
            ckpt_path,
        )  # fmt: skip
        if bad_epochs >= cfg.patience:
            log(f"Early stop: no val macro F1 gain for {cfg.patience} epochs")
            break

    summary = {
        "config": asdict(cfg),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["macro_f1"],
        "best_val_loss": best["val_loss"],
        "history": history,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "device": str(device),
        "model_dir": (out / "best").as_posix(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def write_report(summary: dict, figure: Path, path: Path) -> str:
    cfg = summary["config"]
    best = json.loads((Path(summary["model_dir"]) / "val_result.json").read_text())
    lines = [
        "# Fine-tuning: latest run",
        "",
        "Generated by `inboxsignal-train`. Do not edit by hand.",
        "",
        f"- Model: `{cfg['model_name']}`, max {cfg['max_length']} tokens, plain PyTorch loop",
        f"- lr {cfg['lr']}, batch {cfg['batch_size']}, up to {cfg['epochs']} epochs, "
        f"warm-up {cfg['warmup_ratio']:.0%}, weight decay {cfg['weight_decay']}, "
        f"class weights {'on' if cfg['class_weights'] else 'off'}, seed {cfg['seed']}",
        f"- Data: {summary['n_train']} train, {summary['n_val']} val (synthetic, held-out "
        f"companies); device `{summary['device']}`",
        f"- Best epoch {summary['best_epoch']}: val macro F1 "
        f"**{summary['best_val_macro_f1']:.3f}**, accuracy {best['accuracy']:.3f}",
        "",
        "| Epoch | Train loss | Val loss | Val macro F1 | Seconds |",
        "|---:|---:|---:|---:|---:|",
    ]
    for h in summary["history"]:
        lines.append(
            f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} | "
            f"{h['val_macro_f1']:.3f} | {h['seconds']} |"
        )
    lines += ["", f"![Confusion matrix]({figure.relative_to(path.parent).as_posix()})"]
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


@torch.no_grad()
def predict(model_dir: Path, examples: list[Example], max_length: int = 256, batch_size: int = 32):
    """Labels and per-label probabilities from a saved model directory."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = pick_device()
    model.to(device).eval()
    items = encode(examples, tokenizer, max_length)
    loader = make_loader(items, tokenizer, batch_size, False, 0)
    _, pred_ids, probs = run_eval(model, loader, torch.nn.CrossEntropyLoss(), device)
    return [model.config.id2label[i] for i in pred_ids], probs


def main(argv: list[str] | None = None) -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(prog="inboxsignal-train")
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    for field, value in asdict(defaults).items():
        flag = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(flag, type=type(value), default=value)
    parser.add_argument("--resume", action="store_true", help="continue from checkpoint.pt")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = TrainConfig(**{k: getattr(args, k) for k in asdict(defaults)})
    if not cfg.run_name:
        cfg.run_name = f"distilbert-lr{cfg.lr:g}-e{cfg.epochs}-cw{int(cfg.class_weights)}"
    train_set = read_jsonl(args.splits / "train.jsonl")
    val_set = read_jsonl(args.splits / "val.jsonl")

    from inboxsignal.baselines.run import setup_mlflow

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow = setup_mlflow()
    mlflow.set_experiment("inboxsignal-classifier")
    with mlflow.start_run(run_name=cfg.run_name) as run:
        mlflow.log_params(asdict(cfg))
        summary = train(cfg, train_set, val_set, mlflow=mlflow, resume=args.resume)
        best = json.loads((Path(summary["model_dir"]) / "val_result.json").read_text())
        figure = plot_confusion(
            best, args.reports / "figures" / "distilbert_val.png", "DistilBERT (val)"
        )
        mlflow.log_metrics(
            {"best_val_macro_f1": summary["best_val_macro_f1"], "best_epoch": summary["best_epoch"]}
        )
        mlflow.log_artifact(str(figure))
        mlflow.log_artifact(str(Path(cfg.out_dir) / "summary.json"))
        summary["mlflow_run_id"] = run.info.run_id
    (Path(cfg.out_dir) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(write_report(summary, figure, args.reports / "finetune_latest.md"))


if __name__ == "__main__":
    main()
