"""Day 11: export the chosen classifier to ONNX, quantize it, and benchmark it.

  inboxsignal-export --model-dir models/distilbert/chosen --out models/serve

Writes model.onnx, model.int8.onnx (dynamic int8 quantization), tokenizer.json,
labels.json, model_info.json, and reports/inference.md (size, CPU latency, and
validation macro F1 for PyTorch, ONNX and quantized ONNX).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from inboxsignal.baselines.base import email_text
from inboxsignal.data.dataset import read_jsonl
from inboxsignal.eval.metrics import evaluate


def export_onnx(model_dir: Path, out_dir: Path, opset: int = 18) -> Path:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).float().eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    sample = tok(["hello world"] * 2, return_tensors="pt", padding="max_length", max_length=16)
    max_seq = model.config.max_position_embeddings
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=max_seq)
    path = out_dir / "model.onnx"
    torch.onnx.export(
        Logits(model), (sample["input_ids"], sample["attention_mask"]), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        opset_version=opset, dynamo=True, external_data=False,
    )  # fmt: skip
    tok.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    (out_dir / "labels.json").write_text(json.dumps(labels))
    return path


def quantize(onnx_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = onnx_path.with_name("model.int8.onnx")
    quantize_dynamic(str(onnx_path), str(out), weight_type=QuantType.QInt8)
    return out


def _latency(fn, texts: list[str], warmup: int = 5) -> dict:
    for t in texts[:warmup]:
        fn([t])
    times = []
    for t in texts:
        start = time.perf_counter()
        fn([t])
        times.append((time.perf_counter() - start) * 1000)
    q = statistics.quantiles(times, n=100)
    return {"p50_ms": statistics.median(times), "p95_ms": q[94], "n": len(times)}


def _size_mb(paths: list[Path]) -> float:
    return sum(p.stat().st_size for p in paths) / 1e6


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inboxsignal-export")
    parser.add_argument("--model-dir", type=Path, default=Path("models/distilbert/chosen"))
    parser.add_argument("--out", type=Path, default=Path("models/serve"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for the benchmark")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from inboxsignal.serve.onnx_model import OnnxClassifier

    onnx_path = export_onnx(args.model_dir, args.out)
    int8_path = quantize(onnx_path)

    val = read_jsonl(args.splits / "val.jsonl")
    texts = [email_text(e) for e in val]
    y = [e.label for e in val]

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    pt = AutoModelForSequenceClassification.from_pretrained(args.model_dir).float().eval()

    def pt_proba(batch):
        enc = tok(batch, truncation=True, max_length=256, padding=True, return_tensors="pt")
        with torch.no_grad():
            return torch.softmax(pt(**enc).logits, -1).numpy()

    fp32 = OnnxClassifier(args.out, quantized=False, threads=args.threads)
    int8 = OnnxClassifier(args.out, quantized=True, threads=args.threads)

    # outputs must agree before anything else is trusted
    p_pt = np.concatenate([pt_proba(texts[i : i + 16]) for i in range(0, len(texts), 16)])
    p_fp = np.concatenate([fp32.predict_proba(texts[i : i + 16]) for i in range(0, len(texts), 16)])
    max_diff = float(np.abs(p_pt - p_fp).max())
    if max_diff > 1e-3:
        raise SystemExit(f"ONNX output differs from PyTorch by {max_diff:.2e}; not exporting")
    p_q = np.concatenate([int8.predict_proba(texts[i : i + 16]) for i in range(0, len(texts), 16)])

    labels = fp32.labels
    rows = {}
    pt_files = [p for p in args.model_dir.iterdir() if p.suffix in (".safetensors", ".bin")]
    for name, probs, fn, files in [
        ("PyTorch (fp32)", p_pt, pt_proba, pt_files),
        ("ONNX (fp32)", p_fp, fp32.predict_proba, [onnx_path]),
        ("ONNX int8 (dynamic quantization)", p_q, int8.predict_proba, [int8_path]),
    ]:
        f1 = evaluate(y, [labels[i] for i in probs.argmax(1)])["macro_f1"]
        rows[name] = {"size_mb": _size_mb(files), "macro_f1": f1, **_latency(fn, texts)}

    base_f1 = rows["ONNX (fp32)"]["macro_f1"]
    q_f1 = rows["ONNX int8 (dynamic quantization)"]["macro_f1"]
    serve_quantized = (base_f1 - q_f1) <= 0.01
    if not serve_quantized:
        int8_path.unlink()
    agree = float((p_q.argmax(1) == p_fp.argmax(1)).mean())
    info = {
        "source_model": str(args.model_dir),
        "served_file": "model.int8.onnx" if serve_quantized else "model.onnx",
        "onnx_sha": file_sha(int8_path if serve_quantized else onnx_path),
        "max_prob_diff_pytorch_vs_onnx": max_diff,
        "int8_agreement_with_fp32": agree,
        "benchmark": rows,
    }
    choice = args.model_dir / "grid_choice.json"
    if choice.exists():
        info["grid_run"] = json.loads(choice.read_text()).get("run_name")
    (args.out / "model_info.json").write_text(json.dumps(info, indent=2))

    lines = [
        "# Inference benchmark",
        "",
        "Generated by `inboxsignal-export`. Do not edit by hand.",
        "",
        f"One email per request, {args.threads} CPU thread, {len(texts)} validation emails "
        "(after 5 warm-up calls). Macro F1 is on validation. ONNX matches PyTorch to within "
        f"{max_diff:.1e} in probability; int8 agrees with fp32 on {agree:.1%} of emails.",
        "",
        "| Model | Size (MB) | p50 latency (ms) | p95 latency (ms) | Val macro F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['size_mb']:.0f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | "
            f"{r['macro_f1']:.3f} |"
        )
    lines += [
        "",
        f"Served model: **{info['served_file']}** (rule: use int8 only if macro F1 drops by "
        f"1 point or less; drop here: {base_f1 - q_f1:+.3f}).",
    ]
    text = "\n".join(lines) + "\n"
    (args.reports / "inference.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
