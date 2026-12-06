"""The classifier at serving time: ONNX Runtime + the `tokenizers` library only.

No PyTorch or transformers needed, which keeps the Docker image small.
A model directory holds model.onnx (or model.int8.onnx), tokenizer.json and
labels.json (written by `inboxsignal-export`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class OnnxClassifier:
    def __init__(self, model_dir: Path, quantized: bool = True, max_length: int = 256,
                 threads: int | None = None):  # fmt: skip
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        name = (
            "model.int8.onnx"
            if quantized and (model_dir / "model.int8.onnx").exists()
            else "model.onnx"
        )
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_dir / name), opts, providers=["CPUExecutionProvider"]
        )
        self.model_file = name
        self.labels = json.loads((model_dir / "labels.json").read_text())
        meta = model_dir / "model_info.json"
        self.info = json.loads(meta.read_text()) if meta.exists() else {}
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length)
        pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[tuple[str, float, dict[str, float]]]:
        probs = self.predict_proba(texts)
        out = []
        for p in probs:
            scores = {lbl: float(p[i]) for i, lbl in enumerate(self.labels)}
            best = int(p.argmax())
            out.append((self.labels[best], float(p[best]), scores))
        return out
