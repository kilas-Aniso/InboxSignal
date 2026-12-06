"""Day 12: the HTTP API. It only reads; it never writes to a tracker.

  uvicorn inboxsignal.serve.app:app --port 8000

POST /classify  {"subject", "body"}                    -> label + scores
POST /extract   {"subject", "body", "sender_domain"}   -> company, role, requisition, dates
POST /process   {"subject", "body", "sender_domain"}   -> label, fields, tracker
                                                          match and proposed status
GET  /health                                           -> is the model loaded
GET  /version                                          -> code and model versions

Input is redacted before use and email text is never logged.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inboxsignal.data.tracker import load_tracker
from inboxsignal.labels import DISPLAY_NAMES
from inboxsignal.redact import redact

MAX_CHARS = 20_000


class Email(BaseModel):
    subject: str = Field("", max_length=1_000)
    body: str = Field(..., min_length=1, max_length=MAX_CHARS)
    sender_domain: str = Field("", max_length=255)


@lru_cache(maxsize=1)
def classifier():
    from inboxsignal.serve.onnx_model import OnnxClassifier

    return OnnxClassifier(Path(os.environ.get("INBOXSIGNAL_MODEL_DIR", "models/serve")))


@lru_cache(maxsize=1)
def tracker():
    path = os.environ.get("INBOXSIGNAL_TRACKER_CSV")
    if not path or not Path(path).exists():
        return None
    return load_tracker(Path(path))


app = FastAPI(title="InboxSignal", version="0.1.0")


@app.get("/health")
def health():
    try:
        clf = classifier()
    except Exception as exc:  # model missing or broken
        raise HTTPException(503, f"model not loaded: {exc}") from exc
    return {"status": "ok", "labels": clf.labels, "tracker_loaded": tracker() is not None}


@app.post("/classify")
def classify(email: Email):
    start = time.perf_counter()
    text = f"{redact(email.subject)}\n\n{redact(email.body)}"
    label, conf, scores = classifier().predict([text])[0]
    return {"label": label, "label_display": DISPLAY_NAMES[label], "confidence": conf,
            "scores": scores, "ms": round((time.perf_counter() - start) * 1000, 1)}  # fmt: skip


@app.get("/version")
def version():
    clf = classifier()
    return {
        "app": app.version,
        "model_file": clf.model_file,
        "model_sha": clf.info.get("onnx_sha"),
        "grid_run": clf.info.get("grid_run"),
    }


@app.post("/extract")
def extract(email: Email):
    from inboxsignal.extract.rules import extract_rules

    known = sorted({t.company for t in tracker() or []})
    subject, body = redact(email.subject, keep=known), redact(email.body, keep=known)
    return extract_rules(subject, body, email.sender_domain, known).to_dict()


@app.post("/process")
def process_email(email: Email):
    from inboxsignal.sync.pipeline import process

    rows = tracker()
    if rows is None:
        raise HTTPException(409, "no tracker loaded: set INBOXSIGNAL_TRACKER_CSV")

    def classify_fn(text: str):
        label, conf, _ = classifier().predict([text])[0]
        return label, conf

    r = process(email.subject, email.body, email.sender_domain, classify_fn, rows)
    return r.to_dict()
