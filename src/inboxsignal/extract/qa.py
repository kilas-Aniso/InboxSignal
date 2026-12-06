"""Extractive question answering: a free SQuAD 2.0 model picks a span of the email
for each question, or answers "none" when its no-answer score wins.
"""

from __future__ import annotations

from inboxsignal.extract.schema import Extraction

DEFAULT_QA_MODEL = "deepset/roberta-base-squad2"
QUESTIONS = {
    "company": "Which company is this email from?",
    "role": "What is the job title or position?",
    "requisition": "What is the job requisition ID?",
}
MAX_ANSWER_TOKENS = 30


class QAExtractor:
    def __init__(self, model_name: str = DEFAULT_QA_MODEL, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
            self._model.float().eval()

    def answer(self, question: str, context: str) -> str | None:
        import torch

        self._load()
        enc = self._tok(
            question, context, truncation="only_second", max_length=self.max_length,
            return_offsets_mapping=True, return_tensors="pt",
        )  # fmt: skip
        offsets = enc.pop("offset_mapping")[0].tolist()
        seq_ids = enc.sequence_ids(0)
        with torch.no_grad():
            out = self._model(**enc)
        start, end = out.start_logits[0], out.end_logits[0]
        null_score = (start[0] + end[0]).item()
        ctx = [i for i, s in enumerate(seq_ids) if s == 1]
        if not ctx:
            return None
        lo, hi = ctx[0], ctx[-1]
        top_starts = torch.topk(start[lo : hi + 1], k=min(20, hi - lo + 1)).indices + lo
        top_ends = torch.topk(end[lo : hi + 1], k=min(20, hi - lo + 1)).indices + lo
        best, best_span = -float("inf"), None
        for s in top_starts.tolist():
            for e in top_ends.tolist():
                if s <= e < s + MAX_ANSWER_TOKENS:
                    score = (start[s] + end[e]).item()
                    if score > best:
                        best, best_span = score, (s, e)
        if best_span is None or best <= null_score:
            return None
        text = context[offsets[best_span[0]][0] : offsets[best_span[1]][1]].strip(" .,;:")
        return text or None

    def extract(self, subject: str, body: str) -> Extraction:
        context = f"{subject}\n{body}"
        return Extraction(**{f: self.answer(q, context) for f, q in QUESTIONS.items()})
