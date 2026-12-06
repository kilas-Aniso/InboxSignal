"""Zero-shot baseline: a free NLI model scores one hypothesis per label.

The email is the premise; each label has one fixed hypothesis ("This email ...").
The label whose hypothesis gets the highest entailment probability wins. No
training on our data. The hypotheses were written once from LABELING_GUIDE.md
and are not tuned on validation results.
"""

from __future__ import annotations

from inboxsignal.baselines.base import Classifier, email_text
from inboxsignal.labels import LABELS

DEFAULT_NLI_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"

HYPOTHESES = {
    "REJECTED": "This email tells the candidate their job application was rejected.",
    "INTERVIEW": "This email invites the candidate to an interview or to schedule a call.",
    "ASSESSMENT": "This email asks the candidate to complete an online assessment or coding test.",
    "RECEIVED": "This email confirms that the job application was received.",
    "OTHER": "This email is a newsletter, survey, job alert, event or account notice.",
}
assert set(HYPOTHESES) == set(LABELS)


class ZeroShotNLI(Classifier):
    name = "nli_zero_shot"

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, max_length: int = 512,
                 batch_size: int = 8, model=None, tokenizer=None):  # fmt: skip
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._model, self._tokenizer = model, tokenizer

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.float().eval()
        label2id = {k.lower(): v for k, v in self._model.config.label2id.items()}
        self._entail = label2id["entailment"]

    def scores(self, examples) -> list[list[float]]:
        import torch

        self._load()
        pairs = [(email_text(e), HYPOTHESES[lbl]) for e in examples for lbl in LABELS]
        probs = []
        with torch.no_grad():
            for i in range(0, len(pairs), self.batch_size * len(LABELS)):
                chunk = pairs[i : i + self.batch_size * len(LABELS)]
                batch = self._tokenizer(
                    [p for p, _ in chunk], [h for _, h in chunk], return_tensors="pt",
                    padding=True, truncation="only_first", max_length=self.max_length,
                )  # fmt: skip
                logits = self._model(**batch).logits.float()
                probs += torch.softmax(logits, dim=-1)[:, self._entail].tolist()
        k = len(LABELS)
        return [probs[j * k : (j + 1) * k] for j in range(len(examples))]

    def predict(self, examples):
        return [LABELS[max(range(len(LABELS)), key=s.__getitem__)] for s in self.scores(examples)]

    def params(self):
        return {"model": self.model_name, "max_length": self.max_length}
