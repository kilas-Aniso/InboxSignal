from collections import Counter

from inboxsignal.baselines.base import Classifier
from inboxsignal.labels import LABELS


class Majority(Classifier):
    """Always predicts the most common training label (ties: first in LABELS). A floor."""

    name = "majority"

    def fit(self, train):
        counts = Counter(e.label for e in train)
        self.label = max(LABELS, key=lambda lbl: (counts[lbl], -LABELS.index(lbl)))
        return self

    def predict(self, examples):
        return [self.label] * len(examples)

    def params(self):
        return {"label": self.label}
