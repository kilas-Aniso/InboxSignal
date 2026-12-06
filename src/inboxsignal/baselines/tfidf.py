from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from inboxsignal.baselines.base import Classifier, email_text


class TfidfLogReg(Classifier):
    """TF-IDF on word 1-2 grams plus logistic regression with balanced class weights."""

    name = "tfidf_logreg"

    def __init__(self, C: float = 1.0, seed: int = 42):
        self.C = C
        self.seed = seed

    def fit(self, train):
        self.model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                (
                    "clf",
                    LogisticRegression(
                        C=self.C, class_weight="balanced", max_iter=2000, random_state=self.seed
                    ),
                ),
            ]
        )
        self.model.fit([email_text(e) for e in train], [e.label for e in train])
        return self

    def predict(self, examples):
        return list(self.model.predict([email_text(e) for e in examples]))

    def params(self):
        return {"ngram_range": "1-2", "C": self.C, "class_weight": "balanced"}
