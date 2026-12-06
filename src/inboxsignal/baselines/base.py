"""Shared interface for every classifier, so they are all scored the same way."""

from __future__ import annotations

from inboxsignal.data.dataset import Example


def email_text(e: Example) -> str:
    return f"{e.subject}\n\n{e.body_text}"


class Classifier:
    name = "base"

    def fit(self, train: list[Example]) -> Classifier:
        return self

    def predict(self, examples: list[Example]) -> list[str]:
        raise NotImplementedError

    def params(self) -> dict:
        return {}
