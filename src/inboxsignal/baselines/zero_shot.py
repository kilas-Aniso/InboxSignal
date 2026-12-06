"""Claude zero-shot: the labeling guide as the prompt, JSON output, no training."""

from typing import Literal

from pydantic import BaseModel

from inboxsignal.baselines.base import Classifier
from inboxsignal.label.prelabel import email_prompt
from inboxsignal.label.prelabel import system_prompt as guide_prompt
from inboxsignal.llm import DEFAULT_MODEL, Spend, structured_call

INSTRUCTIONS = (
    "Classify the recruiting email below with exactly one label, following the "
    "labeling guide. Reply with the label only.\n\n"
)


class ZeroShotAnswer(BaseModel):
    label: Literal["REJECTED", "INTERVIEW", "ASSESSMENT", "RECEIVED", "OTHER"]


class ZeroShot(Classifier):
    name = "claude_zero_shot"

    def __init__(self, client, model: str = DEFAULT_MODEL, effort: str = "medium"):
        self.client = client
        self.model = model
        self.effort = effort
        self.spend = Spend()

    def predict(self, examples):
        system = INSTRUCTIONS + guide_prompt()
        return [
            structured_call(
                self.client,
                model=self.model,
                system=system,
                user=email_prompt(e.subject, e.body_text, e.sender_domain),
                schema=ZeroShotAnswer,
                max_tokens=1024,
                effort=self.effort,
                spend=self.spend,
            ).label
            for e in examples
        ]

    def params(self):
        return {"model": self.model, "effort": self.effort}

    def cost_per_1000(self) -> float | None:
        fresh = self.spend.calls - self.spend.cached_calls
        if not fresh:
            return None
        return self.spend.dollars / fresh * 1000
