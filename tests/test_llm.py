from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from inboxsignal.llm import LLMError, Spend, cost_per_call, structured_call
from tests.fakes import FakeClient


class Answer(BaseModel):
    label: str


def call(client, tmp_path, spend=None, user="hello"):
    return structured_call(
        client, model="claude-haiku-5-5", system="sys", user=user, schema=Answer,
        cache_dir=tmp_path, spend=spend,
    )  # fmt: skip


def test_returns_validated_object_and_counts_cost(tmp_path):
    client = FakeClient(lambda kw: {"label": "OTHER"})
    spend = Spend()
    assert call(client, tmp_path, spend).label == "OTHER"
    assert client.messages.calls[0]["output_format"] is Answer
    assert client.messages.calls[0]["output_config"] == {"effort": "medium"}
    assert spend.input_tokens == 1000 and spend.output_tokens == 200
    assert spend.dollars == pytest.approx(1000 / 1e6 * 0.10 + 200 / 1e6 * 0.50)


def test_second_identical_call_uses_cache(tmp_path):
    client = FakeClient(lambda kw: {"label": "OTHER"})
    spend = Spend()
    call(client, tmp_path, spend)
    call(client, tmp_path, spend)
    call(client, tmp_path, spend, user="different")
    assert len(client.messages.calls) == 2
    assert spend.calls == 3 and spend.cached_calls == 1


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reasons_raise(tmp_path, stop):
    reply = SimpleNamespace(stop_reason=stop, parsed_output=None, usage=None)
    with pytest.raises(LLMError):
        call(FakeClient(lambda kw: reply), tmp_path)


def test_schema_mismatch_raises(tmp_path):
    reply = SimpleNamespace(stop_reason="end_turn", parsed_output=None, usage=None)
    with pytest.raises(LLMError, match="schema"):
        call(FakeClient(lambda kw: reply), tmp_path)


def test_cost_per_call_opus():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert cost_per_call("claude-opus-5-5", usage) == pytest.approx(24.0)
