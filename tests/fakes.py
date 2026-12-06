"""A stand-in for anthropic.Anthropic so tests never call the API."""

from types import SimpleNamespace


class FakeMessages:
    def __init__(self, reply):
        self.reply = reply  # function(kwargs) -> dict for the schema, or a full response
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        out = self.reply(kwargs)
        if isinstance(out, SimpleNamespace):
            return out
        return SimpleNamespace(
            stop_reason="end_turn",
            parsed_output=kwargs["output_format"](**out),
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        )


class FakeClient:
    def __init__(self, reply):
        self.messages = FakeMessages(reply)
