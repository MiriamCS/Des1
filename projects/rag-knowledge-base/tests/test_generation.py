from types import SimpleNamespace

import anthropic
import httpx
import pytest

from ragkb.generation import (
    FALLBACK_BETA,
    ClaudeGenerator,
    ExtractiveGenerator,
    Final,
    GenerationError,
    Token,
)
from ragkb.models import RetrievedChunk

CHUNKS = [
    RetrievedChunk(1, "d1", "Expenses", "expenses.md", "Expenses > Meals", "Meals: 45 euros.", 0.5),
    RetrievedChunk(2, "d2", "On-call", "on-call.md", "", "Rotations last a week.", 0.4),
]


def text_block(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def citation(index, quote):
    return SimpleNamespace(type="char_location", document_index=index, cited_text=quote)


def message(content, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        model="claude-test",
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


class FakeStream:
    def __init__(self, final):
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for block in self._final.content:
            if block.type == "text":
                yield SimpleNamespace(type="text", text=block.text)
            yield SimpleNamespace(type="content_block_stop")

    def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self, final=None, error=None):
        self.calls = []
        stream = self._stream
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=stream))
        self._final, self._error = final, error

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return FakeStream(self._final)


def run(generator, question="How much for meals?", chunks=CHUNKS):
    events = list(generator.stream(question, chunks))
    tokens = [e.text for e in events if isinstance(e, Token)]
    [final] = [e.answer for e in events if isinstance(e, Final)]
    return tokens, final


def test_claude_generator_sends_chunks_as_citable_documents():
    client = FakeClient(message([text_block("ok")]))
    run(ClaudeGenerator(client=client, model="claude-opus-5-5", effort="low"))
    [call] = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "low"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    *documents, question = call["messages"][0]["content"]
    assert question == {"type": "text", "text": "How much for meals?"}
    assert [d["title"] for d in documents] == ["Expenses / Expenses > Meals", "On-call"]
    assert all(d["citations"] == {"enabled": True} for d in documents)
    assert documents[0]["source"] == {
        "type": "text",
        "media_type": "text/plain",
        "data": "Meals: 45 euros.",
    }


def test_citations_are_mapped_back_to_chunks_and_thinking_is_ignored():
    final = message(
        [
            SimpleNamespace(type="thinking", thinking=""),
            text_block("Meals are reimbursed up to "),
            text_block("45 euros per day", [citation(0, "Meals: 45 euros."), citation(7, "bogus")]),
            text_block("."),
        ]
    )
    tokens, answer = run(ClaudeGenerator(client=FakeClient(final)))
    assert "".join(tokens) == answer.text == "Meals are reimbursed up to 45 euros per day."
    assert answer.grounded
    [cited] = answer.segments[1].citations  # the out-of-range citation was dropped
    assert (cited.source_index, cited.quote) == (0, "Meals: 45 euros.")
    assert (answer.input_tokens, answer.output_tokens, answer.model) == (120, 30, "claude-test")


def test_answer_without_citations_is_not_grounded():
    _, answer = run(ClaudeGenerator(client=FakeClient(message([text_block("Not in the docs.")]))))
    assert not answer.grounded


def test_refusal_is_reported_instead_of_reading_content():
    _, answer = run(ClaudeGenerator(client=FakeClient(message([], stop_reason="refusal"))))
    assert answer.stop_reason == "refusal"
    assert "declined" in answer.text


def test_no_chunks_means_no_model_call():
    client = FakeClient(message([text_block("should not be used")]))
    _, answer = run(ClaudeGenerator(client=client), chunks=[])
    assert client.calls == []
    assert "could not find" in answer.text and not answer.grounded


@pytest.mark.parametrize(
    ("error_cls", "status", "expected"),
    [
        (anthropic.AuthenticationError, 401, "credentials"),
        (anthropic.RateLimitError, 429, "rate limited"),
        (anthropic.InternalServerError, 500, "HTTP 500"),
    ],
)
def test_api_errors_become_user_facing_messages(error_cls, status, expected):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = error_cls("boom", response=httpx.Response(status, request=request), body=None)
    with pytest.raises(GenerationError, match=expected):
        run(ClaudeGenerator(client=FakeClient(error=error)))


def test_extractive_generator_quotes_and_cites_the_top_passages():
    tokens, answer = run(ExtractiveGenerator(passages=1))
    assert "".join(tokens) == answer.text
    assert answer.text.startswith("Meals: 45 euros.")
    assert [c.source_index for s in answer.segments for c in s.citations] == [0]
