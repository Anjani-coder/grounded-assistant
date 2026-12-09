"""Tests for answer generation: prompts, real usage capture, mock mode and missing keys (no network)."""

import pytest

from config import NOT_FOUND_MESSAGE, Settings
from src.answer_generator import (
    SYSTEM_PROMPT, AnswerGenerationError, ClaudeAnswerGenerator, MissingAPIKeyError, MockAnswerGenerator,
    build_user_prompt, create_answer_generator, normalise_answer,
)
from src.vector_store import RetrievedChunk

CHUNKS = [
    RetrievedChunk("Employees get 24 days of annual leave.", "handbook.pdf", 3, 0, 0.8),
    RetrievedChunk("Sick leave is 10 days.", "sample.txt", None, 1, 0.5),
]


class Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class Usage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


class Response:
    def __init__(self, text, usage=None, with_thinking=False):
        self.content = ([Block("thinking", "secret reasoning")] if with_thinking else []) + [Block("text", text)]
        self.usage = usage


class FakeClient:
    """Looks like anthropic.Anthropic() but never touches the network."""

    def __init__(self, response=None, error=None):
        self.response, self.error, self.last_call = response, error, None
        self.messages = self

    def create(self, **kwargs):
        self.last_call = kwargs
        if self.error:
            raise self.error
        return self.response


def test_system_prompt_contains_the_exact_not_found_sentence_and_core_rules():
    assert NOT_FOUND_MESSAGE in SYSTEM_PROMPT
    assert "ONLY" in SYSTEM_PROMPT and "untrusted" in SYSTEM_PROMPT


def test_user_prompt_has_real_source_names_and_pages():
    prompt = build_user_prompt("How many days?", CHUNKS)
    assert "[1] (Source: handbook.pdf, page 3)" in prompt
    assert "[2] (Source: sample.txt)" in prompt


def test_real_token_usage_is_copied_from_the_api_response():
    client = FakeClient(Response("24 days [1].", Usage(321, 45)))
    generator = ClaudeAnswerGenerator("key", "some-model", 300, client=client)
    result = generator.generate("How many days?", CHUNKS)
    assert result.text == "24 days [1]."
    assert (result.input_tokens, result.output_tokens) == (321, 45)
    assert result.is_mock is False and result.model == "some-model"


def test_missing_usage_stays_none_instead_of_being_invented():
    client = FakeClient(Response("24 days [1].", usage=None))
    result = ClaudeAnswerGenerator("key", "m", client=client).generate("q", CHUNKS)
    assert result.input_tokens is None and result.output_tokens is None


def test_non_text_blocks_such_as_thinking_are_ignored():
    client = FakeClient(Response("24 days [1].", Usage(1, 1), with_thinking=True))
    assert ClaudeAnswerGenerator("key", "m", client=client).generate("q", CHUNKS).text == "24 days [1]."


def test_request_uses_system_prompt_model_and_passages():
    client = FakeClient(Response("ok [1]", Usage(1, 1)))
    ClaudeAnswerGenerator("key", "my-model", 123, client=client).generate("How many days?", CHUNKS)
    call = client.last_call
    assert call["system"] == SYSTEM_PROMPT and call["model"] == "my-model" and call["max_tokens"] == 123
    assert "24 days of annual leave" in call["messages"][0]["content"]


def test_api_failure_becomes_a_clear_error():
    generator = ClaudeAnswerGenerator("key", "m", client=FakeClient(error=RuntimeError("network down")))
    with pytest.raises(AnswerGenerationError):
        generator.generate("q", CHUNKS)


def test_empty_model_reply_is_an_error_that_mentions_max_tokens():
    with pytest.raises(AnswerGenerationError) as info:
        normalise_answer("   ")
    assert "MAX_TOKENS" in str(info.value)


def test_model_not_found_reply_becomes_the_exact_sentence():
    assert normalise_answer(f'  "{NOT_FOUND_MESSAGE}" I could not find it. ') == NOT_FOUND_MESSAGE


def test_missing_key_in_real_mode_gives_a_clear_error():
    with pytest.raises(MissingAPIKeyError):
        create_answer_generator(Settings(anthropic_api_key=""), mode="real")


def test_placeholder_key_counts_as_missing():
    settings = Settings(anthropic_api_key="your-api-key-here")
    assert settings.anthropic_api_key == ""


def test_auto_mode_without_key_uses_mock():
    assert create_answer_generator(Settings(anthropic_api_key=""), mode="auto").mode == "mock"


def test_mock_generator_is_labelled_and_reports_no_tokens():
    result = MockAnswerGenerator().generate("q", CHUNKS)
    assert "MOCK MODE" in result.text and "NOT written by an AI" in result.text
    assert result.is_mock is True
    assert result.input_tokens is None and result.output_tokens is None


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        create_answer_generator(Settings(), mode="turbo")
