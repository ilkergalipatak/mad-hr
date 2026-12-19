"""LLM output parsing tests."""
from src.llm.vllm_client import parse_json, strip_thinking


def test_strip_thinking_removes_block():
    assert strip_thinking("<think>reasoning</think>result") == "result"


def test_strip_thinking_keeps_plain_text():
    assert strip_thinking("plain answer") == "plain answer"


def test_parse_json_from_code_fence():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_after_think_block():
    assert parse_json('<think>thinking</think>{"x": 5}') == {"x": 5}


def test_parse_json_embedded_in_text():
    assert parse_json('Here is the answer: {"k": "v"} done.') == {"k": "v"}
