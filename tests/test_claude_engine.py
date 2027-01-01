"""Tests for the Claude engine's pure logic, without touching the network.

The engine-agnostic design exists so the statistical core never needs an API
key. What remains provider-specific -- schema shape, response parsing,
argument validation -- is still worth pinning down, so we exercise it against
a stub client.
"""

from __future__ import annotations

from typing import Any

import pytest

from gateway.engines.claude import FRAMINGS, NO_TOOL, ClaudeEngine, _tool_schema
from gateway.tasks import TOOLS, generate_tasks
from gateway.types import ToolCall


class _Block:
    def __init__(self, type_: str, name: str = "", input_: Any = None) -> None:
        self.type = type_
        self.name = name
        self.input = input_


class _Response:
    def __init__(self, blocks: list[_Block]) -> None:
        self.content = blocks


class _Messages:
    def __init__(self, response: _Response) -> None:
        self._response = response
        self.calls = 0

    def create(self, **_: Any) -> _Response:
        self.calls += 1
        return self._response


class _StubClient:
    def __init__(self, response: _Response) -> None:
        self.messages = _Messages(response)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> ClaudeEngine:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: object())
    return ClaudeEngine(model="claude-haiku-5-5")


class TestConstruction:
    def test_rejects_single_framing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        with pytest.raises(ValueError, match="at least two framings"):
            ClaudeEngine(framings=("only one",))

    def test_requires_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            ClaudeEngine()

    def test_explicit_key_overrides_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: object())
        assert ClaudeEngine(api_key="explicit").name.startswith("claude(")

    def test_name_records_model_and_ensemble_size(self, engine: ClaudeEngine) -> None:
        assert "claude-haiku-5-5" in engine.name
        assert f"framings={len(FRAMINGS)}" in engine.name


class TestToolSchema:
    def test_advertises_every_tool(self) -> None:
        assert {t["name"] for t in _tool_schema()} == set(TOOLS)

    def test_each_entry_is_well_formed(self) -> None:
        for entry in _tool_schema():
            assert entry["input_schema"]["required"] == ["query"]


class TestResponseParsing:
    def test_extracts_tool_use(self) -> None:
        response = _Response([_Block("tool_use", "cart-tool", {"query": "shea butter"})])
        call = ClaudeEngine._first_tool_call(response)
        assert call == ToolCall(tool="cart-tool", args={"query": "shea butter"})

    def test_skips_leading_text_blocks(self) -> None:
        response = _Response(
            [_Block("text"), _Block("tool_use", "checkout-tool", {"query": "x"})]
        )
        assert ClaudeEngine._first_tool_call(response).tool == "checkout-tool"

    def test_parses_string_encoded_input(self) -> None:
        response = _Response([_Block("tool_use", "cart-tool", '{"query": "kente"}')])
        assert ClaudeEngine._first_tool_call(response).args == {"query": "kente"}

    def test_refusal_becomes_its_own_call(self) -> None:
        # A refusal must disagree with every real tool choice, driving the
        # consensus score down rather than being silently dropped.
        call = ClaudeEngine._first_tool_call(_Response([_Block("text")]))
        assert call.tool == NO_TOOL
        assert call.key() != ToolCall(tool="cart-tool", args={}).key()


class TestSampling:
    def test_samples_requested_number_of_times(
        self, engine: ClaudeEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubClient(_Response([_Block("tool_use", "cart-tool", {"query": "x"})]))
        monkeypatch.setattr(engine, "_client", stub)
        calls = engine.sample(generate_tasks(1, seed=0)[0], 5)
        assert len(calls) == 5
        assert stub.messages.calls == 5

    def test_rejects_non_positive_samples(self, engine: ClaudeEngine) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            engine.sample(generate_tasks(1, seed=0)[0], 0)

    def test_cycles_through_every_framing(
        self, engine: ClaudeEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        class _Recording(_Messages):
            def create(self, **kwargs: Any) -> _Response:
                seen.append(str(kwargs["system"]))
                return super().create(**kwargs)

        stub = _StubClient(_Response([_Block("tool_use", "cart-tool", {"query": "x"})]))
        stub.messages = _Recording(_Response([_Block("tool_use", "cart-tool", {"query": "x"})]))
        monkeypatch.setattr(engine, "_client", stub)
        engine.sample(generate_tasks(1, seed=0)[0], len(FRAMINGS))
        assert set(seen) == set(FRAMINGS)
