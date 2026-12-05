"""Supervisor client tests (scripted, no network)."""

import pytest

from autowsp.agent_loop import (
    AnthropicClient,
    OpenAICompatClient,
    Turn,
    make_client,
)


def test_make_client_routing():
    c = make_client("ollama:qwen3:8b")
    assert isinstance(c, OpenAICompatClient) and c.model == "qwen3:8b"
    assert "11434" in str(c.client.base_url)
    c = make_client("openai:gpt-4o", base_url="http://x/v1")
    assert isinstance(c, OpenAICompatClient)
    with pytest.raises(ValueError):
        make_client("bogus:m")
    with pytest.raises(ValueError):
        make_client("nomodel")


def test_turn_dataclass_defaults():
    t = Turn(text='{"choice": 0}')
    assert t.calls == [] and t.raw is None


def test_anthropic_client_constructable():
    pytest.importorskip("anthropic")
    c = AnthropicClient("claude-test", api_key="x")
    assert c.model == "claude-test" and c.provider == "anthropic"
