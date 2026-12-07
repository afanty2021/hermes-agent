"""An answer channel that repeats the reasoning channel verbatim carries no answer.

Some inference servers recover an unclosed thinking block at EOS by re-emitting the
accumulated reasoning as the content delta. The gateway then delivered a planning
monologue to the user as the final reply, because a non-empty ``content`` bypasses the
empty-response ladder that already handles reasoning-only stops.

Invariants pinned here:
- ``content == reasoning`` on a text-only response is treated as reasoning-only: the
  reasoning never becomes the final reply and takes the existing recovery ladder.
- An answer that differs from its reasoning is delivered untouched.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

# Stub optional heavy imports so run_agent imports cleanly in isolation.
sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())


_MONOLOGUE = (
    "Let me compare the three covers and pick the best one.\n"
    "</parameter></invoke></function></tool_call>"
)
_ANSWER = "《快速跨专业学习》，Peter Hollins 著。"


def _build_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    from run_agent import AIAgent

    agent = AIAgent(
        model="test-model",
        api_key="sk-dummy",
        base_url="https://example.invalid/v1",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    # Route through the non-streaming _interruptible_api_call path so the
    # monkeypatched fake responses are what the loop consumes.
    agent._disable_streaming = True
    return agent


def _response(content, **carriers):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=content,
                reasoning=carriers.get("reasoning"),
                reasoning_content=carriers.get("reasoning_content"),
                reasoning_details=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )],
        usage=None,
        model="test-model",
    )


@pytest.mark.parametrize("carrier", ["reasoning_content", "reasoning"])
def test_answer_repeating_reasoning_takes_the_recovery_ladder(tmp_path, monkeypatch, carrier):
    """The echoed reasoning is not the reply: the turn recovers and the model's real
    answer is delivered."""
    agent = _build_agent(tmp_path, monkeypatch)
    replies = iter([
        _response(_MONOLOGUE, **{carrier: _MONOLOGUE}),
        _response(_ANSWER),
    ])
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda api_kwargs: next(replies))

    result = agent.run_conversation("这本书叫什么？")

    assert result["final_response"] == _ANSWER
    assert result["api_calls"] == 2
    assistant_rows = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert all(row.get("content") != _MONOLOGUE for row in assistant_rows)


def test_answer_differing_from_reasoning_is_delivered_untouched(tmp_path, monkeypatch):
    agent = _build_agent(tmp_path, monkeypatch)
    monkeypatch.setattr(
        agent, "_interruptible_api_call",
        lambda api_kwargs: _response("42。", reasoning_content="The user wants the answer; 6*7 is 42."),
    )

    result = agent.run_conversation("答案是多少？")

    assert result["final_response"] == "42。"
    assert result["api_calls"] == 1
