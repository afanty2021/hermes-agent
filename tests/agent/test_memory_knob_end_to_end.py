"""The cron memory knobs ride the FULL public chain: facade → loop → build_turn_context → sync.

The 2026-12-06/07 regression hid inside exactly this pipe: every hop's seam had a pin, the
scheduler's ABI probe on the public facade was green, and no test crossed the whole pipe —
so a dropped kwarg stayed invisible for ~18 hours (2026-12-08 review I-1; the mutation run
M3 / M4 / M3b / M4b / M6 / M6b / M15 survives any net that does not drive the real facade).

These tests build a REAL agent (real ``TurnFacadeMixin.run_conversation``, real
``conversation_loop``, real ``build_turn_context``) and stub only the memory side:

- facade-level cases stub ``MemoryManager`` and assert the knobs arrive at
  ``prefetch_all`` (the recall override) and ``sync_all`` (the capture policy +
  the per-turn author) — plus the same-agent reset semantics a cached gateway
  agent relies on between a scheduled turn and the next human turn;
- the manager-level case wires a REAL ``MemoryManager`` with a recording
  provider so the ``sync_all → provider`` forwarding hop is crossed too.

Same agent-construction pattern as ``test_echoed_reasoning_response.py``.
Fixture ids are synthetic: real operator/teacher ids never go into this public repo.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

_AUTHOR_RAW = {"id": "teacher-e", "name": "Teacher E"}
_AUTHOR_NORMALIZED = {"id": "teacher-e", "name": "Teacher E", "is_bot": False}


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
    # Keep the turn tail free of the review fork; the knobs under test never touch it.
    agent.skip_background_review = True
    return agent


def _stub_manager():
    mgr = MagicMock()
    mgr.prefetch_all.return_value = ""
    mgr.describe_recall.return_value = ""
    mgr.sync_all.return_value = None
    mgr.queue_prefetch_all.return_value = None
    # The system-prompt assembly reads the manager's external block; an empty
    # string keeps it out of the prompt tiers.
    mgr.build_system_prompt.return_value = ""
    return mgr


def _response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=content, reasoning=None, reasoning_content=None,
                reasoning_details=None, tool_calls=None,
            ),
            finish_reason="stop",
        )],
        usage=None,
        model="test-model",
    )


class _RecordingProvider:
    """Minimal external provider: records what the real ``sync_all`` forwards."""

    _name = "recording"

    def __init__(self):
        self.sync_calls: list[dict] = []

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, session_id: str = "", **kwargs) -> None:
        pass

    def is_available(self) -> bool:
        return True

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query, *, session_id: str = "") -> str:
        return ""

    def queue_prefetch(self, query, *, session_id: str = "") -> None:
        pass

    def sync_turn(self, user_content, assistant_content, *, session_id: str = "",
                  messages=None, turn_author=None, memory_write=None) -> None:
        self.sync_calls.append({
            "user_content": user_content, "assistant_content": assistant_content,
            "session_id": session_id, "turn_author": turn_author, "memory_write": memory_write,
        })

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, tool_name, args, **kwargs) -> str:
        return ""


def _run_turn(agent, replies, **kwargs):
    iterator = iter(replies)
    agent._interruptible_api_call = lambda api_kwargs: next(iterator)
    return agent.run_conversation(**kwargs)


class TestCronKnobsRideTheFullChain:
    def test_knobs_reach_prefetch_and_sync(self, tmp_path, monkeypatch):
        """One scheduled turn: the recall override hits ``prefetch_all``; the capture
        policy and the author hit ``sync_all`` — crossing facade, loop and
        build_turn_context for real."""
        agent = _build_agent(tmp_path, monkeypatch)
        mgr = _stub_manager()
        agent._memory_manager = mgr

        result = _run_turn(
            agent, [_response("周报产出。")],
            user_message="[CRON HINT …] 教师周报任务书 ……",
            task_id="cron-e2e-1",
            turn_author=dict(_AUTHOR_RAW),
            memory_query="教案 教学进度",
            memory_write={"mode": "none"},
        )

        assert result["final_response"] == "周报产出。"
        # Recall keyed on the operator term, not the whole cron message.
        assert mgr.prefetch_all.call_args.args[0] == "教案 教学进度"
        kwargs = mgr.sync_all.call_args.kwargs
        assert kwargs["memory_write"] == {"mode": "none"}
        assert kwargs["turn_author"] == _AUTHOR_NORMALIZED

    def test_full_capture_turn_still_names_the_author(self, tmp_path, monkeypatch):
        """A cron turn with no capture policy (fail-open full capture) still carries the
        author; ``memory_write`` stays out of the sync kwargs."""
        agent = _build_agent(tmp_path, monkeypatch)
        mgr = _stub_manager()
        agent._memory_manager = mgr

        _run_turn(
            agent, [_response("plain answer")],
            user_message="scheduled task book, no capture policy",
            task_id="cron-e2e-2",
            turn_author=dict(_AUTHOR_RAW),
        )

        kwargs = mgr.sync_all.call_args.kwargs
        assert kwargs["turn_author"] == _AUTHOR_NORMALIZED
        assert "memory_write" not in kwargs

    def test_human_turn_after_cron_turn_inherits_nothing(self, tmp_path, monkeypatch):
        """build_turn_context resets both stashes each turn — a cached gateway agent
        running a human turn right after a scheduled one must not keep the cron
        capture policy or the cron author."""
        agent = _build_agent(tmp_path, monkeypatch)
        mgr = _stub_manager()
        agent._memory_manager = mgr

        _run_turn(
            agent, [_response("scheduled output")],
            user_message="[CRON HINT …] 教师周报任务书 ……",
            task_id="cron-e2e-3",
            turn_author=dict(_AUTHOR_RAW),
            memory_write={"mode": "output_only", "label": "[cron] 教师周报-teacher-f"},
        )
        _run_turn(
            agent, [_response("human answer")],
            user_message="普通的人类提问",
            task_id="cron-e2e-4",
        )

        assert mgr.sync_all.call_count == 2
        human_kwargs = mgr.sync_all.call_args_list[1].kwargs
        assert "memory_write" not in human_kwargs
        assert "turn_author" not in human_kwargs


class TestSyncAllForwardsToProvider:
    def test_capture_policy_and_author_reach_the_provider(self, tmp_path, monkeypatch):
        """The last hop (memory_manager.sync_all → provider.sync_turn) crossed with the
        real manager: the policy and author arrive only because sync_all forwards them
        through its signature gate."""
        from agent.memory_manager import MemoryManager

        agent = _build_agent(tmp_path, monkeypatch)
        mm = MemoryManager()
        provider = _RecordingProvider()
        mm.add_provider(provider)
        agent._memory_manager = mm

        result = _run_turn(
            agent, [_response("周报产出。")],
            user_message="[CRON HINT …] 教师周报任务书 ……",
            task_id="cron-e2e-5",
            turn_author=dict(_AUTHOR_RAW),
            memory_query="教案 教学进度",
            memory_write={"mode": "none"},
        )

        assert result["final_response"] == "周报产出。"
        assert mm.flush_pending(timeout=10) is True
        assert len(provider.sync_calls) == 1
        call = provider.sync_calls[0]
        assert call["memory_write"] == {"mode": "none"}
        assert call["turn_author"] == _AUTHOR_NORMALIZED
        assert call["user_content"]
        assert call["assistant_content"] == "周报产出。"
