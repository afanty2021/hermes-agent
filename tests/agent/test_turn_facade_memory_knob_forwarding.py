"""The public ``TurnFacadeMixin.run_conversation`` must declare AND forward the operator-set
memory knobs (``memory_query`` / ``memory_write``) the cron scheduler attaches.

The scheduler gates each knob on ``_accepts_keyword(agent.run_conversation, ...)`` — the public
facade, not the internal loop — and on a pass the knob still only reaches memory if the facade
forwards it to ``agent.conversation_loop.run_conversation``. Both halves missed once: the facade
declared ``turn_author`` but not the memory knobs, so both 2026-12-07 cron runs failed open
(recall keyed on the whole task book; task book captured into memory). Pinned behaviorally:
the real facade with every collaborator stubbed, the internal loop captured.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.turn_facade import TurnFacadeMixin


def _stub_agent():
    return SimpleNamespace(
        session_id="sess-1",
        platform="cli",
        _parent_session_id=None,
        model="glm-test",
        _conversation_root_id=lambda: "root",
        _reset_activity_labels_after_turn=lambda: None,
    )


@contextlib.contextmanager
def _facade_collaborators_stubbed(captured):
    """Stub every module the facade body imports at call time; capture the internal call."""

    def _fake_internal(agent, user_message, *args, **kwargs):
        captured["self"] = agent
        captured["user_message"] = user_message
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"final_response": "ok"}

    admission = SimpleNamespace(early_result=None, lease=None, conversation_history=[])
    nullctx = contextlib.nullcontext
    with patch("agent.background_review.cancel_background_review_for_live_turn", MagicMock()), \
         patch("agent.conversation_loop.run_conversation", _fake_internal), \
         patch("agent.relay_runtime.SESSION_COORDINATOR", MagicMock()), \
         patch("agent.relay_runtime.current_profile_key", MagicMock(return_value="p")), \
         patch("agent.aux_accounting.reset_accounting_context", MagicMock()), \
         patch("agent.aux_accounting.set_accounting_context", MagicMock()), \
         patch("agent.auxiliary_client.scoped_runtime_main", MagicMock(return_value=nullctx())), \
         patch("agent.portal_tags.set_conversation_context", MagicMock(return_value=None)), \
         patch("agent.portal_tags.set_affinity_scope", MagicMock(return_value=None)), \
         patch("agent.portal_tags.reset_conversation_context", MagicMock()), \
         patch("agent.portal_tags.reset_affinity_scope", MagicMock()), \
         patch("agent.prompt_cache_scope.declared_conversation_scope_safe", MagicMock(return_value=None)), \
         patch("agent.relay_cwd.resolve_relay_scope_cwds", MagicMock(return_value=("", ""))), \
         patch("agent.review_idle_queue.QUEUE", MagicMock()), \
         patch("agent.subagent_lifecycle.bind_subagent_parent", MagicMock(return_value=nullctx())), \
         patch("agent.interrupt_scope.track_in_interrupt_scope", MagicMock(return_value=nullctx())), \
         patch("agent.turn_facade_lease.admit_durable_turn_lease", MagicMock(return_value=admission)), \
         patch("agent.turn_facade_lease.carry_unadmitted_user_message", MagicMock()), \
         patch("hermes_cli.observability.relay_shared_metrics.start_task_run", MagicMock()), \
         patch("hermes_cli.observability.relay_shared_metrics.finish_task_run", MagicMock()):
        yield


class TestFacadeForwardsMemoryKnobs:
    def test_memory_knobs_traverse_the_public_facade(self):
        captured = {}
        stub = _stub_agent()
        with _facade_collaborators_stubbed(captured):
            result = TurnFacadeMixin.run_conversation(
                stub, "hello", task_id="t-1",
                turn_author={"id": "u1"},
                memory_query="缺书 补搜",
                memory_write={"mode": "none"},
            )
        assert result == {"final_response": "ok"}
        assert captured["self"] is stub
        assert captured["user_message"] == "hello"
        assert captured["kwargs"]["turn_author"] == {"id": "u1"}
        assert captured["kwargs"]["memory_query"] == "缺书 补搜"
        assert captured["kwargs"]["memory_write"] == {"mode": "none"}

    def test_absent_knobs_forward_as_none(self):
        """A caller that doesn't pass the knobs forwards None (the turn_author forwarding style);
        downstream treats None as unset, so the legacy call shape is unchanged."""
        captured = {}
        stub = _stub_agent()
        with _facade_collaborators_stubbed(captured):
            TurnFacadeMixin.run_conversation(stub, "hello", task_id="t-1")
        assert captured["kwargs"]["memory_query"] is None
        assert captured["kwargs"]["memory_write"] is None
        assert captured["kwargs"]["turn_author"] is None
