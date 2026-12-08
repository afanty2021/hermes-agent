"""Regression guard for #15218 — external memory sync must skip interrupted turns.

Before this fix, ``run_conversation`` called
``memory_manager.sync_all(original_user_message, final_response)`` at the
end of every turn where both args were present.  That gate didn't check
the ``interrupted`` flag, so an external memory backend received partial
assistant output, aborted tool chains, or mid-stream resets as durable
conversational truth.  Downstream recall then treated that not-yet-real
state as if the user had seen it complete.

The fix is ``AIAgent._sync_external_memory_for_turn`` — a small helper
that replaces the inline block and returns early when ``interrupted``
is True (regardless of whether ``final_response`` and
``original_user_message`` happen to be populated).

These tests exercise the helper directly on a bare ``AIAgent`` built
via ``__new__`` so the full ``run_conversation`` machinery isn't needed
— the method is pure logic and three state arguments.
"""
from unittest.mock import MagicMock


def _bare_agent():
    """Build an ``AIAgent`` with only the attributes
    ``_sync_external_memory_for_turn`` touches — matches the bare-agent
    pattern used across ``tests/agent/test_interrupt_propagation.py``.
    """
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent._memory_manager = MagicMock()
    # session_id is now propagated into sync_all / queue_prefetch_all so
    # providers that cache per-session state can update it mid-process
    # (see #6672).
    agent.session_id = "test_session_001"
    return agent


class TestSyncExternalMemoryForTurn:
    # --- Interrupt guard (the #15218 fix) -------------------------------

    def test_interrupted_turn_does_not_sync(self):
        """The whole point of #15218: even with a final_response and a
        user message, an interrupted turn must NOT reach the memory
        backend."""
        agent = _bare_agent()
        agent._sync_external_memory_for_turn(
            original_user_message="What time is it?",
            final_response="It is 3pm.",  # looks complete — but partial
            interrupted=True,
        )
        agent._memory_manager.sync_all.assert_not_called()
        agent._memory_manager.queue_prefetch_all.assert_not_called()

    # --- Per-turn author (stashed by build_turn_context) -----------------

    def test_last_hop_stashed_turn_author_reaches_sync_all(self):
        """Unit pin of the LAST hop only: the turn_author stash is hand-planted here
        (not produced by build_turn_context), and the helper is called directly — this
        does NOT cover the scheduler → facade → turn_context forwarding chain. The
        end-to-end forwarding is pinned separately in
        ``tests/agent/test_memory_knob_end_to_end.py`` (12-07 review I-1 / M-2:
        the previous name read like full-chain coverage when it is not)."""
        agent = _bare_agent()
        agent._turn_author = {"id": "bot:alpha", "name": "Alpha", "is_bot": True}

        agent._sync_external_memory_for_turn(
            original_user_message="Message from Alpha: status?", final_response="All green.", interrupted=False,
        )

        kwargs = agent._memory_manager.sync_all.call_args.kwargs
        assert kwargs["turn_author"] == {"id": "bot:alpha", "name": "Alpha", "is_bot": True}
        assert kwargs["session_id"] == "test_session_001"

    # --- Scheduled-turn capture policy (job["memory_write"], same stash) --

    def test_last_hop_stashed_memory_write_policy_reaches_sync_all(self):
        """A cron job's capture policy rides the same build_turn_context stash to sync_all.
        Again a LAST-hop-only unit pin (hand-planted stash, direct helper call) — chain
        coverage lives in ``tests/agent/test_memory_knob_end_to_end.py`` (M-2)."""
        agent = _bare_agent()
        agent._memory_write_policy = {"mode": "output_only", "label": "[cron] 教师周报-teacher-f"}

        agent._sync_external_memory_for_turn(
            original_user_message="[CRON HINT …] task book …", final_response="周报内容", interrupted=False,
        )

        kwargs = agent._memory_manager.sync_all.call_args.kwargs
        assert kwargs["memory_write"] == {"mode": "output_only", "label": "[cron] 教师周报-teacher-f"}

    def test_human_turn_carries_no_memory_write_policy(self):
        """build_turn_context resets the stash each turn — a human turn after a cron turn
        must not inherit the scheduled capture policy."""
        agent = _bare_agent()

        agent._sync_external_memory_for_turn(
            original_user_message="普通提问", final_response="普通回答", interrupted=False,
        )

        assert "memory_write" not in agent._memory_manager.sync_all.call_args.kwargs
