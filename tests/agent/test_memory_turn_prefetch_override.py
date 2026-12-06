"""The scheduled turn's dedicated recall term (``job["memory_query"]``) replaces the full
cron message as the memory prefetch query.

A cron message (hint + time line + previous output + task book) saturates FTS ranking and
its client-side truncation drops the task book itself, so recall keyed on it returns the
task book's own echo (2026-12-06 cron recall study). These tests pin the
``_memory_turn_start_and_prefetch`` seam directly: the override reaches
``prefetch_all`` (and ``on_turn_start``) verbatim; with no override the historical
message-derived query is kept.
"""
from unittest.mock import MagicMock

import pytest

from agent.turn_context import _memory_turn_start_and_prefetch

CRON_MESSAGE = (
    "[IMPORTANT: You are running as a scheduled cron job. DELIVERY: …] 2026-12-07 04:10\n"
    "Your previous run's output: …\n缺书自动补搜任务书：Z-Library 检索、额度轮转……"
)


def _bare_agent():
    agent = MagicMock()
    agent._memory_manager.prefetch_all.return_value = ""  # skips the recall-indicator path
    return agent


class TestMemoryPrefetchOverride:
    def test_override_replaces_the_message_as_query(self):
        agent = _bare_agent()
        _memory_turn_start_and_prefetch(
            agent, CRON_MESSAGE, None, "", memory_query="Z-Library 缺书 补搜 入库",
        )
        assert agent._memory_manager.prefetch_all.call_args.args[0] == "Z-Library 缺书 补搜 入库"
        assert agent._memory_manager.on_turn_start.call_args.args[1] == "Z-Library 缺书 补搜 入库"

    def test_override_is_stripped(self):
        agent = _bare_agent()
        _memory_turn_start_and_prefetch(agent, CRON_MESSAGE, None, "", memory_query="  教案 教学进度 \n")
        assert agent._memory_manager.prefetch_all.call_args.args[0] == "教案 教学进度"

    def test_no_override_keeps_the_message_derived_query(self):
        agent = _bare_agent()
        _memory_turn_start_and_prefetch(agent, CRON_MESSAGE, None, "")
        assert agent._memory_manager.prefetch_all.call_args.args[0] == CRON_MESSAGE

    @pytest.mark.parametrize("bad", ["", "   ", None, 42], ids=["empty", "blank", "none", "int"])
    def test_unusable_override_falls_back_to_the_message(self, bad):
        agent = _bare_agent()
        _memory_turn_start_and_prefetch(agent, CRON_MESSAGE, None, "", memory_query=bad)
        assert agent._memory_manager.prefetch_all.call_args.args[0] == CRON_MESSAGE
