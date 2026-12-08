"""Cron memory knobs: the operator-set recall term and capture policy ride the same pipe as turn_author.

``job["memory_query"]`` replaces the full cron message (hint + time line + previous output +
task book) as the memory recall query — a query that long saturates FTS ranking and its
client-side truncation drops the task book itself, so recall keyed on the message returns the
task book's own echo (2026-12-06 cron recall study). ``job["memory_write"]`` shapes what the
turn leaves behind: ``{"mode": "none"}`` skips capture, ``{"mode": "output_only", "label":
...}`` keeps only the label + assistant output — the 2026-12-06 operator ruling (only the
weekly report persists, and only its output).

Both are operator-written only: NOT ``JOB_DEFINITION_FIELDS`` members, so a shipped
definition that re-merges cannot drop them, and nothing a model writes can set them.
Absent/malformed values leave the historical behavior untouched (full message query, full
capture) — delivery outranks memory hygiene.

Fixture ids/names are synthetic (``teacher-*``): real operator/teacher ids never go into this
public repo — neither in fixtures nor in commit messages (2026-12-08 review I-3 / D1).
"""

from __future__ import annotations

import contextlib
import logging
from unittest.mock import MagicMock, patch

import pytest

from tests.cron.test_scheduler import _run_owned_job

_UNSET = object()


@contextlib.contextmanager
def _run_job_patches(tmp_path):
    """Patch bundle so run_job runs offline; yields ``(fake_db, mock_agent_cls)``.

    Mirrors ``tests/cron/test_cron_turn_author.py::_run_job_patches`` — every patch enters
    through one ExitStack so none can be silently dropped.
    """
    fake_db = MagicMock()
    fake_db.get_compression_tip.side_effect = lambda session_id: session_id
    fake_db.db_path = str(tmp_path / "state.db")
    mock_agent = MagicMock()
    mock_agent.run_conversation.return_value = {"final_response": "ok"}
    base = [
        patch("cron.scheduler._hermes_home", tmp_path),
        patch("cron.scheduler_delivery._resolve_origin", return_value=None),
        patch("hermes_cli.env_loader.load_hermes_dotenv"),
        patch("hermes_cli.env_loader.reset_secret_source_cache"),
        patch("hermes_state_registry.acquire", return_value=fake_db),
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={
                "api_key": "test-key",
                "base_url": "https://example.invalid/v1",
                "provider": "openrouter",
                "api_mode": "chat_completions",
            },
        ),
        patch("run_agent.AIAgent", return_value=mock_agent),
    ]
    with contextlib.ExitStack() as stack:
        entered = [stack.enter_context(cm) for cm in base]
        yield fake_db, entered[-1]


def _job(memory_query=_UNSET, memory_write=_UNSET, turn_author=_UNSET):
    job = {"id": "memory-knob-job", "name": "t", "prompt": "hi"}
    if memory_query is not _UNSET:
        job["memory_query"] = memory_query
    if memory_write is not _UNSET:
        job["memory_write"] = memory_write
    if turn_author is not _UNSET:
        job["turn_author"] = turn_author
    return job


def _kwarg(agent_cls, name):
    return agent_cls.return_value.run_conversation.call_args.kwargs[name]


def _ran_clean(result):
    success, _doc, final, err = result
    assert success is True, err
    assert err is None
    assert final == "ok"


class TestCronMemoryQuery:
    def test_query_replaces_the_message_as_recall_term(self, tmp_path):
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(memory_query="Z-Library 缺书 补搜 入库"), tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_query") == "Z-Library 缺书 补搜 入库"

    def test_query_is_stripped(self, tmp_path):
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(memory_query="  师训平台 活跃教师  \n"), tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_query") == "师训平台 活跃教师"

    @pytest.mark.parametrize("stored", [_UNSET, None], ids=["field-absent", "explicit-null"])
    def test_unset_query_leaves_the_call_unchanged(self, tmp_path, stored):
        """Every job without a recall term keeps ``run_conversation(prompt, task_id=...)``."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(memory_query=stored), tmp_path, fake_db))

        assert "memory_query" not in agent_cls.return_value.run_conversation.call_args.kwargs

    @pytest.mark.parametrize("stored", ["", "   ", "\n", 42, ["教案"], {"q": 1}],
                             ids=["empty", "blank", "newline", "int", "list", "dict"])
    def test_unusable_query_is_dropped_with_a_warning(self, tmp_path, stored, caplog):
        """Recall falls back to the message and the typo is named instead of passing silently."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            _ran_clean(_run_owned_job(_job(memory_query=stored), tmp_path, fake_db))

        assert "memory_query" not in agent_cls.return_value.run_conversation.call_args.kwargs
        warnings = [r for r in caplog.records if r.name == "cron.scheduler" and r.levelno == logging.WARNING]
        assert any("memory-knob-job" in r.getMessage() and "memory_query" in r.getMessage()
                   for r in warnings), [r.getMessage() for r in warnings]

    def test_agent_without_the_parameter_still_runs(self, tmp_path):
        """A third-party/legacy agent ABI must not gain a TypeError from the knob."""
        def run_conversation(prompt, task_id=None):
            return {"final_response": "ok"}

        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            agent_cls.return_value = MagicMock(run_conversation=run_conversation)
            _ran_clean(_run_owned_job(_job(memory_query="教案 教学进度"), tmp_path, fake_db))


class TestCronMemoryWrite:
    def test_none_mode_reaches_run_conversation(self, tmp_path):
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(memory_write={"mode": "none"}), tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_write") == {"mode": "none"}

    def test_output_only_gets_a_default_label_from_the_job_name(self, tmp_path):
        job = _job(memory_write={"mode": "output_only"})
        job["name"] = "教师周报-teacher-f"
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(job, tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_write") == {"mode": "output_only", "label": "[cron] 教师周报-teacher-f"}

    def test_output_only_keeps_an_explicit_label(self, tmp_path):
        job = _job(memory_write={"mode": "output_only", "label": "  [周报] Teacher B 2026-12-06  "})
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(job, tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_write") == {"mode": "output_only", "label": "[周报] Teacher B 2026-12-06"}

    def test_output_only_bad_label_falls_back_to_the_default(self, tmp_path):
        """A label typo must not change the capture policy (dropping the policy would fall
        back to full capture — the echo the policy exists to stop); the label is cosmetics."""
        job = _job(memory_write={"mode": "output_only", "label": 42})
        job["name"] = "教师周报-teacher-e"
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(job, tmp_path, fake_db))

        assert _kwarg(agent_cls, "memory_write") == {"mode": "output_only", "label": "[cron] 教师周报-teacher-e"}

    @pytest.mark.parametrize("stored", [_UNSET, None], ids=["field-absent", "explicit-null"])
    def test_unset_policy_leaves_the_call_unchanged(self, tmp_path, stored):
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(memory_write=stored), tmp_path, fake_db))

        assert "memory_write" not in agent_cls.return_value.run_conversation.call_args.kwargs

    @pytest.mark.parametrize("stored", [
        "none",                      # the mode string alone is not a policy object
        {"mode": "weekly"},          # unknown mode
        42,
        ["none"],
        {},
    ], ids=["bare-string", "unknown-mode", "int", "list", "empty"])
    def test_unusable_policy_is_dropped_with_a_warning(self, tmp_path, stored, caplog):
        """Full capture is the fail-open default; a typo is named instead of silently eating writes."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            _ran_clean(_run_owned_job(_job(memory_write=stored), tmp_path, fake_db))

        assert "memory_write" not in agent_cls.return_value.run_conversation.call_args.kwargs
        warnings = [r for r in caplog.records if r.name == "cron.scheduler" and r.levelno == logging.WARNING]
        assert any("memory-knob-job" in r.getMessage() and "memory_write" in r.getMessage()
                   for r in warnings), [r.getMessage() for r in warnings]

    def test_agent_without_the_parameter_still_runs(self, tmp_path):
        def run_conversation(prompt, task_id=None):
            return {"final_response": "ok"}

        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            agent_cls.return_value = MagicMock(run_conversation=run_conversation)
            _ran_clean(_run_owned_job(_job(memory_write={"mode": "none"}), tmp_path, fake_db))


class TestCronMemoryKnobsCompose:
    def test_query_write_and_author_ride_together(self, tmp_path):
        """A fully-configured job carries all three knobs in one call."""
        job = _job(memory_query="教案 教学进度", memory_write={"mode": "output_only", "label": "[周报] ggtms"})
        job["turn_author"] = {"id": "ggtms", "name": "ggtms"}
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(job, tmp_path, fake_db))

        kwargs = agent_cls.return_value.run_conversation.call_args.kwargs
        assert kwargs["turn_author"]["id"] == "ggtms"
        assert kwargs["memory_query"] == "教案 教学进度"
        assert kwargs["memory_write"] == {"mode": "output_only", "label": "[周报] ggtms"}


class TestAgentAbiDropIsNamed:
    def test_knob_set_but_agent_without_the_kwarg_warns(self, tmp_path, caplog):
        """A knob the agent ABI doesn't accept must not be dropped silently: probe-False
        used to be invisible, which is how the 2026-12-06/07 facade regression hid for
        ~18h (fail-open full capture / whole-message recall, nothing in the log).
        All three operator knobs are exercised — silencing turn_author's warning alone
        used to survive the whole suite (12-08 review N-7: its consequences are the
        heaviest — mixed-persona reads + turn-tail sync 400)."""
        def run_conversation(prompt, task_id=None):
            return {"final_response": "ok"}

        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            agent_cls.return_value = MagicMock(run_conversation=run_conversation)
            _ran_clean(_run_owned_job(
                _job(turn_author={"id": "cron:owner", "name": "Owner"},
                     memory_query="教案 教学进度", memory_write={"mode": "none"}),
                tmp_path, fake_db))

        warnings = [r for r in caplog.records
                    if r.name == "cron.scheduler" and r.levelno == logging.WARNING]
        for knob in ("turn_author", "memory_query", "memory_write"):
            assert any(knob in r.getMessage() and "DROPPED" in r.getMessage()
                       for r in warnings), knob

    def test_accepted_knob_emits_no_drop_warning(self, tmp_path, caplog):
        """A knob the agent accepts rides along quietly (the drop warning is only for
        probe-False, not noise on every configured job)."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            _ran_clean(_run_owned_job(
                _job(memory_query="教案 教学进度", memory_write={"mode": "none"}),
                tmp_path, fake_db))

        warnings = [r for r in caplog.records
                    if r.name == "cron.scheduler" and r.levelno == logging.WARNING]
        assert not [r for r in warnings if "DROPPED" in r.getMessage()]


class TestJobDefinitionFieldsUntouched:
    def test_memory_knobs_are_not_authored_fields(self):
        """Not JOB_DEFINITION_FIELDS members: a shipped definition that re-merges cannot drop
        them from a live store, and create_job's fixed field list keeps a model from setting them."""
        from cron.job_definition import JOB_DEFINITION_FIELDS

        assert "memory_query" not in JOB_DEFINITION_FIELDS
        assert "memory_write" not in JOB_DEFINITION_FIELDS


class TestPublicRunConversationAbi:
    """The scheduler gates every knob on ``_accepts_keyword(agent.run_conversation, ...)`` —
    the PUBLIC entry, ``TurnFacadeMixin.run_conversation``, not the internal loop. A stub whose
    signature carries the knobs passes all the tests above while the real facade silently drops
    them (2026-12-07 live: the facade had ``turn_author`` but not ``memory_query``/``memory_write``,
    so both knobs fell off and both 04:10/05:00 runs failed open into full capture). Pin the
    probe's actual view of the real public method.
    """

    def test_public_run_conversation_declares_every_operator_knob(self):
        from agent.interrupt_compat import _accepts_keyword
        from agent.turn_facade import TurnFacadeMixin

        for knob in ("turn_author", "memory_query", "memory_write"):
            assert _accepts_keyword(TurnFacadeMixin.run_conversation, knob), (
                f"the public run_conversation facade no longer declares {knob!r}; the scheduler's "
                "ABI probe would silently drop the knob and the turn fails open (full capture, "
                "whole-message recall)"
            )
