"""Cron ``turn_author``: the identity a scheduled turn runs as, pinned by the operator.

A cron fire has no platform sender, so memory providers attributed every scheduled turn to
nobody (``tests/cron/test_cron_memory_contract.py``: cron loads and updates persistent memory
like every other agent). An operator may pin an author on the job record — the
``agent/turn_author.py`` shape ``{"id", "name", "is_bot"}`` — and the scheduler hands it to
``run_conversation`` the same way the gateway does for a platform turn.

Operator-only on purpose: ``create_job`` and the model-facing cron tool build job records from
fixed field lists, so nothing a model writes can set it. It is deliberately NOT a
``JOB_DEFINITION_FIELDS`` member: a shipped definition that re-merges must not drop the pin.

Fixture ids are synthetic (``teacher-*``): real operator/teacher ids never go into this public
repo — neither in fixtures nor in commit messages (2026-12-08 review I-3 / D1).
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

    Mirrors ``tests/cron/test_cron_memory_contract.py::_run_job_patches`` — every patch enters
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


def _job(turn_author=_UNSET):
    job = {"id": "turn-author-job", "name": "t", "prompt": "hi"}
    if turn_author is not _UNSET:
        job["turn_author"] = turn_author
    return job


def _turn_author_kwarg(agent_cls):
    """The ``turn_author`` the scheduler passed to ``run_conversation``; ``KeyError`` when it passed none."""
    return agent_cls.return_value.run_conversation.call_args.kwargs["turn_author"]


def _ran_clean(result):
    success, _doc, final, err = result
    assert success is True, err
    assert err is None
    assert final == "ok"


class TestCronTurnAuthorPinned:
    def test_declared_author_reaches_run_conversation_normalized(self, tmp_path):
        job = _job({"id": "HuangZhengBo", "name": "HuangZhengBo"})
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(job, tmp_path, fake_db))

        # Positional prompt and task_id are untouched; the author rides as the gateway's kwarg.
        call = agent_cls.return_value.run_conversation.call_args
        assert call.args[0] and call.kwargs["task_id"]
        assert _turn_author_kwarg(agent_cls) == {
            "id": "HuangZhengBo", "name": "HuangZhengBo", "is_bot": False}

    def test_declared_author_without_name_still_carries_the_id(self, tmp_path):
        """Memory attribution keys on ``id`` alone; ``name`` is optional on the pin."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job({"id": "teacher-f"}), tmp_path, fake_db))

        assert _turn_author_kwarg(agent_cls) == {"id": "teacher-f", "name": None, "is_bot": False}

    def test_author_survives_the_worker_thread_boundary(self, tmp_path):
        """The turn runs on a pool thread under ``copy_context``; the pin must not be lost there."""
        seen = {}

        def run_conversation(prompt, task_id=None, turn_author=None):
            seen.update(task_id=task_id, turn_author=turn_author)
            return {"final_response": "ok"}

        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            agent_cls.return_value = MagicMock(run_conversation=run_conversation)
            _ran_clean(_run_owned_job(_job({"id": "teacher-e", "name": "Teacher E"}), tmp_path, fake_db))

        assert seen == {"task_id": seen["task_id"],
                        "turn_author": {"id": "teacher-e", "name": "Teacher E", "is_bot": False}}
        assert seen["task_id"]


class TestCronTurnAuthorAbsent:
    @pytest.mark.parametrize("stored", [_UNSET, None], ids=["field-absent", "explicit-null"])
    def test_no_pin_leaves_the_call_unchanged(self, tmp_path, stored):
        """Every job that pins nothing keeps the historical ``run_conversation(prompt, task_id=...)``."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            _ran_clean(_run_owned_job(_job(stored), tmp_path, fake_db))

        assert set(agent_cls.return_value.run_conversation.call_args.kwargs) == {"task_id"}

    def test_agent_without_the_parameter_still_runs(self, tmp_path):
        """A third-party/legacy agent ABI must not gain a TypeError from the pin."""
        def run_conversation(prompt, task_id=None):
            return {"final_response": "ok"}

        with _run_job_patches(tmp_path) as (fake_db, agent_cls):
            agent_cls.return_value = MagicMock(run_conversation=run_conversation)
            _ran_clean(_run_owned_job(_job({"id": "teacher-g"}), tmp_path, fake_db))


class TestCronTurnAuthorMalformed:
    @pytest.mark.parametrize("stored", [
        {"name": "NoId"},      # a bare name parses, but nothing can be attributed by it
        {"id": "   "},
        {"id": "\x00\x01"},      # control-only id: _clean_text leaves nothing
        "not json",
        42,
        ["teacher-f"],
        {},
    ], ids=["no-id", "blank-id", "control-only-id", "non-json-string", "int", "list", "empty"])
    def test_unparseable_pin_is_dropped_with_a_warning(self, tmp_path, stored, caplog):
        """Delivery outranks attribution: the job still runs, but a typo is named instead of
        passing silently for a week."""
        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            _ran_clean(_run_owned_job(_job(stored), tmp_path, fake_db))

        assert "turn_author" not in agent_cls.return_value.run_conversation.call_args.kwargs
        warnings = [r for r in caplog.records if r.name == "cron.scheduler" and r.levelno == logging.WARNING]
        assert any("turn-author-job" in r.getMessage() and "turn_author" in r.getMessage()
                   for r in warnings), [r.getMessage() for r in warnings]

    def test_a_valid_pin_emits_no_warning(self, tmp_path, caplog):
        with _run_job_patches(tmp_path) as (fake_db, agent_cls), \
                caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            _ran_clean(_run_owned_job(_job({"id": "teacher-b", "name": "Teacher B"}), tmp_path, fake_db))

        assert _turn_author_kwarg(agent_cls)["id"] == "teacher-b"
        assert not [r for r in caplog.records if "turn_author" in r.getMessage()]
