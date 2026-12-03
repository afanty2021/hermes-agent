"""Transient rate-limit (bigmodel 1302) retry-before-fallback policy.

Production 2026-12-03 18:23 (wecom clip turn): the primary glm-5.3-flash hit a
429/1302 account-frequency throttle; the eager-fallback gate switched the turn to
the local fallback model immediately, which in turn triggered a pre-API context
compression (131,072-window fallback model vs 204,800 primary) that irreversibly
compacted 83 history messages into 7. While 1302 throttles usually clear within
seconds (in that incident the auxiliary channel's retry succeeded after 1.35s),
longer throttles can occur, so retries remain bounded by ``max_retries``.

With ``fallback.rate_limit_primary_retries: N`` set (opt-in, default 0 = current
eager behavior), a 1302-tagged rate limit first rides N retries on the primary
via the normal backoff path before the fallback chain is engaged. Only the
structured string code ``"1302"`` gets this treatment — 1308 usage-window
exhaustion and other providers' 429s keep the immediate switch.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from run_agent import AIAgent


def _make_tool_defs():
    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "search",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def _make_agent_with_fallback(fb_chain):
    """Build a minimal AIAgent with the given fallback chain configured."""
    with (
        patch("model_tools.get_tool_definitions", return_value=_make_tool_defs()),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="primary-key-abcdef12",
            base_url="https://open.bigmodel.cn/api/coding/paas/v4",
            provider="zai-coding-cn",
            model="glm-5.3-flash",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fb_chain,
        )
        agent.client = MagicMock()
        return agent


def _mock_response(content: str):
    msg = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="fallback/model", usage=None)


class BigmodelRateLimitError(Exception):
    """429 carrying bigmodel's structured 1302 frequency-throttle body."""

    status_code = 429

    def __init__(self, headers=None):
        super().__init__(
            "Error code: 429 - {'error': {'code': '1302', "
            "'message': '您的账户已达到速率限制，请您控制请求频率'}}"
        )
        self.response = SimpleNamespace(headers=headers or {})
        self.body = {
            "error": {
                "code": "1302",
                "message": "您的账户已达到速率限制，请您控制请求频率",
            }
        }


class Bigmodel1305With1302WordingError(Exception):
    """429 carrying 1302's Chinese wording but a different structured code."""

    status_code = 429

    def __init__(self):
        super().__init__(
            "Error code: 429 - {'error': {'code': '1305', "
            "'message': '您的账户已达到速率限制，请您控制请求频率'}}"
        )
        self.response = SimpleNamespace(headers={})
        self.body = {
            "error": {
                "code": "1305",
                "message": "您的账户已达到速率限制，请您控制请求频率",
            }
        }


class GenericRateLimitError(Exception):
    """429 with no structured code — other providers' shape."""

    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.response = SimpleNamespace(headers={})
        self.body = {"error": {"message": "Rate limit exceeded, please slow down."}}


def _run_with_errors(
    agent,
    error_cls,
    fail_times,
    knob,
    max_retries=3,
    *,
    error_factory=None,
    config_patch=None,
    record_waits=None,
):
    """Drive run_conversation against a stubbed API call that raises ``error_cls``
    for the first ``fail_times`` calls made **on the primary model**; calls on any
    other route (the fallback chain) succeed immediately."""
    calls = []
    primary_failures = [0]

    def fake_api_call(api_kwargs):
        calls.append((agent.provider, agent.model))
        if agent.model == "glm-5.3-flash" and primary_failures[0] < fail_times:
            idx = primary_failures[0]
            primary_failures[0] += 1
            if error_factory is not None:
                raise error_factory(idx)
            raise error_cls()
        return _mock_response("ok")

    mock_fb_client = MagicMock()
    mock_fb_client.api_key = "primary-key-abcdef12"
    mock_fb_client.base_url = "https://open.bigmodel.cn/api/coding/paas/v4"
    mock_fb_client._custom_headers = None
    mock_fb_client.default_headers = None

    cfg_mock = config_patch if config_patch is not None else MagicMock(
        return_value={"fallback": {"rate_limit_primary_retries": knob}}
    )

    def _fake_sleep(agent_arg, wait_time, *args, **kwargs):
        if record_waits is not None:
            record_waits.append(wait_time)
        return None

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.turn_api_error.interruptible_backoff_sleep", side_effect=_fake_sleep),
        patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_fb_client, "glm-4.7"),
        ),
        patch(
            "hermes_cli.model_normalize.normalize_model_for_provider",
            side_effect=lambda m, p: m,
        ),
        patch("agent.model_metadata.get_model_context_length", return_value=200000),
        patch("hermes_cli.config.load_config_readonly", cfg_mock),
    ):
        agent._api_max_retries = max_retries
        result = agent.run_conversation("hello")
    return result, calls


def _make_zai_entry(entry_id: str, token: str, priority: int = 0) -> PooledCredential:
    return PooledCredential.from_dict(
        "zai-coding-cn",
        {
            "id": entry_id,
            "label": f"zai-{entry_id}",
            "auth_type": "api_key",
            "priority": priority,
            "access_token": token,
            "base_url": "https://open.bigmodel.cn/api/coding/paas/v4",
            "source": "manual",
        },
    )


_FB_CHAIN = [
    {
        "provider": "zai-coding-cn",
        "model": "glm-4.7",
        "base_url": "https://open.bigmodel.cn/api/coding/paas/v4",
    }
]


class TestTransientRateLimitRetriesPrimaryBeforeFallback:
    def test_knob_zero_keeps_eager_fallback(self):
        """knob=0 (default): a 1302 on the first failure still switches immediately —
        regression nail for the current eager-fallback behavior."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=0)
        assert result["completed"] is True
        # First call fails on the primary, the very next call is already the fallback.
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")
        assert agent._fallback_activated is True

    def test_knob_two_retries_primary_before_fallback(self):
        """knob=2: failures 1-2 stay on the primary (normal backoff path); the
        fallback chain engages only once the retry budget is spent."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=2)
        assert result["completed"] is True
        assert calls[:3] == [("zai-coding-cn", "glm-5.3-flash")] * 3
        assert calls[3] == ("zai-coding-cn", "glm-4.7")
        assert agent._fallback_activated is True

    def test_knob_two_primary_recovery_within_budget(self):
        """knob=2, throttle clears on the first retry: no fallback at all — the
        production 18:23 outcome this policy exists to produce."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=1, knob=2)
        assert result["completed"] is True
        assert calls == [("zai-coding-cn", "glm-5.3-flash")] * 2
        assert agent._fallback_activated is False
        assert agent.model == "glm-5.3-flash"

    def test_knob_two_generic_rate_limit_still_eager(self):
        """knob=2: a plain 429 without the 1302 code keeps the immediate switch —
        the retry-first treatment is scoped to the structured transient code."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, GenericRateLimitError, fail_times=99, knob=2)
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")
        assert agent._fallback_activated is True

    def test_non_1302_code_with_1302_wording_stays_eager(self):
        """M9 e2e pin: message phrasing alone never enables retry-first when the
        structured code is not '1302'."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, Bigmodel1305With1302WordingError, fail_times=99, knob=2)
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")
        assert agent._fallback_activated is True

    def test_transient_ride_logs_signature_on_module_logger(self, caplog):
        """M7/m5 pin: each primary ride emits exactly one INFO record on the
        agent.conversation_loop module logger naming both the failed attempt and
        the fallback threshold."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
            result, _ = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=2)
        assert result["completed"] is True
        sig_records = [
            r for r in caplog.records
            if r.name == "agent.conversation_loop"
            and "Transient rate limit (bigmodel 1302): retrying primary before fallback" in r.getMessage()
        ]
        assert len(sig_records) == 2
        assert "(failed attempt 1; fallback on attempt 3)" in sig_records[0].getMessage()
        assert "(failed attempt 2; fallback on attempt 3)" in sig_records[1].getMessage()

    def test_knob_exceeding_max_retries_caps_at_budget(self):
        """knob=5, max_retries=3: threshold caps at max_retries so the eager
        fallback gate fires on attempt 3 instead of falling through to exhaustion."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        statuses: list[str] = []
        orig_buffer = agent._buffer_diagnostic_status

        def _capture_status(msg: str):
            statuses.append(msg)
            return orig_buffer(msg)

        with patch.object(agent, "_buffer_diagnostic_status", side_effect=_capture_status):
            result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=5, max_retries=3)
        assert result["completed"] is True
        assert calls[:3] == [("zai-coding-cn", "glm-5.3-flash")] * 3
        assert calls[3] == ("zai-coding-cn", "glm-4.7")
        assert any("Rate limited — switching to fallback provider" in s for s in statuses)
        assert not any("Max retries" in s for s in statuses)

    def test_knob_two_with_max_retries_one_switches_immediately(self):
        """max_retries=1 leaves zero retry room: fallback fires on attempt 1."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=2, max_retries=1)
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")

    def test_transport_failure_before_1302_counts_toward_threshold(self):
        """Attempt 1 transport error + attempts 2-3 1302 with knob=2, max_retries=3:
        attempt 2 rides once, attempt 3 switches to fallback."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        seq = [TimeoutError("connection timed out"), BigmodelRateLimitError(), BigmodelRateLimitError()]
        result, calls = _run_with_errors(
            agent,
            BigmodelRateLimitError,
            fail_times=3,
            knob=2,
            max_retries=3,
            error_factory=lambda i: seq[i],
        )
        assert result["completed"] is True
        assert calls[:3] == [("zai-coding-cn", "glm-5.3-flash")] * 3
        assert calls[3] == ("zai-coding-cn", "glm-4.7")

    @pytest.mark.parametrize("dirty_knob", [-1, -100, "abc", None, [2], True])
    def test_dirty_knob_values_default_to_eager(self, dirty_knob):
        """Negative, non-numeric, boolean, or container knob values clamp to 0."""
        from agent.turn_recovery import _rate_limit_primary_retries

        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"fallback": {"rate_limit_primary_retries": dirty_knob}},
        ):
            assert _rate_limit_primary_retries() == 0

        agent = _make_agent_with_fallback(_FB_CHAIN)
        result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=dirty_knob)
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")

    def test_config_read_oserror_falls_back_to_eager_without_crashing(self):
        """m1 pin: OSError from load_config_readonly must degrade cleanly to 0."""
        from agent.turn_recovery import _rate_limit_primary_retries

        with patch("hermes_cli.config.load_config_readonly", side_effect=OSError("disk error")):
            assert _rate_limit_primary_retries() == 0

        # Also verify end-to-end: an OSError raised when the API error is routed
        # degrades to eager fallback instead of aborting the turn.
        agent = _make_agent_with_fallback(_FB_CHAIN)
        fail_config = [False]

        def _cfg():
            if fail_config[0]:
                raise OSError("config unreadable")
            return {"fallback": {"rate_limit_primary_retries": 2}}

        def _err(_idx):
            fail_config[0] = True
            return BigmodelRateLimitError()

        result, calls = _run_with_errors(
            agent,
            BigmodelRateLimitError,
            fail_times=99,
            knob=2,
            error_factory=_err,
            config_patch=MagicMock(side_effect=_cfg),
        )
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")

    def test_non_transient_error_does_not_read_config(self):
        """m1 pin: _rate_limit_primary_retries is only consulted on transient
        rate-limit paths, never on unrelated errors."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        with patch("agent.turn_recovery._rate_limit_primary_retries", return_value=2) as spy:
            result, _ = _run_with_errors(agent, GenericRateLimitError, fail_times=99, knob=2)
        assert result["completed"] is True
        assert spy.call_count == 0

    def test_knob_hot_reads_between_turns(self):
        """Changing the config return value between turns in the same process takes
        effect immediately without restarting."""
        state = {"knob": 0}
        cfg_mock = MagicMock(side_effect=lambda: {"fallback": {"rate_limit_primary_retries": state["knob"]}})

        agent1 = _make_agent_with_fallback(_FB_CHAIN)
        _, calls1 = _run_with_errors(agent1, BigmodelRateLimitError, fail_times=1, knob=0, config_patch=cfg_mock)
        assert calls1[:2] == [("zai-coding-cn", "glm-5.3-flash"), ("zai-coding-cn", "glm-4.7")]

        state["knob"] = 2
        agent2 = _make_agent_with_fallback(_FB_CHAIN)
        _, calls2 = _run_with_errors(agent2, BigmodelRateLimitError, fail_times=1, knob=2, config_patch=cfg_mock)
        assert calls2 == [("zai-coding-cn", "glm-5.3-flash")] * 2
        assert agent2._fallback_activated is False

    def test_single_entry_pool_not_marked_exhausted_during_transient_ride(self, monkeypatch, tmp_path):
        """m3 pin: a single-entry zai-coding-cn pool has nothing to rotate to; riding
        1302 retries must not bench the sole credential on disk for 60s."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        entry = _make_zai_entry("sole-0001", "primary-key-abcdef12", priority=0)
        pool = CredentialPool("zai-coding-cn", [entry])
        selected = pool.select()
        assert selected is not None and selected.id == "sole-0001"
        agent = _make_agent_with_fallback(_FB_CHAIN)
        agent._credential_pool = pool
        agent._credential_pool_entry_id = selected.id
        agent.api_key = selected.runtime_api_key

        with patch.object(pool, "_persist") as persist_mock:
            result, calls = _run_with_errors(agent, BigmodelRateLimitError, fail_times=99, knob=2)
        assert result["completed"] is True
        assert calls[:3] == [("zai-coding-cn", "glm-5.3-flash")] * 3
        assert calls[3] == ("zai-coding-cn", "glm-4.7")
        assert pool.entries()[0].last_status != "exhausted"
        assert pool.select() is not None
        assert persist_mock.call_count == 0

    def test_multi_entry_pool_still_rotates_on_1302(self, monkeypatch, tmp_path):
        """m3 control: when a second credential exists in the pool, rotation still
        engages on the 2nd 1302 and recovers on the primary without falling back."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        entry1 = _make_zai_entry("key-0001", "primary-key-abcdef12", priority=0)
        entry2 = _make_zai_entry("key-0002", "backup-key-99999999", priority=1)
        pool = CredentialPool("zai-coding-cn", [entry1, entry2])
        selected = pool.select()
        assert selected is not None and selected.id == "key-0001"
        agent = _make_agent_with_fallback(_FB_CHAIN)
        agent._credential_pool = pool
        agent._credential_pool_entry_id = selected.id
        agent.api_key = selected.runtime_api_key

        calls = []

        def fake_api_call(api_kwargs):
            calls.append((agent.provider, agent.model, agent.api_key))
            if agent.api_key == "primary-key-abcdef12":
                raise BigmodelRateLimitError()
            return _mock_response("ok")

        with (
            patch.object(pool, "_persist"),
            patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.turn_api_error.interruptible_backoff_sleep", return_value=None),
            patch("agent.model_metadata.get_model_context_length", return_value=200000),
            patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"fallback": {"rate_limit_primary_retries": 2}},
            ),
        ):
            agent._api_max_retries = 3
            result = agent.run_conversation("hello")
        assert result["completed"] is True
        assert agent._fallback_activated is False
        assert agent.api_key == "backup-key-99999999"
        assert pool.entries()[0].last_status == "exhausted"
        assert calls[-1] == ("zai-coding-cn", "glm-5.3-flash", "backup-key-99999999")

    def test_1302_with_long_retry_after_skips_transient_ride(self):
        """m4 pin: when a 1302 response explicitly asks to wait longer than the
        short-ride ceiling (10s), skip transient retries and engage fallback."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        waits: list[float] = []
        result, calls = _run_with_errors(
            agent,
            BigmodelRateLimitError,
            fail_times=99,
            knob=2,
            error_factory=lambda _: BigmodelRateLimitError(headers={"Retry-After": "30"}),
            record_waits=waits,
        )
        assert result["completed"] is True
        assert calls[0] == ("zai-coding-cn", "glm-5.3-flash")
        assert calls[1] == ("zai-coding-cn", "glm-4.7")
        assert waits == []

    def test_1302_with_short_retry_after_still_rides(self):
        """m4 control: a short Retry-After (<= 10s) still rides the primary retry."""
        agent = _make_agent_with_fallback(_FB_CHAIN)
        waits: list[float] = []
        result, calls = _run_with_errors(
            agent,
            BigmodelRateLimitError,
            fail_times=1,
            knob=2,
            error_factory=lambda _: BigmodelRateLimitError(headers={"Retry-After": "3"}),
            record_waits=waits,
        )
        assert result["completed"] is True
        assert calls == [("zai-coding-cn", "glm-5.3-flash")] * 2
        assert agent._fallback_activated is False
        assert waits == [3.0]

    def test_web_schema_exposes_rate_limit_primary_retries_description(self):
        """m7 pin: web config schema carries a real description for the knob."""
        from hermes_cli.web_server_config import CONFIG_SCHEMA

        entry = CONFIG_SCHEMA["fallback.rate_limit_primary_retries"]
        assert entry["type"] == "number"
        assert entry["category"] == "agent"
        assert "1302" in entry["description"]
        assert entry["description"] != "Fallback → Rate Limit Primary Retries"
