"""Transient rate-limit (bigmodel 1302) retry-before-fallback policy.

Production 2026-12-03 18:23 (wecom clip turn): the primary glm-5.3-flash hit a
429/1302 account-frequency throttle; the eager-fallback gate switched the turn to
the local fallback model immediately, which in turn triggered a pre-API context
compression (131,072-window fallback model vs 204,800 primary) that irreversibly
compacted 83 history messages into 7. The auxiliary channel's own 429 handling
shows the throttle recovers within seconds (retry succeeded after 1.35s).

With ``fallback.rate_limit_primary_retries: N`` set (opt-in, default 0 = current
eager behavior), a 1302-tagged rate limit first rides N retries on the primary
via the normal backoff path before the fallback chain is engaged. Only the
structured 1302 code gets this treatment — 1308 usage-window exhaustion and
other providers' 429s keep the immediate switch.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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

    def __init__(self):
        super().__init__(
            "Error code: 429 - {'error': {'code': '1302', "
            "'message': '您的账户已达到速率限制，请您控制请求频率'}}"
        )
        self.response = SimpleNamespace(headers={})
        self.body = {
            "error": {
                "code": "1302",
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


def _run_with_errors(agent, error_cls, fail_times, knob, max_retries=3):
    """Drive run_conversation against a stubbed API call that raises ``error_cls``
    for the first ``fail_times`` calls made **on the primary model**; calls on any
    other route (the fallback chain) succeed immediately."""
    calls = []
    primary_failures = [0]

    def fake_api_call(api_kwargs):
        calls.append((agent.provider, agent.model))
        if agent.model == "glm-5.3-flash" and primary_failures[0] < fail_times:
            primary_failures[0] += 1
            raise error_cls()
        return _mock_response("ok")

    mock_fb_client = MagicMock()
    mock_fb_client.api_key = "primary-key-abcdef12"
    mock_fb_client.base_url = "https://open.bigmodel.cn/api/coding/paas/v4"
    mock_fb_client._custom_headers = None
    mock_fb_client.default_headers = None

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.agent_runtime_helpers.time.sleep"),
        patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_fb_client, "glm-4.7"),
        ),
        patch(
            "hermes_cli.model_normalize.normalize_model_for_provider",
            side_effect=lambda m, p: m,
        ),
        patch("agent.model_metadata.get_model_context_length", return_value=200000),
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"fallback": {"rate_limit_primary_retries": knob}},
        ),
    ):
        agent._api_max_retries = max_retries
        result = agent.run_conversation("hello")
    return result, calls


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
