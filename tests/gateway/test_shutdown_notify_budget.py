"""Regression tests: the shutdown-notification phase must not hang past the watchdog leash.

`GatewayRunner._stop_begin_teardown()` used to await `_notify_active_sessions_of_shutdown()`
unbounded, and `_stop_interrupt_cron_work()` awaited `_notify_interrupted_cron_jobs()` unbounded.
Both send through the adapters' transports — a websocket round-trip on top of a possible reconnect
whose ``ws_connect`` has no total timeout — so a half-dead network (proxy/TUN mid-flip, black-holed
TCP) stalls shutdown far past the thread-watchdog leash. Observed 2026-12-01: the watchdog fired at
23s with the notify phase hung and every activity counter at zero.

The adapter teardowns already bound themselves via `_bounded_adapter_teardown`
(HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT); the notification phase now gets the same
detach-on-deadline treatment under HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT (default 5s).
"""

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from gateway.run import GatewayRunner


@pytest.fixture
def bare_runner():
    """A GatewayRunner shell that only needs the bounded-notify helpers."""
    return object.__new__(GatewayRunner)


@pytest.mark.asyncio
async def test_notify_budget_detaches_hanging_send(bare_runner, monkeypatch, caplog):
    """A wedged notification phase must return within the budget and log the overrun."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "0.01")

    async def hang():
        await asyncio.sleep(0.3)

    bare_runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=hang)
    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        await asyncio.wait_for(bare_runner._notify_active_sessions_bounded(), timeout=2.0)
    assert any("exceeded the" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_notify_fast_path_completes_without_warning(bare_runner, monkeypatch, caplog):
    """A send that finishes in time passes through untouched — no overrun warning."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "5")
    bare_runner._notify_active_sessions_of_shutdown = AsyncMock(return_value=None)
    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        await bare_runner._notify_active_sessions_bounded()
    assert not any("exceeded the" in r.message for r in caplog.records)
    bare_runner._notify_active_sessions_of_shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_notify_budget_survives_cancellation_swallowing_send(bare_runner, monkeypatch):
    """A send that swallows CancelledError cannot stall the bounded call: the deadline detaches it.

    asyncio.wait_for would wait forever on such a child; the detach-on-deadline bound must not."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "0.01")

    async def swallow_and_hang():
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            await asyncio.sleep(0.3)

    bare_runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=swallow_and_hang)
    await asyncio.wait_for(bare_runner._notify_active_sessions_bounded(), timeout=2.0)


@pytest.mark.asyncio
async def test_cron_notice_budget_detaches_hanging_send(bare_runner, monkeypatch, caplog):
    """Interrupted-cron notices ride the same transports and get the same bound."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "0.01")

    async def hang(*args):
        await asyncio.sleep(0.3)

    bare_runner._notify_interrupted_cron_jobs = AsyncMock(side_effect=hang)
    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        await asyncio.wait_for(
            bare_runner._notify_interrupted_cron_jobs_bounded(["job-1"]), timeout=2.0
        )
    assert any("budget" in r.message for r in caplog.records)
    bare_runner._notify_interrupted_cron_jobs.assert_awaited_once_with(["job-1"])


@pytest.mark.asyncio
async def test_notify_phase_crash_is_swallowed(bare_runner, monkeypatch, caplog):
    """A crashing notification phase is best-effort: logged at debug, never breaks stop()."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "5")
    bare_runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=RuntimeError("boom"))
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        await asyncio.wait_for(bare_runner._notify_active_sessions_bounded(), timeout=2.0)
    assert any("raised" in r.message for r in caplog.records)
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


def test_notify_budget_env_override_and_default(bare_runner, monkeypatch):
    """Budget resolves from HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT, else the 5s default."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "3")
    assert bare_runner._shutdown_notify_budget_secs() == 3.0
    monkeypatch.delenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT")
    assert bare_runner._shutdown_notify_budget_secs() == 5.0
    for bad in ("junk", "nan", "inf", "-inf", "-1", ""):
        monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", bad)
        assert bare_runner._shutdown_notify_budget_secs() == 5.0, f"bad={bad!r} should fall back to default"
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "0")
    assert bare_runner._shutdown_notify_budget_secs() == 0.0


@pytest.mark.asyncio
async def test_notify_budget_shared_across_active_and_cron_phases(bare_runner, monkeypatch, caplog):
    """Active-session and interrupted-cron notices share ONE budget via _StopContext:
    once the first phase exhausts the budget, the second skips instead of spending another full window."""
    monkeypatch.setenv("HERMES_GATEWAY_SHUTDOWN_NOTIFY_TIMEOUT", "0.02")
    ctx = GatewayRunner._StopContext(deferred_count=lambda: 0)

    async def hang(*_args):
        await asyncio.sleep(0.3)

    bare_runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=hang)
    bare_runner._notify_interrupted_cron_jobs = AsyncMock(side_effect=hang)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        await asyncio.wait_for(bare_runner._notify_active_sessions_bounded(ctx), timeout=2.0)
        await asyncio.wait_for(bare_runner._notify_interrupted_cron_jobs_bounded(["job-1"], ctx), timeout=2.0)

    bare_runner._notify_active_sessions_of_shutdown.assert_awaited_once()
    bare_runner._notify_interrupted_cron_jobs.assert_not_awaited()
    assert any("exhausted" in r.message for r in caplog.records)
