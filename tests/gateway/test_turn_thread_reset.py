"""reset_reused_thread_state must tolerate a partially imported module.

The gateway defers the first import of ``tools.terminal_tool_sudo`` / ``tools.interrupt``
to first use (tools/environments/base.py, terminal_tool_result.py, session_sudo_prompt.py,
...), and a worker parking (turn_executor._park) while that import is still executing reads
a half-built module via ``sys.modules.get`` — which takes no import lock. 2026-12-02 08:00
cron turn: the resulting AttributeError retired the worker, even though a module that is
still mid-import holds no per-thread state to clear at all.

A half-built module can also be part way through its assignments —
tools/terminal_tool_sudo.py binds ``_sudo_password_cache`` on one line and the lock on the
next — so each attribute is checked independently and any missing one means "nothing to
clear yet" (2026-12-02 recent-changes review M-5 nails).
"""
import sys
import threading
import types
from unittest.mock import Mock

from gateway.turn_thread_reset import reset_reused_thread_state


def test_partially_imported_sudo_module_is_skipped_not_fatal(monkeypatch):
    partial = types.ModuleType("tools.terminal_tool_sudo")  # as if its body is still executing
    monkeypatch.setitem(sys.modules, "tools.terminal_tool_sudo", partial)
    # used to raise AttributeError: partially initialized module ... _sudo_password_cache_lock
    reset_reused_thread_state()


def test_partially_imported_interrupt_module_is_skipped_not_fatal(monkeypatch):
    partial = types.ModuleType("tools.interrupt")
    monkeypatch.setitem(sys.modules, "tools.interrupt", partial)
    # same-shaped hazard: set_interrupt is also reached through a lazy first import
    reset_reused_thread_state()


def test_sudo_module_mid_assignment_cache_without_lock_is_skipped(monkeypatch):
    # terminal_tool_sudo.py binds _sudo_password_cache (:27) before its lock (:28):
    # a worker parking between the two lines must skip, not raise on the missing lock.
    partial = types.ModuleType("tools.terminal_tool_sudo")
    partial._sudo_password_cache = {}
    monkeypatch.setitem(sys.modules, "tools.terminal_tool_sudo", partial)
    reset_reused_thread_state()


def test_sudo_module_mid_assignment_lock_without_cache_is_skipped(monkeypatch):
    # ...and the mirror window (lock bound, cache line not reached yet) likewise.
    partial = types.ModuleType("tools.terminal_tool_sudo")
    partial._sudo_password_cache_lock = threading.Lock()
    monkeypatch.setitem(sys.modules, "tools.terminal_tool_sudo", partial)
    reset_reused_thread_state()


def test_fully_imported_interrupt_module_clears_this_threads_interrupt(monkeypatch):
    fake = types.ModuleType("tools.interrupt")
    fake.set_interrupt = Mock()
    monkeypatch.setitem(sys.modules, "tools.interrupt", fake)
    reset_reused_thread_state()
    fake.set_interrupt.assert_called_once_with(False, threading.get_ident())


def test_fully_imported_sudo_module_still_loses_only_its_own_thread_entry(monkeypatch):
    mine = threading.get_ident()
    fake = types.ModuleType("tools.terminal_tool_sudo")
    fake._sudo_password_cache_lock = threading.Lock()
    fake._sudo_password_cache = {
        f"thread:{mine + 1}": "other thread",
        f"thread:{mine}": "mine",
        "sess:x": "session scoped",
    }
    monkeypatch.setitem(sys.modules, "tools.terminal_tool_sudo", fake)
    reset_reused_thread_state()
    assert f"thread:{mine}" not in fake._sudo_password_cache
    assert fake._sudo_password_cache == {f"thread:{mine + 1}": "other thread", "sess:x": "session scoped"}


def test_never_imported_modules_stay_unimported(monkeypatch):
    monkeypatch.delitem(sys.modules, "tools.terminal_tool_sudo", raising=False)
    monkeypatch.delitem(sys.modules, "tools.interrupt", raising=False)
    reset_reused_thread_state()
    # lookup-only contract: the reset must not drag the terminal stack into the gateway
    assert "tools.terminal_tool_sudo" not in sys.modules
    assert "tools.interrupt" not in sys.modules
