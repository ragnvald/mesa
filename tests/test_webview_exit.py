"""A page's Exit button leaves the same way as the window's X, so unsaved edits are asked about.

See learning.md "Exit must take the same way out as the X".
"""
from __future__ import annotations

import re
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import analysis_setup  # noqa: E402
import combined_map  # noqa: E402
import line_manage  # noqa: E402
import mesa_shared  # noqa: E402
import special_focus  # noqa: E402


class _Window:
    def __init__(self) -> None:
        self.destroyed = threading.Event()

    def destroy(self) -> None:
        self.destroyed.set()


def _exit_lines(window, monkeypatch) -> None:
    monkeypatch.setattr(line_manage, "_require_webview", lambda: types.SimpleNamespace(windows=[window]))
    line_manage.Api.__new__(line_manage.Api).exit_app()


def _exit_study_areas(window, monkeypatch) -> None:
    monkeypatch.setattr(analysis_setup, "_require_webview", lambda: types.SimpleNamespace(windows=[window]))
    analysis_setup.WebApi.__new__(analysis_setup.WebApi).exit_app()


def _exit_special_focus(window, monkeypatch) -> None:
    monkeypatch.setattr(special_focus, "webview", types.SimpleNamespace(windows=[window]))
    assert special_focus._host_exit() == {"ok": True}


def _exit_maps(window, monkeypatch) -> None:
    api = combined_map._Api(ROOT)
    api._set_window(window)
    api.exit_app()


@pytest.mark.parametrize("leave", [_exit_lines, _exit_study_areas, _exit_special_focus, _exit_maps])
def test_exit_closes_the_window_and_does_not_end_the_process(monkeypatch, leave) -> None:
    monkeypatch.setattr(mesa_shared.sys, "platform", "win32")
    monkeypatch.setattr("os._exit", lambda code: pytest.fail("the process was ended without asking"))
    window = _Window()
    leave(window, monkeypatch)
    assert window.destroyed.wait(5)


def test_on_a_mac_exit_presses_the_windows_own_close_button(monkeypatch) -> None:
    pressed = threading.Event()
    helper = types.SimpleNamespace(callAfter=lambda function, argument: function(argument))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=helper))
    monkeypatch.setattr(mesa_shared.sys, "platform", "darwin")
    window = _Window()
    window.native = types.SimpleNamespace(performClose_=lambda sender: pressed.set())
    mesa_shared.close_window(window)
    assert pressed.wait(5)
    assert not window.destroyed.is_set()  # destroy() would ask nobody


def test_on_a_mac_the_question_is_asked_on_the_thread_that_is_closing(monkeypatch) -> None:
    asked = []
    view = types.SimpleNamespace(
        display_confirmation_dialog=lambda ok, cancel, message: asked.append(message) or False)
    monkeypatch.setitem(sys.modules, "webview.platforms.cocoa", types.SimpleNamespace(BrowserView=view))
    monkeypatch.setattr(mesa_shared.sys, "platform", "darwin")
    handlers = []

    class Closing:
        def __iadd__(self, handler):
            handlers.append(handler)
            return self

    window = types.SimpleNamespace(
        events=types.SimpleNamespace(closing=Closing()),
        create_confirmation_dialog=lambda *a: pytest.fail("this call never returns on the main thread"))
    mesa_shared.guard_unsaved_on_close(window, lambda: ["Lines"])
    assert handlers[0]() is False
    assert "Lines" in asked[0]


def test_nothing_calls_the_close_function_pywebview_does_not_have() -> None:
    offenders = [f"{path.name}:{number}"
                 for path in [ROOT / "mesa.py", *sorted((ROOT / "code").glob("*.py"))]
                 for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                 if re.search(r"\.destroy_window\b", line)]
    assert offenders == []
