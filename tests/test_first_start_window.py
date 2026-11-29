"""The first-start window speaks of the program as it is on the system it runs on."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "code"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import mesa  # noqa: E402


@pytest.mark.parametrize("system, named, not_named", [
    ("darwin", "The MESA application", "mesa.exe"),
    ("win32", "The folder with mesa.exe", "application"),
])
def test_the_program_is_named_as_the_system_has_it(monkeypatch, system: str, named: str, not_named: str) -> None:
    monkeypatch.setattr(sys, "platform", system)
    sentence = mesa._program_only_sentence()
    assert sentence.startswith(named) and not_named not in sentence
