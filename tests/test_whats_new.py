"""The About tab says what is new, and the text keeps up with the version."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "code"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import mesa  # noqa: E402
from mesa_shared import config_mesa_version  # noqa: E402
from PySide6.QtWidgets import QApplication, QTextBrowser, QWidget  # noqa: E402

NOTES = ROOT / "system_resources" / "whats_new.md"


def test_the_newest_entry_is_for_the_version_being_made() -> None:
    first = NOTES.read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith(f"**Version {config_mesa_version(str(ROOT / 'config.ini'))}**")


def test_the_about_tab_shows_the_notes() -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    group = mesa.MesaMainWindow._whats_new_group(parent)
    shown = group.findChild(QTextBrowser).toPlainText()
    assert "changes since 5.7.1" in shown and "Windows installer" in shown
    assert "**" not in shown and "](http" not in shown  # shown as formatted text, not as Markdown
    del app
