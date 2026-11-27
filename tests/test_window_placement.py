"""fit_window_to_content: a window opens inside the screen, at a position MESA has chosen."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget  # noqa: E402

from ui_style import FitScrollArea, fit_window_to_content  # noqa: E402


def _tall_window() -> QMainWindow:
    QApplication.instance() or QApplication([])
    page = QWidget()
    layout = QVBoxLayout(page)
    for i in range(200):
        layout.addWidget(QLabel(f"row {i}"))
    window = QMainWindow()
    window.resize(900, 640)
    window.setCentralWidget(FitScrollArea(page))
    return window


def test_a_window_too_tall_for_the_screen_is_sized_and_placed_inside_it() -> None:
    window = _tall_window()
    fit_window_to_content(window)
    room = QApplication.primaryScreen().availableGeometry()

    assert window.height() <= room.height()
    assert window.width() <= room.width()
    assert window.pos().y() + window.height() <= room.bottom() + 1
    # Centred, so the position is one MESA set. Left to Qt it stays 0,0, which Qt scales
    # by the screen under the pointer when the window is too large for that screen.
    left = window.pos().x() - room.left()
    right = room.right() + 1 - (window.pos().x() + window.width())
    assert left > 0 and abs(left - right) <= 1


def test_a_window_that_is_already_shown_is_not_moved() -> None:
    window = _tall_window()
    window.move(QPoint(30, 20))
    window.show()
    before = window.pos()
    fit_window_to_content(window)
    assert window.pos() == before
    window.close()
