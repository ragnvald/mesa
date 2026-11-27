# -*- coding: utf-8 -*-
"""Shared Qt stylesheet for all MESA windows (same warm palette as mesa.py).

Deliberately lightweight: imports only PySide6 + stdlib, NO GIS stack. Helpers
that need only the look-and-feel (e.g. the Classification config UI) import from
here instead of asset_manage, so they don't drag fiona/geopandas/shapely into
their packaged exe. See learning.md "Stylesheet import dragged GIS into helpers".
"""

import os
import sys
import webbrowser

from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QMessageBox, QScrollArea, QWidget

# =====================================================================
# Shared stylesheet (same warm palette as mesa.py)
# =====================================================================
ASSET_STYLESHEET = """
QMainWindow {
    background-color: #f3ecdf;
}
QWidget#CentralHost {
    background-color: #f3ecdf;
}
QWidget {
    color: #3f3528;
    font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif;
    font-size: 11px;
}
QTabWidget::pane {
    border: 1px solid #cbb791;
    border-top: none;
    background: #f3ecdf;
}
/* macOS centers QTabBar tabs by default; force left alignment to match Windows. */
QTabWidget::tab-bar {
    alignment: left;
}
QTabBar {
    background: #e6dac2;
}
QTabBar::tab {
    background: #e6dac2;
    color: #5c4a2f;
    padding: 8px 18px;
    margin-right: 2px;
    border: 1px solid #c6b089;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-weight: 500;
    font-size: 11px;
}
QTabBar::tab:selected {
    background: #f8f3e9;
    color: #3f3528;
    font-weight: 600;
}
QTabBar::tab:!selected {
    margin-top: 2px;
}
QTabBar::tab:hover:!selected {
    background: #efe3cc;
}
QGroupBox {
    font-weight: 600;
    font-size: 11px;
    background: #faf6ee;
    border: 1px solid #d5c3a4;
    border-radius: 8px;
    margin-top: 12px;
    padding: 18px 16px 14px 16px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 3px 10px;
    color: #715a36;
}
QPushButton {
    background-color: #f2e7d3;
    color: #4d4029;
    border: 1px solid #c7b18c;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 500;
    min-width: 64px;
}
QPushButton:hover {
    background-color: #eadbbd;
    border-color: #b99763;
}
QPushButton:pressed {
    background-color: #ddc89f;
}
QPushButton:disabled {
    background-color: #eee5d7;
    color: #a28f71;
    border-color: #d4c6af;
}
QPushButton[role="primary"] {
    background-color: #d9bd7d;
    color: #3f3018;
    border: 1px solid #9b7c3d;
    font-weight: 600;
}
QPushButton[role="primary"]:hover {
    background-color: #e1c78d;
    border-color: #8c6d31;
}
QPushButton[role="primary"]:pressed {
    background-color: #cfb06f;
}
QPushButton[role="success"] {
    background-color: #e6ecd8;
    color: #34482a;
    border: 1px solid #9cad83;
}
QPushButton[role="success"]:hover {
    background-color: #edf2e3;
    border-color: #899b72;
}
QPushButton[role="success"]:pressed {
    background-color: #d9e3c7;
}
/* Destructive actions — same muted red-brown the main window uses. */
QPushButton[role="danger"] {
    background-color: #efdfd5;
    color: #5c3825;
    border: 1px solid #c4a08d;
}
QPushButton[role="danger"]:hover {
    background-color: #f4e4da;
    border-color: #b58672;
}
QPushButton[role="danger"]:pressed {
    background-color: #e6d2c5;
}
/* Window Exit button, always placed top-right (tab-bar corner or header row). */
QPushButton[role="exit"] {
    background-color: #eadfc8;
    color: #453621;
    border: 1px solid #b79f73;
    border-radius: 7px;
    padding: 6px 16px;
    min-width: 80px;
}
QPushButton[role="exit"]:hover {
    background-color: #e1d1ae;
}
QPushButton[role="exit"]:pressed {
    background-color: #d4c094;
}
/* Role rules come after QPushButton:disabled and would otherwise win, so a
   disabled primary/success/danger button looked clickable. */
QPushButton[role="primary"]:disabled,
QPushButton[role="success"]:disabled,
QPushButton[role="danger"]:disabled,
QPushButton[role="exit"]:disabled {
    background-color: #eee5d7;
    color: #a28f71;
    border-color: #d4c6af;
}
QLabel {
    background: transparent;
    color: #3f3528;
}
QLineEdit {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
    selection-background-color: #d7bb7f;
    selection-color: #2f2517;
}
QLineEdit:focus {
    border-color: #b99763;
}
QPlainTextEdit, QTextEdit {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    padding: 6px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 10px;
    selection-background-color: #d7bb7f;
    selection-color: #2f2517;
}
QPlainTextEdit:focus, QTextEdit:focus {
    border-color: #b99763;
}
QComboBox {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    min-width: 60px;
}
QComboBox:hover { border-color: #b99763; }
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    selection-background-color: #d7bb7f;
    selection-color: #2f2517;
}
QTableWidget {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    gridline-color: #e2d5bf;
    font-size: 10px;
    alternate-background-color: #f6efdf;
}
QTableWidget::item { padding: 4px 8px; }
QHeaderView::section {
    background: #eee5d7;
    color: #5c4a2f;
    border: 1px solid #d5c3a4;
    padding: 4px 8px;
    font-weight: 600;
    font-size: 10px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QSplitter::handle {
    background: #d5c3a4;
}
QCheckBox {
    spacing: 6px;
    font-size: 11px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 3px;
}
QCheckBox::indicator:unchecked {
    background: #f5edd8;
    border: 1.5px solid #9a8260;
}
QCheckBox::indicator:unchecked:hover {
    border-color: #715a36;
    background: #efe3cc;
}
QCheckBox::indicator:checked {
    background: #715a36;
    border: 1.5px solid #513912;
}
QCheckBox::indicator:checked:hover {
    background: #8a6d3a;
}
QCheckBox::indicator:disabled {
    background: #e5dcc9;
    border-color: #c4b699;
}
QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 8px;
}
QRadioButton::indicator:unchecked {
    background: #f5edd8;
    border: 1.5px solid #9a8260;
}
QRadioButton::indicator:checked {
    background: #715a36;
    border: 1.5px solid #513912;
}
QProgressBar {
    background: #e7dbc4;
    border: 1px solid #d3c29f;
    border-radius: 5px;
    height: 14px;
    text-align: center;
    color: #4f4129;
    font-size: 9px;
}
QProgressBar::chunk {
    background: #b79b67;
    border-radius: 4px;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
}
QScrollBar::handle:vertical {
    background: #d0bc97;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #b99763;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
}
QScrollBar::handle:horizontal {
    background: #d0bc97;
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background: #b99763;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
QToolTip {
    background: #3f3528;
    color: #faf6ee;
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 10px;
}
"""


def _generate_indicator_stylesheet() -> str:
    """Generate QSS with checkmark/radio-dot images for checked indicators."""
    import tempfile as _tmpmod
    from PySide6.QtGui import QPainter, QPen, QPixmap, QColor

    _dir = os.path.join(_tmpmod.gettempdir(), "mesa_indicators")
    os.makedirs(_dir, exist_ok=True)
    _check = os.path.join(_dir, "check.png")
    _dot = os.path.join(_dir, "dot.png")

    # White checkmark on transparent
    pm = QPixmap(16, 16)
    pm.fill(QColor(0, 0, 0, 0))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor("#ffffff"), 2.2)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawLine(3, 8, 6, 12)
    p.drawLine(6, 12, 13, 4)
    p.end()
    pm.save(_check, "PNG")

    # White dot on transparent
    pm2 = QPixmap(16, 16)
    pm2.fill(QColor(0, 0, 0, 0))
    p2 = QPainter(pm2)
    p2.setRenderHint(QPainter.Antialiasing)
    p2.setPen(Qt.NoPen)
    p2.setBrush(QColor("#ffffff"))
    p2.drawEllipse(4, 4, 8, 8)
    p2.end()
    pm2.save(_dot, "PNG")

    cu = _check.replace("\\", "/")
    du = _dot.replace("\\", "/")
    return f'''
QCheckBox::indicator:checked {{ image: url("{cu}"); }}
QRadioButton::indicator:checked {{ image: url("{du}"); }}
'''


_message_filter_installed = False
_previous_message_handler = None

# Qt complains about these, and only these, because MESA sizes every widget in
# px. See install_font_warning_filter.
_FONT_WARNING_MARKERS = ("QFont::setPointSize", "QFont::setPointSizeF")


def _mesa_message_handler(mode, context, message):
    try:
        if any(marker in message for marker in _FONT_WARNING_MARKERS):
            return
        if _previous_message_handler is not None:
            _previous_message_handler(mode, context, message)
        elif sys.stderr is not None:
            sys.stderr.write(str(message) + "\n")
    except Exception:
        pass  # a raise here would propagate into Qt's C++ logging path


def install_font_warning_filter() -> None:
    """Drop Qt's "QFont::setPointSize: Point size <= 0 (-1)" chatter.

    Every MESA stylesheet sizes text in px, so QFont.pointSize() is -1 on every
    widget. Whenever Qt scales a font relatively — menu and combo-box popups do,
    on Windows and macOS alike — it feeds that -1 back into setPointSize, which
    Qt rejects with a warning and no effect: the px size stands, nothing renders
    wrong. Only that message is swallowed; everything else Qt says gets through.
    See learning.md "px font sizes make QFont.pointSize() -1".
    """
    global _message_filter_installed, _previous_message_handler
    if _message_filter_installed:
        return
    _previous_message_handler = qInstallMessageHandler(_mesa_message_handler)
    _message_filter_installed = True


def apply_shared_stylesheet(app) -> None:
    """Apply ASSET_STYLESHEET plus generated indicator images to a QApplication."""
    install_font_warning_filter()
    css = ASSET_STYLESHEET + _generate_indicator_stylesheet()
    app.setStyleSheet(css)


class FitScrollArea(QScrollArea):
    """A page that is never squeezed below the height its content needs.

    Qt lets a layout shrink word-wrapped labels, tick boxes, spin boxes and buttons
    to slivers before it gives up, so a page taller than its window showed clipped
    text and half controls. Here the page keeps the height its layout asks for at
    the current width, and a scroll bar appears when the window is shorter.
    See learning.md "A window too small for its content clips it silently".
    """

    def __init__(self, page: QWidget):
        super().__init__()
        self._page = page
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setWidget(page)
        # The page shows through to whatever it sits on (a tab pane, the window). Child
        # selectors only: a bare "background: transparent" on the viewport reaches every
        # button and field inside it and strips their colours.
        self.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            " QScrollArea > QWidget { background: transparent; }"
            " QScrollArea > QWidget > QWidget { background: transparent; }")
        self.viewport().setAutoFillBackground(False)

    def page(self) -> QWidget:
        return self._page

    def needed_height(self, width: int | None = None) -> int:
        layout = self._page.layout()
        if layout is None:
            return self._page.sizeHint().height()
        width = int(width or self.viewport().width())
        if layout.hasHeightForWidth():
            return int(layout.totalHeightForWidth(width))
        return int(layout.sizeHint().height())

    def needed_width(self) -> int:
        layout = self._page.layout()
        return int((layout.sizeHint() if layout is not None else self._page.sizeHint()).width())

    def fit(self) -> None:
        needed = self.needed_height()
        if needed != self._page.minimumHeight():
            self._page.setMinimumHeight(needed)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


def _screen_for_window(window):
    """The screen a window is on, or for one not shown yet, the one under the pointer.

    Qt opens a window without a position on the pointer's screen, not on window.screen().
    """
    screen = None
    if not window.isVisible():
        screen = QApplication.screenAt(QCursor.pos())
    if screen is None and hasattr(window, "screen"):
        screen = window.screen()
    return screen or QApplication.primaryScreen()


def fit_window_to_content(window, areas=None, chrome: tuple[int, int] = (32, 72),
                          grow_width: bool = True) -> None:
    """Open a window large enough for what its FitScrollArea pages hold, within the screen.

    areas: the FitScrollArea pages to make room for (default: the central widget when
    it is one). chrome: width and height the window needs around the page.
    grow_width=False keeps the width and lets wrapped text decide the height.
    A window not shown yet is also centred on the screen it will open on.
    """
    try:
        if areas is None:
            central = window.centralWidget() if hasattr(window, "centralWidget") else None
            areas = [central] if isinstance(central, FitScrollArea) else []
        areas = [a for a in areas if isinstance(a, FitScrollArea)]
        if not areas:
            return
        # room for a vertical scroll bar, so that one never brings a horizontal one with it
        bar = areas[0].verticalScrollBar().sizeHint().width() + 4
        width = window.width()
        if grow_width:
            width = max([width] + [a.needed_width() + chrome[0] + bar for a in areas])
        height = max([window.height()] + [a.needed_height(width - chrome[0]) + chrome[1] for a in areas])
        screen = _screen_for_window(window)
        room = screen.availableGeometry() if screen is not None else None
        if room is not None:
            width, height = min(width, room.width() - 40), min(height, room.height() - 60)
        width, height = max(width, window.minimumWidth()), max(height, window.minimumHeight())
        window.resize(width, height)
        if room is not None and not window.isVisible():
            # Never leave the position to Qt: for a window too large for the pointer's screen
            # it can lie outside every monitor. See learning.md "Qt can open a window outside
            # every monitor". The 40 is the title bar, which move() counts and resize() does not.
            window.move(room.x() + max(0, (room.width() - width) // 2),
                        room.y() + max(0, (room.height() - height - 40) // 2))
        for area in areas:
            area.fit()
    except Exception:
        pass


class InfoCircleLabel(QLabel):
    """Small painted 'i' circle that opens a URL in the browser on click.

    Shared so helper windows (Classification setup, etc.) match the main window's
    Status-tab info icons. Mirrors mesa._InfoCircleLabel (same palette/size).
    """

    def __init__(self, url: str, tooltip: str = "Open in browser", parent=None):
        super().__init__(parent)
        self._url = url
        self.setFixedSize(20, 20)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tooltip)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#9b7c3d"), 1.5))
        p.setBrush(QBrush(QColor("#faf6ee")))
        p.drawEllipse(2, 2, 15, 15)
        p.setPen(QColor("#715a36"))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(self.rect(), Qt.AlignCenter, "i")
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._url:
            webbrowser.open(self._url)


class DirtyTracker:
    """Detects unsaved edits by comparing collect() against a snapshot taken at load/save."""

    def __init__(self, collect):
        self._collect = collect
        self._snapshot = None

    def mark_clean(self) -> None:
        self._snapshot = self._collect()

    def is_dirty(self) -> bool:
        return self._snapshot is not None and self._collect() != self._snapshot


def confirm_unsaved(parent, what: str, save_fn) -> bool:
    """Ask Save / Discard / Cancel about unsaved edits; True means it is safe to proceed.

    save_fn must return True on success (and report its own errors); a failed save
    keeps the caller where it is.
    """
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Unsaved changes")
    box.setText(f"You have unsaved changes in {what}.")
    box.setInformativeText("Save them before continuing?")
    box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
    box.setDefaultButton(QMessageBox.Cancel)
    choice = box.exec()
    if choice == QMessageBox.Save:
        return bool(save_fn())
    return choice == QMessageBox.Discard
