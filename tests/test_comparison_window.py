"""The launcher runs the comparison viewer in-process, so run() has to hand it the window."""
from __future__ import annotations

import configparser
import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

import analysis_present as ap  # noqa: E402


def test_the_window_is_returned_and_stays_open(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])

    class Viewer(QMainWindow):
        def __init__(self, _data):
            super().__init__()
            self.setWindowTitle("viewer under test")

    monkeypatch.setattr(ap, "_load_runtime_deps", lambda: None)
    monkeypatch.setattr(ap, "read_config", lambda _base: configparser.ConfigParser())
    monkeypatch.setattr(ap, "read_sensitivity_palette", lambda _cfg: {})
    monkeypatch.setattr(ap, "AnalysisData", lambda *_args: None)
    monkeypatch.setattr(ap, "ComparisonWindow", Viewer)
    monkeypatch.setattr(ap, "debug_log", lambda *_args: None)

    window = ap.run(str(tmp_path))
    gc.collect()
    app.processEvents()

    assert isinstance(window, Viewer)
    assert window.isVisible()
    window.close()
