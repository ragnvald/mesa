"""MESA says what license it is under, and a build carries the texts."""
from __future__ import annotations

import os
import sys
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "code", ROOT / "devtools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import mesa  # noqa: E402
import mesa_constants as mc  # noqa: E402
import pytest  # noqa: E402
import third_party_licenses  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit, QWidget  # noqa: E402


def test_the_license_dialog_names_the_owner_and_shows_the_license() -> None:
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dialog = mesa.MesaMainWindow._license_dialog(parent)
    notice = " ".join(label.text() for label in dialog.findChildren(QLabel))
    assert "Copyright (C) 2023-2026 Ragnvald Larsen" in notice
    assert "either version 3 of the License, or (at your option) any later version" in notice
    assert "WITHOUT ANY WARRANTY" in notice
    body = dialog.findChild(QPlainTextEdit).toPlainText()
    assert "GNU GENERAL PUBLIC LICENSE" in body and "Version 3, 29 June 2007" in body
    del app


def test_every_place_names_the_same_owner_and_license() -> None:
    assert mc.LICENSE_ID == "GPL-3.0-or-later"
    for relative in ("README.md", "devtools/READ_ME_FIRST.txt", "devtools/build_user_guide.py",
                     "devtools/third_party_licenses.py", "devtools/installer_license_header.txt"):
        text = " ".join((ROOT / relative).read_text(encoding="utf-8").split())
        assert mc.COPYRIGHT_LINE in text, relative
        assert "version 3 or later" in text, relative
    import zenodo_release
    assert zenodo_release.FIXED_METADATA["license"] == mc.LICENSE_ID.lower()


def test_a_build_gets_the_texts_of_what_it_contains(tmp_path: Path) -> None:
    messages: list[str] = []
    third_party_licenses.collect(tmp_path / "licenses", log=messages.append)
    out = tmp_path / "licenses"
    index = (out / "README.txt").read_text(encoding="utf-8")
    assert mc.COPYRIGHT_LINE in index
    assert next(out.glob("Python-*/LICENSE.txt")).stat().st_size > 1000
    # Qt ships no text of the license MESA uses it under, so MESA supplies it.
    qt = next(out.glob("PySide6_Essentials-*/LGPL-3.0.txt")).read_text(encoding="utf-8")
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in qt
    assert next(out.glob("shapely-*/LICENSE_GEOS")).is_file()
    for text in ("LICENSE-leaflet.txt", "LICENSE-leaflet-draw.txt"):
        assert (out / "JavaScript-leaflet" / text).is_file()
    for library in ("chartjs", "deckgl", "html2canvas"):
        assert list((out / f"JavaScript-{library}").iterdir())
    assert not list(out.glob("pip-*"))


def test_running_the_collection_again_leaves_nothing_old_behind(tmp_path: Path) -> None:
    stale = tmp_path / "licenses" / "gone-1.0" / "LICENSE"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")
    third_party_licenses.collect(tmp_path / "licenses", distributions=[], log=lambda m: None)
    assert not stale.exists()


@pytest.mark.parametrize("name", ["pyobjc-framework-Security", "pyobjc-framework-UniformTypeIdentifiers"])
def test_a_mac_package_without_a_text_gets_the_one_mesa_supplies(tmp_path: Path, name: str) -> None:
    # Only a Mac build has these installed, so they are stood in for here.
    meta = Message()
    meta["Name"] = name
    dist = SimpleNamespace(metadata=meta, version="1", files=[])
    without = third_party_licenses.collect(tmp_path / "licenses", distributions=[dist], log=lambda m: None)
    assert without == []
    assert "Ronald Oussoren" in (tmp_path / "licenses" / f"{name}-1" / "pyobjc-LICENSE.txt").read_text("utf-8")
