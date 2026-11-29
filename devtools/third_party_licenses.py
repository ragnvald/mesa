#!/usr/bin/env python3
"""Gather the license texts of what a MESA build contains into one folder.

Called by build_all.py and build_mac.py with the interpreter they build from, so the list is the
environment's own. The texts come from the installed packages; devtools/license_texts/ holds the
ones a package does not ship, and system_resources/vendor/ those of the JavaScript libraries.

    third_party_licenses.py <target folder>
"""
from __future__ import annotations

import importlib.metadata as metadata
import re
import shutil
import sys
import sysconfig
from pathlib import Path

DEVTOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEVTOOLS_DIR.parent
TEXTS_DIR = DEVTOOLS_DIR / "license_texts"

_LICENSE_NAME = re.compile(r"licen[cs]e|copying|notice|copyright", re.IGNORECASE)
_NOT_TEXT = {".py", ".pyc", ".pyd", ".qml", ".so", ".dll", ".dylib"}
_NOT_IN_THE_PROGRAM = {"pip"}
# Packages that do not ship the text of the license MESA uses them under.
_SUPPLIED = {
    "pyside6-essentials": "LGPL-3.0.txt",
    "shiboken6": "LGPL-3.0.txt",
    "proxy-tools": "proxy_tools-LICENSE.txt",
    "pyobjc-framework-security": "pyobjc-LICENSE.txt",
    "pyobjc-framework-uniformtypeidentifiers": "pyobjc-LICENSE.txt",
}

_INTRO = """Licenses of what MESA is built with
===================================

MESA itself: Copyright (C) 2023-2026 Ragnvald Larsen, GNU General Public License version 3 or
later. Its license is the file LICENSE.txt that comes with the program.

Each folder here holds the license texts of one component. The list is made from the
environment the program is built in, so it may name tools that are not inside the program.

Qt and PySide6 are used under the GNU Lesser General Public License version 3 (the folders of
PySide6_Essentials and shiboken6); the GNU General Public License it refers to is LICENSE.txt.
Their source code is at https://download.qt.io/official_releases/ . The source code of MESA,
with which the programs can be built again with other versions of these libraries, is at
https://github.com/ragnvald/mesa .

Several packages carry compiled libraries (GDAL, GEOS, PROJ and libraries those use). They are
named under their package below. Not every package ships the texts for all of them; the
projects publish them with their source code.

The Windows web view parts that come with pywebview include Microsoft's WebView2 loader
libraries, under the license of the Microsoft.Web.WebView2 package.
"""


def _key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared(meta) -> str:
    expression = meta.get("License-Expression")
    if expression:
        return expression
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or []
                   if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    first = (meta.get("License") or "").strip().splitlines()
    return first[0][:80] if first else "not declared"


def _short_path(path: str) -> str:
    """Where a text lies inside the component's folder: the dist-info prefix says nothing."""
    parts = path.replace("\\", "/").split("/")
    if parts[0].endswith(".dist-info"):
        parts = parts[1:]
        if parts and parts[0] == "licenses" and len(parts) > 1:
            parts = parts[1:]
    return "/".join(p for p in parts if p not in ("", ".", ".."))


def _text_files(dist) -> list:
    found = []
    for entry in dist.files or []:
        path = str(entry).replace("\\", "/")
        name = path.rsplit("/", 1)[-1]
        if path.startswith("..") or Path(name).suffix.lower() in _NOT_TEXT:
            continue
        if name.startswith("LicenseRef-Qt-Commercial"):  # a pointer for buyers of Qt, not our terms
            continue
        in_metadata = ".dist-info/" in path
        if (in_metadata and ("/licenses/" in path or _LICENSE_NAME.search(name))) or \
                name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")):
            found.append(entry)
    return found


def _native_libraries(dist) -> list[str]:
    names = set()
    for entry in dist.files or []:
        path = str(entry).replace("\\", "/")
        if (".libs/" in path or ".dylibs/" in path) and Path(path).suffix.lower() in (".dll", ".dylib", ".so"):
            names.add(re.sub(r"-[0-9a-f]{8,}(?=\.)", "", path.rsplit("/", 1)[-1]))
    return sorted(names)


def _python_license() -> Path:
    for candidate in (Path(sys.base_prefix) / "LICENSE.txt",
                      Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Python's LICENSE.txt was not found under {sys.base_prefix}")


def collect(target: Path, vendor_dir: Path = PROJECT_ROOT / "system_resources" / "vendor",
            log=print, distributions=None) -> list[str]:
    """Write the folder anew. Returns the components for which no text could be included."""
    target = Path(target)
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    rows: list[str] = []
    without: list[str] = []

    def add(folder: str, sources: list[tuple[Path, str]]) -> None:
        for source, relative in sources:
            destination = target / folder / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

    python = f"Python-{sys.version.split()[0]}"
    add(python, [(_python_license(), "LICENSE.txt")])
    rows.append(f"{python}: PSF License, with the licenses of the libraries Python includes")

    seen: set[str] = set()
    for dist in sorted(distributions if distributions is not None else metadata.distributions(),
                       key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata["Name"]
        if not name or _key(name) in _NOT_IN_THE_PROGRAM or _key(name) in seen:
            continue
        seen.add(_key(name))
        folder = f"{name}-{dist.version}"
        sources = [(Path(dist.locate_file(f)), _short_path(str(f))) for f in _text_files(dist)]
        supplied = _SUPPLIED.get(_key(name))
        if supplied:
            sources.append((TEXTS_DIR / supplied, supplied))
        sources = [(source, relative) for source, relative in sources if source.is_file()]
        if sources:
            add(folder, sources)
        else:
            without.append(folder)
        native = _native_libraries(dist)
        rows.append(f"{folder}: {_declared(dist.metadata)}" + ("" if sources else "  (no text in the package)")
                    + (f"\n    compiled libraries: {', '.join(native)}" if native else ""))

    for component in sorted(p for p in Path(vendor_dir).iterdir() if p.is_dir()):
        texts = sorted(p for p in component.iterdir() if p.is_file() and _LICENSE_NAME.search(p.name))
        folder = f"JavaScript-{component.name}"
        if texts:
            add(folder, [(text, text.name) for text in texts])
            rows.append(f"{folder}: see its folder")
        else:
            without.append(folder)
            rows.append(f"{folder}: (no text found)")

    (target / "README.txt").write_text(_INTRO + "\nComponents\n----------\n" + "\n".join(rows) + "\n",
                                       encoding="utf-8")
    log(f"[licenses] {len(rows)} components listed in {target}")
    if without:
        log(f"[WARN] No license text for: {', '.join(without)}. Add it to devtools/license_texts/.")
    return without


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    raise SystemExit(1 if collect(Path(sys.argv[1])) else 0)
