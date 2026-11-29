"""The build refuses an environment that differs from its pins, and Pillow reads only PNG and JPEG."""
from __future__ import annotations

import io
import re
import sys
from importlib import metadata
from pathlib import Path

import pytest
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "devtools", ROOT / "code"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_all  # noqa: E402
import check_requirements  # noqa: E402
from mesa_shared import PILLOW_FORMATS  # noqa: E402


def _requirements(tmp_path: Path) -> Path:
    (tmp_path / "base.txt").write_text(
        "# comment\npillow==13.0.0\ncertifi==2026.11.20  # trailing\n"
        'pyobjc-core==12.2.1 ; sys_platform == "darwin"\n', encoding="utf-8")
    top = tmp_path / "compile.txt"
    top.write_text("-r base.txt\njaraco.text\n", encoding="utf-8")
    return top


def _installed(versions: dict[str, str]):
    def version_of(name: str) -> str:
        if name not in versions:
            raise metadata.PackageNotFoundError(name)
        return versions[name]
    return version_of


def test_a_matching_environment_passes_and_other_platforms_pins_are_skipped(tmp_path: Path) -> None:
    have = {"pillow": "13.0.0", "certifi": "2026.11.20", "jaraco.text": "4.0"}
    assert check_requirements.mismatches(
        _requirements(tmp_path), _installed(have), {"sys_platform": "win32"}) == []


def test_an_older_or_missing_package_is_named(tmp_path: Path) -> None:
    have = {"pillow": "12.2.0", "certifi": "2026.11.20"}
    problems = check_requirements.mismatches(
        _requirements(tmp_path), _installed(have), {"sys_platform": "darwin"})
    assert len(problems) == 3
    assert "pillow 12.2.0 is installed, ==13.0.0 is required" in problems
    assert any(p.startswith("pyobjc-core is not installed") for p in problems)
    assert any(p.startswith("jaraco.text is not installed") for p in problems)


def test_a_wrong_environment_stops_the_build_before_anything_is_emptied(monkeypatch) -> None:
    touched = []
    monkeypatch.setattr(check_requirements, "check", lambda path: "differs")
    monkeypatch.setattr(build_all, "clean_and_prepare", lambda: touched.append("clean"))
    monkeypatch.setattr(build_all, "ensure_pyinstaller", lambda: pytest.fail("the build went on"))
    with pytest.raises(SystemExit):
        build_all.main()
    assert touched == []


_HAVE = {"pillow": "13.0.0", "certifi": "2026.11.20", "jaraco.text": "4.0", "pyobjc-core": "12.2.1"}


def _loads(name: str) -> object:
    return object()


def test_a_current_python_without_left_out_packages_is_accepted(tmp_path: Path) -> None:
    assert check_requirements.check(_requirements(tmp_path), _installed(_HAVE), (3, 14, 10), _loads) is None


def test_an_older_python_is_refused(tmp_path: Path) -> None:
    problem = check_requirements.check(_requirements(tmp_path), _installed(_HAVE), (3, 14, 6), _loads)
    assert "Python 3.14.6 is running, 3.14.10 or newer is required" in problem


def test_a_package_that_left_the_requirements_must_be_removed(tmp_path: Path) -> None:
    have = dict(_HAVE, PySide6_Addons="6.11.1")
    problem = check_requirements.check(_requirements(tmp_path), _installed(have), (3, 14, 10), _loads)
    assert "PySide6_Addons is installed but no longer used" in problem
    assert "pip uninstall -y PySide6_Addons PySide6_Essentials" in problem
    assert "pip install -r" in problem


def test_a_qt_that_does_not_load_is_refused(tmp_path: Path) -> None:
    def load(name: str) -> object:
        raise ImportError("DLL load failed")

    problem = check_requirements.check(_requirements(tmp_path), _installed(_HAVE), (3, 14, 10), load)
    assert "Qt does not load: DLL load failed" in problem
    assert "pip uninstall -y PySide6_Essentials" in problem and "pip install -r" in problem


@pytest.mark.parametrize("name", ["requirements_py314.txt", "requirements_compile_win.txt",
                                  "requirements_compile_mac.txt"])
def test_no_requirement_file_asks_for_a_left_out_package(name: str) -> None:
    wanted = {r.name.lower() for r in check_requirements.read_requirements(ROOT / name)}
    assert not wanted & {n.lower() for n in check_requirements.LEFT_OUT}


def test_mesa_imports_no_qt_module_that_left_with_the_addons() -> None:
    essentials = {"QtCore", "QtGui", "QtWidgets", "QtSvg", "QtSvgWidgets", "QtNetwork", "QtPrintSupport",
                  "QtOpenGL", "QtOpenGLWidgets"}
    used = set()
    for path in [ROOT / "mesa.py", *(ROOT / "code").glob("*.py")]:
        text = path.read_text(encoding="utf-8", errors="replace")
        used |= set(re.findall(r"^\s*(?:from|import)\s+PySide6\.(Qt\w+)", text, re.M))
    assert used and used <= essentials, sorted(used - essentials)


def _picture(fmt: str, **options) -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, fmt, **options)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_png_and_jpeg_are_read(fmt: str) -> None:
    with Image.open(_picture(fmt), formats=PILLOW_FORMATS) as image:
        assert image.size == (8, 8)


def test_a_camera_jpeg_with_a_second_picture_inside_is_still_read() -> None:
    second = Image.new("RGB", (8, 8))
    with Image.open(_picture("MPO", save_all=True, append_images=[second]), formats=PILLOW_FORMATS) as image:
        assert image.size == (8, 8)


@pytest.mark.parametrize("fmt", ["TIFF", "GIF", "BMP"])
def test_other_formats_are_refused_whatever_the_file_is_called(fmt: str) -> None:
    with pytest.raises(UnidentifiedImageError):
        Image.open(_picture(fmt), formats=PILLOW_FORMATS)


def test_every_pillow_open_in_mesa_names_the_allowed_formats() -> None:
    sources = [ROOT / "mesa.py", *sorted((ROOT / "code").glob("*.py"))]
    unrestricted = [
        f"{path.name}:{number}"
        for path in sources
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if re.search(r"\b(PIL)?Image\.open\(", line) and "formats=PILLOW_FORMATS" not in line
    ]
    assert unrestricted == []
