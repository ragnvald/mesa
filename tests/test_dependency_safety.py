"""The build refuses an environment that differs from its pins."""
from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "devtools", ROOT / "code"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_all  # noqa: E402
import check_requirements  # noqa: E402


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
