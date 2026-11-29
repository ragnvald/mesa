"""devtools/build_installer.py: what is packaged, under which version, and when it refuses."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

DEVTOOLS_DIR = Path(__file__).resolve().parents[1] / "devtools"
if str(DEVTOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(DEVTOOLS_DIR))

import build_installer  # noqa: E402
from test_sign_win import _pe  # noqa: E402


def _distribution(root: Path, version: str = "5.7.1", signed: bool = True) -> Path:
    _pe(root / "mesa.exe", signed)
    _pe(root / "tools" / "combined_map.exe", signed)
    (root / "LICENSE.txt").write_text("GNU GENERAL PUBLIC LICENSE", encoding="utf-8")
    (root / "_internal").mkdir(parents=True)
    (root / "_internal" / "config.ini").write_text(
        f"[DEFAULT]\nmesa_version                    = {version}\n", encoding="utf-8")
    return root


def test_the_version_is_the_one_the_distribution_carries(tmp_path: Path) -> None:
    assert build_installer.dist_version(_distribution(tmp_path / "mesa", "5.8.0")) == "5.8.0"


@pytest.mark.parametrize("version", ["dev", "5", "5.7.1-rc1"])
def test_a_version_windows_cannot_stamp_is_refused(tmp_path: Path, version: str) -> None:
    with pytest.raises(build_installer.InstallerError):
        build_installer.dist_version(_distribution(tmp_path / "mesa", version))


def test_a_folder_that_is_not_a_distribution_is_refused(tmp_path: Path) -> None:
    with pytest.raises(build_installer.InstallerError):
        build_installer.dist_version(tmp_path)
    (tmp_path / "half").mkdir()
    with pytest.raises(build_installer.InstallerError):
        build_installer.check_distribution(tmp_path / "half", sign=False)


def test_a_signed_installer_is_not_wrapped_around_unsigned_programs(tmp_path: Path) -> None:
    unsigned = _distribution(tmp_path / "unsigned", signed=False)
    build_installer.check_distribution(unsigned, sign=False)
    with pytest.raises(build_installer.InstallerError, match="sign_win.py"):
        build_installer.check_distribution(unsigned, sign=True)
    build_installer.check_distribution(_distribution(tmp_path / "signed"), sign=True)


def test_the_compiler_gets_the_folder_the_version_and_only_then_a_sign_tool(tmp_path: Path) -> None:
    iscc, dist, out = tmp_path / "ISCC.exe", tmp_path / "mesa", tmp_path / "out"
    plain = build_installer.iscc_command(iscc, dist, out, "5.7.1", sign=False, fast=False)
    assert plain[0] == str(iscc) and plain[-1].endswith("mesa.iss")
    assert f"/DSourceDir={dist}" in plain and "/DAppVersion=5.7.1" in plain
    assert "/DOutputName=MESA-5.7.1-setup" in plain
    assert not any(arg.startswith(("/S", "/DSignToolName", "/DCompression")) for arg in plain)

    signed = build_installer.iscc_command(iscc, dist, out, "5.7.1", sign=True, fast=True)
    tool = next(arg for arg in signed if arg.startswith("/S"))
    assert tool.startswith(f"/S{build_installer.SIGN_TOOL}=") and tool.endswith("--sign-file $f")
    assert f"/DSignToolName={build_installer.SIGN_TOOL}" in signed and "/DSolid=no" in signed
