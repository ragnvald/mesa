"""devtools/zenodo_release.py: which Windows installer may go on Zenodo."""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import pytest

DEVTOOLS_DIR = Path(__file__).resolve().parents[1] / "devtools"
if str(DEVTOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(DEVTOOLS_DIR))

import zenodo_release  # noqa: E402
from test_sign_win import _pe  # noqa: E402


def _zip_built(path: Path, year: int) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(zipfile.ZipInfo("mesa/mesa.exe", date_time=(year, 1, 1, 12, 0, 0)), b"x")
    return path


def test_a_signed_installer_named_for_the_version_is_taken(tmp_path: Path) -> None:
    setup = _pe(tmp_path / "MESA-5.8.0-setup.exe", signed=True)
    size, md5 = zenodo_release.check_setup(setup, "5.8.0", _zip_built(tmp_path / "a.zip", 2020))
    assert size == setup.stat().st_size and len(md5) == 32


@pytest.mark.parametrize("name, signed", [("MESA-5.7.1-setup.exe", True), ("MESA-5.8.0-setup.exe", False)])
def test_another_version_or_an_unsigned_installer_is_refused(tmp_path: Path, name: str, signed: bool) -> None:
    with pytest.raises(zenodo_release.Stop):
        zenodo_release.check_setup(_pe(tmp_path / name, signed=signed), "5.8.0")


def test_an_installer_older_than_the_build_in_the_zip_is_refused(tmp_path: Path) -> None:
    setup = _pe(tmp_path / "MESA-5.8.0-setup.exe", signed=True)
    os.utime(setup, (1_600_000_000, 1_600_000_000))  # September 2020
    with pytest.raises(zenodo_release.Stop, match="older"):
        zenodo_release.check_setup(setup, "5.8.0", _zip_built(tmp_path / "a.zip", 2025))


class _RefusingParts:
    """Zenodo as on 2026-11-29: the parts of a file are refused, the file as a whole is taken."""

    def __init__(self, md5: str):
        self.md5, self.calls = md5, []

    def call(self, method, url, body=None, *, data=None, length=None, ok=()):
        self.calls.append((method, url))
        if "/content/" in url:
            raise zenodo_release.Refused("403")
        if url.endswith("/api/deposit/depositions/7"):
            return {"links": {"bucket": "https://zenodo.org/api/files/b"}}
        if url.startswith("https://zenodo.org/api/files/b/"):
            sent = b"".join(iter(lambda: data.read(3), b""))
            return {"size": len(sent), "checksum": f"md5:{self.md5}"}
        return {"entries": []}


def test_refused_parts_are_not_retried_and_the_file_goes_whole(tmp_path: Path) -> None:
    build = tmp_path / "MESA_580.zip"
    build.write_bytes(b"0123456789" * 10)
    z = _RefusingParts("abc")
    zenodo_release.put_file(z, {"id": 7}, build, build.stat().st_size, "abc")
    assert sum("/content/" in url for _, url in z.calls) == 1
    assert ("DELETE", "/api/records/7/draft/files/MESA_580.zip") in z.calls
    assert ("PUT", "https://zenodo.org/api/files/b/MESA_580.zip") in z.calls
    assert not build.with_suffix(".upload.json").exists()
