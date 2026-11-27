"""devtools/sign_win.py: which files get signed, and how the signer is read from signing.ini."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

DEVTOOLS_DIR = Path(__file__).resolve().parents[1] / "devtools"
if str(DEVTOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(DEVTOOLS_DIR))

import sign_win  # noqa: E402


def _pe(path: Path, signed: bool, pe32_plus: bool = True) -> Path:
    """A minimal PE header, with or without an entry in the certificate table."""
    dos = bytearray(0x40)
    dos[:2] = b"MZ"
    dos[0x3C:0x40] = (0x40).to_bytes(4, "little")
    optional = bytearray(240 if pe32_plus else 224)
    optional[0:2] = (0x20B if pe32_plus else 0x10B).to_bytes(2, "little")
    directories = 112 if pe32_plus else 96
    optional[directories - 4:directories] = (16).to_bytes(4, "little")
    if signed:
        optional[directories + 32:directories + 36] = (0x400).to_bytes(4, "little")
        optional[directories + 36:directories + 40] = (0x1A8).to_bytes(4, "little")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(dos) + b"PE\0\0" + bytes(20) + bytes(optional))
    return path


@pytest.mark.parametrize("pe32_plus", [True, False])
def test_has_signature_reads_the_certificate_table(tmp_path: Path, pe32_plus: bool) -> None:
    assert sign_win.has_signature(_pe(tmp_path / "signed.dll", True, pe32_plus)) is True
    assert sign_win.has_signature(_pe(tmp_path / "plain.dll", False, pe32_plus)) is False


def test_has_signature_is_none_for_what_is_not_a_program(tmp_path: Path) -> None:
    text = tmp_path / "notes.dll"
    text.write_text("not a program")
    assert sign_win.has_signature(text) is None
    assert sign_win.has_signature(tmp_path / "missing.exe") is None


def _distribution(root: Path) -> Path:
    _pe(root / "mesa.exe", False)
    _pe(root / "tools" / "combined_map.exe", False)
    _pe(root / "tools" / "already.exe", True)
    _pe(root / "_internal" / "pandas" / "lib.pyd", False)
    _pe(root / "_internal" / "python314.dll", True)
    _pe(root / "_internal" / "PySide6" / "designer.exe", False)
    (root / "READ ME FIRST.txt").write_text("text")
    return root


def test_by_default_only_the_programs_own_unsigned_exe_files(tmp_path: Path) -> None:
    root = _distribution(tmp_path / "mesa")
    names = [p.relative_to(root).as_posix() for p in sign_win.files_to_sign(root)]
    assert names == ["mesa.exe", "tools/combined_map.exe"]


def test_everything_takes_each_unsigned_exe_dll_and_pyd_and_leaves_signed_ones(tmp_path: Path) -> None:
    root = _distribution(tmp_path / "mesa")
    names = {p.relative_to(root).as_posix() for p in sign_win.files_to_sign(root, everything=True)}
    assert names == {"_internal/PySide6/designer.exe", "_internal/pandas/lib.pyd",
                     "mesa.exe", "tools/combined_map.exe"}


def _ini(tmp_path: Path, body: str) -> Path:
    tool = tmp_path / "signtool.exe"
    tool.write_bytes(b"")
    dlib = tmp_path / "Azure.CodeSigning.Dlib.dll"
    dlib.write_bytes(b"")
    ini = tmp_path / "signing.ini"
    ini.write_text(f"[signing]\nsigntool = {tool}\ndlib = {dlib}\n{body}", encoding="utf-8")
    return ini


def test_azure_signer_gets_the_dlib_a_timestamp_and_a_metadata_file(tmp_path: Path) -> None:
    signer = sign_win.load_signer(_ini(
        tmp_path, "endpoint = https://weu.codesigning.azure.net\naccount = acct\nprofile = prof\n"))
    cmd = signer.command([tmp_path / "a.exe"])

    assert cmd[1] == "sign" and cmd[-1].endswith("a.exe")
    assert cmd[cmd.index("/tr") + 1] == sign_win.DEFAULT_TIMESTAMP_URL
    assert cmd[cmd.index("/dlib") + 1].endswith("Azure.CodeSigning.Dlib.dll")
    metadata = Path(cmd[cmd.index("/dmdf") + 1]).read_text(encoding="utf-8")
    assert '"CodeSigningAccountName": "acct"' in metadata and '"CertificateProfileName": "prof"' in metadata


def test_azure_signer_puts_az_on_the_path_when_the_shell_has_none(tmp_path: Path, monkeypatch) -> None:
    wbin = tmp_path / "Microsoft SDKs" / "Azure" / "CLI2" / "wbin"
    wbin.mkdir(parents=True)
    (wbin / "az.cmd").write_text("")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    azure = "endpoint = https://weu.codesigning.azure.net\naccount = acct\nprofile = prof\n"

    monkeypatch.setattr(sign_win.shutil, "which", lambda name: None)
    signer = sign_win.load_signer(_ini(tmp_path, azure))
    assert signer.env["PATH"].split(sign_win.os.pathsep)[-1] == str(wbin)

    monkeypatch.setattr(sign_win.shutil, "which", lambda name: "az.cmd")
    assert sign_win.load_signer(_ini(tmp_path, azure)).env is None


def test_a_signing_error_shows_the_reason_not_the_stack_frames() -> None:
    output = "Unhandled managed exception\nAzureCliCredential authentication failed\n" + \
             "   at Azure.Identity.Something()\n" * 40 + "\nSignTool Error: An unexpected internal error has occurred.\n"
    tail = sign_win._error_tail(output)
    assert "AzureCliCredential authentication failed" in tail and "at Azure.Identity" not in tail


def test_store_certificate_signer_uses_the_thumbprint(tmp_path: Path) -> None:
    signer = sign_win.load_signer(_ini(tmp_path, "thumbprint = AB CD 12\ntimestamp_url =\nverify = no\n"))
    cmd = signer.command([tmp_path / "a.exe"])
    assert cmd[cmd.index("/sha1") + 1] == "ABCD12"
    assert "/tr" not in cmd and "/dlib" not in cmd and signer.verify is False


def test_a_missing_or_empty_signing_ini_is_an_error_not_an_unsigned_build(tmp_path: Path) -> None:
    with pytest.raises(sign_win.SigningError):
        sign_win.load_signer(tmp_path / "nowhere.ini")
    with pytest.raises(sign_win.SigningError):
        sign_win.load_signer(_ini(tmp_path, ""))
    with pytest.raises(sign_win.SigningError):      # Azure without a time stamp expires in three days
        sign_win.load_signer(_ini(tmp_path, "endpoint = e\naccount = a\nprofile = p\ntimestamp_url =\n"))
