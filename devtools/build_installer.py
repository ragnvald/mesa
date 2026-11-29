#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Package a finished Windows distribution folder as an installer, with Inno Setup.

Usage:
    build_installer.py                 D:\\dist\\mesa -> D:\\dist\\MESA-<version>-setup.exe
    build_installer.py <folder>        another distribution folder
    build_installer.py --out <dir>     where the installer is written (default: beside the folder)
    build_installer.py --sign          sign the installer and its uninstaller (default when MESA_SIGN is set)
    build_installer.py --fast          light compression, for trying the script; not for shipping

The version is the one the distribution carries, in <folder>\\_internal\\config.ini.
The layout and the choices are in devtools/mesa.iss. Who signs is in secrets/signing.ini,
see devtools/sign_win.py; the distribution's own exe files must be signed before it is packaged.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import sign_win

DEVTOOLS_DIR = Path(__file__).resolve().parent
ISS = DEVTOOLS_DIR / "mesa.iss"
LICENSE_HEADER = DEVTOOLS_DIR / "installer_license_header.txt"
DEFAULT_DIST = Path("D:/dist/mesa")
SIGN_TOOL = "mesasign"      # the name mesa.iss and ISCC agree on


class InstallerError(RuntimeError):
    pass


def find_iscc() -> Path | None:
    on_path = shutil.which("iscc")
    if on_path:
        return Path(on_path)
    for var, sub in (("LOCALAPPDATA", "Programs"), ("ProgramFiles(x86)", ""), ("ProgramFiles", "")):
        base = os.environ.get(var)
        if not base:
            continue
        found = sorted((Path(base) / sub).glob("Inno Setup */ISCC.exe"))
        if found:
            return found[-1]
    return None


def dist_version(dist: Path) -> str:
    """mesa_version of the distribution, as three or four numbers (Windows wants that form)."""
    config = Path(dist) / "_internal" / "config.ini"
    try:
        text = config.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raise InstallerError(f"{config} is missing: {dist} is not a finished MESA distribution.")
    found = re.search(r"^\s*mesa_version\s*[=:]\s*(\S+)", text, re.MULTILINE)
    if not found or not re.fullmatch(r"\d+(\.\d+){1,3}", found.group(1)):
        raise InstallerError(f"{config} has no usable mesa_version.")
    return found.group(1)


def check_distribution(dist: Path, sign: bool) -> None:
    dist = Path(dist)
    if not (dist / "mesa.exe").is_file() or not (dist / "tools").is_dir():
        raise InstallerError(f"{dist} has no mesa.exe and tools folder: build first.")
    if not (dist / "LICENSE.txt").is_file():
        raise InstallerError(f"{dist} has no LICENSE.txt: MESA is not handed out without its license.")
    if sign:
        unsigned = sign_win.files_to_sign(dist)
        if unsigned:
            raise InstallerError(
                f"{len(unsigned)} exe file(s) in {dist} carry no signature, {unsigned[0].name} among them.\n"
                f"Sign the distribution before it is packaged: devtools\\sign_win.py {dist}")


def write_license_page(dist: Path, target: Path) -> Path:
    """What the installer's license page shows: MESA's own words, then the license it ships."""
    text = LICENSE_HEADER.read_text(encoding="utf-8") + (Path(dist) / "LICENSE.txt").read_text(encoding="utf-8")
    Path(target).write_text(text, encoding="utf-8-sig")     # Inno Setup reads UTF-8 only with the mark
    return Path(target)


def iscc_command(iscc: Path, dist: Path, out_dir: Path, version: str, license_page: Path,
                 sign: bool, fast: bool) -> list[str]:
    cmd = [str(iscc), "/Qp",
           f"/DAppVersion={version}", f"/DSourceDir={dist}", f"/DOutputDir={out_dir}",
           f"/DOutputName=MESA-{version}-setup", f"/DLicenseText={license_page}"]
    if fast:
        cmd += ["/DCompression=lzma2/fast", "/DSolid=no"]
    if sign:
        # Inno Setup calls this for the uninstaller and for the installer. $q is a quote, $f the file.
        cmd += [f"/DSignToolName={SIGN_TOOL}",
                f"/S{SIGN_TOOL}=$q{sys.executable}$q $q{Path(__file__).resolve()}$q --sign-file $f"]
    return [*cmd, str(ISS)]


def _log(msg: str) -> None:
    print(msg, flush=True)      # flushed, so the lines keep their place among the compiler's own


def build_installer(dist: Path = DEFAULT_DIST, out_dir: Path | None = None, sign: bool = False,
                    fast: bool = False, log=_log) -> Path:
    dist = Path(dist).resolve()
    out_dir = Path(out_dir).resolve() if out_dir else dist.parent
    iscc = find_iscc()
    if iscc is None:
        raise InstallerError("ISCC.exe was not found. Install Inno Setup 6:\n"
                             "  winget install -e --id JRSoftware.InnoSetup")
    version = dist_version(dist)
    check_distribution(dist, sign)
    if sign:
        sign_win.load_signer()      # a missing signing.ini stops here, not after the compression
    else:
        log("[installer] NOTE: the installer will not be signed. SmartScreen warns about an unsigned installer.")
    target = out_dir / f"MESA-{version}-setup.exe"
    log(f"[installer] Packaging {dist} as {target}" + (" (light compression)" if fast else ""))
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        page = write_license_page(dist, Path(tmp) / "license_page.txt")
        done = subprocess.run(iscc_command(iscc, dist, out_dir, version, page, sign, fast))
    if done.returncode != 0 or not target.is_file():
        raise InstallerError(f"Inno Setup failed (exit code {done.returncode}).")
    if sign and not sign_win.has_signature(target):
        raise InstallerError(f"{target} carries no signature although signing was asked for.")
    log(f"[installer] {target.name}: {target.stat().st_size / 1e6:.0f} MB, "
        f"{'signed' if sign else 'NOT signed'}, {time.perf_counter() - started:.0f}s")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description="Package a Windows distribution folder as an installer.")
    ap.add_argument("folder", nargs="?", default=str(DEFAULT_DIST), help=f"the distribution (default: {DEFAULT_DIST})")
    ap.add_argument("--out", default=None, help="folder for the installer (default: beside the distribution)")
    ap.add_argument("--sign", action=argparse.BooleanOptionalAction,
                    default=os.environ.get("MESA_SIGN", "0").strip().lower() not in {"", "0", "false", "no"},
                    help="sign the installer and its uninstaller (default: on when MESA_SIGN is set)")
    ap.add_argument("--fast", action="store_true", help="light compression, for trying the script")
    ap.add_argument("--sign-file", default=None, help=argparse.SUPPRESS)     # called by Inno Setup
    ns = ap.parse_args()
    try:
        if ns.sign_file:
            sign_win.sign_files([Path(ns.sign_file)], sign_win.load_signer())
        else:
            build_installer(Path(ns.folder), ns.out, sign=ns.sign, fast=ns.fast)
    except (InstallerError, sign_win.SigningError) as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
