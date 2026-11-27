#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authenticode-sign a Windows distribution folder.

Who signs is described in secrets/signing.ini, which is in neither git nor a build:

    [signing]
    ; Azure Artifact Signing (the key stays with Microsoft; log in first with `az login`)
    endpoint = https://weu.codesigning.azure.net
    account  = <Artifact Signing account name>
    profile  = <certificate profile name>

    ; or, instead of the three above, a certificate in the Windows store or on a token
    ; thumbprint = <40 hex characters>

    ; optional
    ; timestamp_url = http://timestamp.acs.microsoft.com
    ; signtool = <path to signtool.exe>
    ; dlib = <path to x64\\Azure.CodeSigning.Dlib.dll>
    ; verify = no        (only for a self-signed test certificate, which Windows does not trust)

Usage:
    sign_win.py <folder>            sign <folder>\\*.exe and <folder>\\tools\\*.exe
    sign_win.py <folder> --all      also every exe, dll and pyd in it that carries no signature
    sign_win.py --check             sign one throwaway file, to see that the signer answers

A file that already carries a signature is left alone, so a run can be repeated.
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

DEVTOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = DEVTOOLS_DIR.parent / "secrets" / "signing.ini"
DEFAULT_TIMESTAMP_URL = "http://timestamp.acs.microsoft.com"
PE_SUFFIXES = (".exe", ".dll", ".pyd")
BATCH = 40      # files per signtool call; keeps the command line far below its limit

# The dlib tries every way of logging in to Azure in turn. Left in: environment
# variables (a service principal) and the `az login` session. The rest only add waiting.
EXCLUDED_CREDENTIALS = [
    "ManagedIdentityCredential", "WorkloadIdentityCredential", "SharedTokenCacheCredential",
    "VisualStudioCredential", "VisualStudioCodeCredential", "AzurePowerShellCredential",
    "AzureDeveloperCliCredential", "InteractiveBrowserCredential",
]


class SigningError(RuntimeError):
    pass


@dataclass
class Signer:
    signtool: Path
    sign_args: list[str]
    verify: bool = True
    describe: str = ""
    metadata: dict | None = None      # Azure only: written to a file for /dmdf at signing time
    env: dict | None = None           # Azure only: a PATH with az on it, when the shell's has none
    _tmp: tempfile.TemporaryDirectory | None = field(default=None, repr=False)

    def command(self, files: list[Path]) -> list[str]:
        args = list(self.sign_args)
        if self.metadata is not None:
            if self._tmp is None:
                self._tmp = tempfile.TemporaryDirectory(prefix="mesa_sign_")
                (Path(self._tmp.name) / "metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")
            args += ["/dmdf", str(Path(self._tmp.name) / "metadata.json")]
        return [str(self.signtool), "sign", *args, *[str(f) for f in files]]


def has_signature(path: Path) -> bool | None:
    """True if the PE file carries an embedded signature, None if it is not a PE file."""
    try:
        with open(path, "rb") as fh:
            dos = fh.read(0x40)
            if len(dos) < 0x40 or dos[:2] != b"MZ":
                return None
            fh.seek(int.from_bytes(dos[0x3C:0x40], "little"))
            head = fh.read(24 + 240)
    except OSError:
        return None
    if head[:4] != b"PE\0\0" or len(head) < 26:
        return None
    magic = int.from_bytes(head[24:26], "little")
    directories = {0x10B: 24 + 96, 0x20B: 24 + 112}.get(magic)      # PE32, PE32+
    if directories is None or len(head) < directories + 5 * 8:
        return None
    if int.from_bytes(head[directories - 4:directories], "little") <= 4:
        return False
    security = directories + 4 * 8      # data directory 4: the certificate table
    return int.from_bytes(head[security + 4:security + 8], "little") > 0


def files_to_sign(root: Path, everything: bool = False) -> list[Path]:
    """The unsigned files to sign: the program's own exe files, or with everything=True
    every exe, dll and pyd in the folder."""
    root = Path(root)
    if everything:
        candidates = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in PE_SUFFIXES]
    else:
        candidates = [*root.glob("*.exe"), *(root / "tools").glob("*.exe")]
    return sorted(p for p in candidates if has_signature(p) is False)


def find_signtool() -> Path | None:
    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10" / "bin"

    def version(p: Path) -> tuple:
        return tuple(int(x) for x in p.parent.parent.name.split(".") if x.isdigit())
    found = sorted(kits.glob("10.*/x64/signtool.exe"), key=version)
    return found[-1] if found else None


def find_dlib() -> Path | None:
    for var in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        base = Path(os.environ.get(var, "")) / "Microsoft"
        if not os.environ.get(var) or not base.is_dir():
            continue
        for folder in base.glob("*SigningClientTools*"):
            found = sorted(folder.rglob("Azure.CodeSigning.Dlib.dll"),
                           key=lambda p: "x64" not in [part.lower() for part in p.parts])
            if found:
                return found[0]
    return None


def find_azure_cli() -> Path | None:
    """The folder with az.cmd when az is not on PATH, else None. The dlib logs in through az and
    reports "Azure CLI not installed" from a shell that was started before az was installed."""
    if shutil.which("az"):
        return None
    for var in ("ProgramFiles", "ProgramFiles(x86)"):
        wbin = Path(os.environ.get(var, "")) / "Microsoft SDKs" / "Azure" / "CLI2" / "wbin"
        if os.environ.get(var) and (wbin / "az.cmd").is_file():
            return wbin
    return None


def load_signer(config_path: Path | None = None) -> Signer:
    config_path = Path(config_path or DEFAULT_CONFIG)
    if not config_path.is_file():
        raise SigningError(f"{config_path} is missing. See the top of devtools/sign_win.py for what goes in it.")
    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    if not parser.has_section("signing"):
        raise SigningError(f"{config_path} has no [signing] section.")
    cfg = parser["signing"]

    signtool = Path(cfg["signtool"]) if cfg.get("signtool") else find_signtool()
    if signtool is None or not signtool.is_file():
        raise SigningError("signtool.exe was not found. Install the Windows SDK, or set signtool = <path> in signing.ini.")

    timestamp_url = cfg.get("timestamp_url", DEFAULT_TIMESTAMP_URL).strip()
    args = ["/fd", "SHA256"]
    if timestamp_url:
        args += ["/tr", timestamp_url, "/td", "SHA256"]
    verify = cfg.get("verify", "yes").strip().lower() not in {"0", "no", "false"}

    if cfg.get("account"):
        missing = [k for k in ("endpoint", "profile") if not cfg.get(k)]
        if missing:
            raise SigningError(f"signing.ini: {', '.join(missing)} must be set together with account.")
        if not timestamp_url:
            raise SigningError("signing.ini: timestamp_url must not be empty; the certificate lasts three days.")
        dlib = Path(cfg["dlib"]) if cfg.get("dlib") else find_dlib()
        if dlib is None or not dlib.is_file():
            raise SigningError(
                "Azure.CodeSigning.Dlib.dll was not found. Install it with\n"
                "  winget install -e --id Microsoft.Azure.ArtifactSigningClientTools\n"
                "or set dlib = <path> in signing.ini.")
        metadata = {
            "Endpoint": cfg["endpoint"].strip(),
            "CodeSigningAccountName": cfg["account"].strip(),
            "CertificateProfileName": cfg["profile"].strip(),
            "ExcludeCredentials": EXCLUDED_CREDENTIALS,
        }
        wbin = find_azure_cli()
        env = {**os.environ, "PATH": os.environ.get("PATH", "") + os.pathsep + str(wbin)} if wbin else None
        return Signer(signtool, args + ["/dlib", str(dlib)], verify,
                      f"Azure Artifact Signing, profile {metadata['CertificateProfileName']}", metadata, env)

    if cfg.get("thumbprint"):
        thumbprint = cfg["thumbprint"].replace(" ", "").strip()
        return Signer(signtool, args + ["/sha1", thumbprint], verify, f"certificate {thumbprint[:8]}…")

    raise SigningError("signing.ini names no signer: set endpoint, account and profile, or thumbprint.")


def _error_tail(output: str, lines: int = 25) -> str:
    """The end of signtool's output without .NET stack frames, which bury the reason."""
    kept = [ln for ln in output.strip().splitlines() if ln.strip() and not ln.lstrip().startswith("at ")]
    return "\n".join(kept[-lines:])


def _run(cmd: list[str], what: str, env: dict | None = None) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    if done.returncode != 0:
        raise SigningError(f"{what} failed (signtool exit code {done.returncode}):\n"
                           f"{_error_tail(done.stdout + chr(10) + done.stderr)}")


def sign_files(files: list[Path], signer: Signer, log=print) -> None:
    for start in range(0, len(files), BATCH):
        batch = files[start:start + BATCH]
        _run(signer.command(batch), "Signing", signer.env)
        log(f"[sign] signed {start + len(batch)} of {len(files)}")
    if not signer.verify:
        log("[sign] NOT verified (verify = no in signing.ini)")
        return
    for start in range(0, len(files), BATCH):
        _run([str(signer.signtool), "verify", "/pa", "/q", *[str(f) for f in files[start:start + BATCH]]],
             "Verifying the signatures")
    log(f"[sign] verified {len(files)} signature(s)")


def sign_tree(root: Path, everything: bool = False, config_path: Path | None = None, log=print) -> int:
    """Sign the distribution in root. Returns the number of files signed."""
    signer = load_signer(config_path)
    files = files_to_sign(root, everything)
    scope = "every unsigned exe, dll and pyd" if everything else "the program's own exe files"
    if not files:
        log(f"[sign] Nothing to sign in {root} ({scope}): all carry a signature already.")
        return 0
    log(f"[sign] Signing {len(files)} file(s) in {root} ({scope}) with {signer.describe}")
    started = time.perf_counter()
    sign_files(files, signer, log)
    log(f"[sign] Done in {time.perf_counter() - started:.1f}s")
    return len(files)


def check(config_path: Path | None = None, log=print) -> None:
    """Sign a throwaway copy of python.exe: does the signer answer today?"""
    signer = load_signer(config_path)
    with tempfile.TemporaryDirectory(prefix="mesa_sign_check_") as tmp:
        probe = Path(tmp) / "sign_check.exe"
        shutil.copy2(sys.executable, probe)
        log(f"[sign] Signing a throwaway file with {signer.describe}")
        sign_files([probe], signer, log)
    log("[sign] The signer answers.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Authenticode-sign a Windows distribution folder.")
    ap.add_argument("folder", nargs="?", help="the distribution, e.g. D:\\dist\\mesa")
    ap.add_argument("--all", action="store_true", help="also every unsigned exe, dll and pyd in the folder")
    ap.add_argument("--check", action="store_true", help="sign one throwaway file and stop")
    ap.add_argument("--config", default=None, help=f"signing.ini to use (default: {DEFAULT_CONFIG})")
    ns = ap.parse_args()
    try:
        if ns.check:
            check(ns.config)
        elif ns.folder:
            if not Path(ns.folder).is_dir():
                raise SigningError(f"{ns.folder} is not a folder.")
            sign_tree(Path(ns.folder), everything=ns.all, config_path=ns.config)
        else:
            ap.error("give a folder, or --check")
    except SigningError as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
