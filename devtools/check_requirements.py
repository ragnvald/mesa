#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare the running Python environment with a requirements file.

A raised pin does nothing until somebody installs it, and a build ships what is installed.
Both build scripts run this before they touch anything. See learning.md "A pin is not an
install".

Usage: <the environment's python> devtools/check_requirements.py requirements_compile_win.txt
"""
from __future__ import annotations

import importlib
import sys
from importlib import metadata
from pathlib import Path
from typing import Callable

from packaging.requirements import Requirement

# Earlier 3.14 releases have known vulnerabilities in the standard library. A build ships
# the interpreter that runs it, and no requirement file can say which that is.
MINIMUM_PYTHON = (3, 14, 10)
# Taken out of the requirements on purpose: PySide6_Addons brings Qt WebEngine, a whole
# browser engine MESA does not use, and PySide6 depends on it. pip leaves an installed
# package where it is, and the build collects everything under PySide6.
LEFT_OUT = ("PySide6", "PySide6_Addons")
# They share files with this one, so removing them breaks it until it is installed again.
SHARES_FILES_WITH_LEFT_OUT = "PySide6_Essentials"


def read_requirements(path: Path) -> list[Requirement]:
    """The requirements in a file, with the files it includes through -r."""
    path = Path(path).resolve()
    found: list[Requirement] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r ", "--requirement ")):
            found += read_requirements(path.parent / line.split(None, 1)[1].strip())
        elif line.startswith("-"):
            raise ValueError(f"{path.name}: option line not understood: {line}")
        else:
            found.append(Requirement(line))
    return found


def mismatches(path: Path, version_of: Callable[[str], str] = metadata.version,
               environment: dict | None = None) -> list[str]:
    """One line for each requirement the environment does not meet."""
    problems = []
    for req in read_requirements(path):
        if req.marker is not None and not req.marker.evaluate(environment):
            continue
        try:
            installed = version_of(req.name)
        except metadata.PackageNotFoundError:
            problems.append(f"{req.name} is not installed ({req.specifier or 'any version'} is required)")
            continue
        if not req.specifier.contains(installed, prereleases=True):
            problems.append(f"{req.name} {installed} is installed, {req.specifier} is required")
    return problems


def check(path: Path, version_of: Callable[[str], str] = metadata.version,
          python: tuple = sys.version_info,
          load: Callable[[str], object] = importlib.import_module) -> str | None:
    """None when the environment is fit to build from, otherwise what differs and what to run."""
    problems, advice = [], []
    if tuple(python[:3]) < MINIMUM_PYTHON:
        wanted = ".".join(map(str, MINIMUM_PYTHON))
        problems.append(f"Python {'.'.join(map(str, python[:3]))} is running, {wanted} or newer is required")
        advice.append(f"Install Python {wanted} or newer (Windows: pymanager install --update 3.14).")
    left = []
    for name in LEFT_OUT:
        try:
            version_of(name)
        except metadata.PackageNotFoundError:
            continue
        left.append(name)
        problems.append(f"{name} is installed but no longer used")
    broken = False
    try:
        load("PySide6.QtWidgets")
    except ImportError as exc:
        broken = True
        problems.append(f"Qt does not load: {exc}")
    differing = mismatches(path, version_of)
    problems += differing
    if left or broken:
        remove = " ".join([*left, SHARES_FILES_WITH_LEFT_OUT])
        advice.append(f'"{sys.executable}" -m pip uninstall -y {remove}')
    if left or broken or differing:
        advice.append(f'"{sys.executable}" -m pip install -r "{Path(path)}"')
    if not problems:
        return None
    return ("This Python environment is not the one to build from:\n  " + "\n  ".join(problems)
            + "\nBring it up to date with:\n  " + "\n  ".join(advice))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_requirements.py <requirements file>")
        return 2
    problem = check(Path(argv[0]))
    print(f"[ERROR] {problem}" if problem else f"{argv[0]}: the environment matches.", flush=True)
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
