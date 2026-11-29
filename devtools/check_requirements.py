#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare the running Python environment with a requirements file.

A raised pin does nothing until somebody installs it, and a build ships what is installed.
Both build scripts run this before they touch anything. See learning.md "A pin is not an
install".

Usage: <the environment's python> devtools/check_requirements.py requirements_compile_win.txt
"""
from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path
from typing import Callable

from packaging.requirements import Requirement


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


def check(path: Path) -> str | None:
    """None when the environment matches the file, otherwise what differs and what to run."""
    problems = mismatches(path)
    if not problems:
        return None
    return ("This Python environment differs from the requirement files:\n  " + "\n  ".join(problems)
            + f'\nBring it up to date with:\n  "{sys.executable}" -m pip install -r "{Path(path)}"')


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_requirements.py <requirements file>")
        return 2
    problem = check(Path(argv[0]))
    print(f"[ERROR] {problem}" if problem else f"{argv[0]}: the environment matches.", flush=True)
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
