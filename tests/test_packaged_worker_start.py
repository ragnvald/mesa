"""A packaged build's worker processes run mesa.py as __main__; they must leave at
freeze_support(), before the start-up routine touches the data folder."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Stands in for PyInstaller's freeze_support, which takes a worker over and exits.
CHILD = """
import multiprocessing, runpy, sys
def take_over():
    raise SystemExit(7)
multiprocessing.freeze_support = take_over
runpy.run_path(sys.argv[1], run_name="__main__")
"""


def test_a_worker_leaves_before_the_data_folder_is_touched(tmp_path: Path) -> None:
    # A copy, so that a failure bootstraps this folder and not the repository.
    shutil.copy2(ROOT / "mesa.py", tmp_path / "mesa.py")
    shutil.copy2(ROOT / "config.ini", tmp_path / "config.ini")
    shutil.copytree(ROOT / "code", tmp_path / "code", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MESA_SKIP_VENV_RELAUNCH="1",
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("MESA_BASE_DIR", None)

    done = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / "mesa.py")],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)

    assert done.returncode == 7, done.stderr[-2000:]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["code", "config.ini", "mesa.py"]
