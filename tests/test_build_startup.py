"""What keeps a build that cannot start from being published."""
from __future__ import annotations

import sys
from pathlib import Path

DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"
sys.path.insert(0, str(DEVTOOLS))

import build_all  # noqa: E402
import smoke_start  # noqa: E402


def test_tk_is_left_out_of_every_program() -> None:
    for flags in (build_all.FLAGS_MAIN, build_all.FLAGS_HELPER):
        excluded = {flags[i + 1] for i, flag in enumerate(flags[:-1]) if flag == "--exclude-module"}
        assert {"tkinter", "_tkinter"} <= excluded
    wanted = build_all.MESA_INPROCESS_HIDDEN_IMPORTS
    assert not [name for name in wanted if "tkagg" in name.lower() or "tkinter" in name.lower()]


def test_the_start_check_knows_every_program_the_build_makes() -> None:
    source = (DEVTOOLS / "build_all.py").read_text(encoding="utf-8")
    listed = [*smoke_start.WINDOW_PROGRAMS, *smoke_start.CONSOLE_PROGRAMS]
    helpers = {Path(name).stem for name in listed if name.startswith("tools/")}
    block = source[source.index("        helpers = [\n"):source.index("# Optional helper selection")]
    built = {line.strip().strip('",') for line in block.splitlines() if line.strip().startswith('"')}
    assert helpers == built
    assert "mesa.exe" in listed


def test_the_main_window_is_looked_for_by_the_version_it_is_titled_with() -> None:
    assert smoke_start.WINDOW_PROGRAMS["mesa.exe"] is None
    launcher = (DEVTOOLS.parent / "mesa.py").read_text(encoding="utf-8")
    assert 'self.setWindowTitle(mesa_version_display or "MESA")' in launcher
    assert smoke_start.judge(["5.8.0"], "5.8.0") == "up"
    assert smoke_start.judge(["5.7.1"], "5.8.0") == "waiting"  # another version is not this build


def test_an_error_box_counts_as_failure_even_beside_the_right_window() -> None:
    judge = smoke_start.judge
    assert judge(["MESA 5.8.0"], "MESA") == "up"
    assert judge(["Unhandled exception in script"], "MESA") == "error"
    assert judge(["MESA 5.8.0", "Error"], "MESA") == "error"
    assert judge([], "MESA") == "waiting"
    assert judge(["Error log viewer - MESA"], "MESA") == "up"  # the word alone is not an error box
