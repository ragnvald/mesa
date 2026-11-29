#!/usr/bin/env python3
"""Start every program in a built MESA and see that it comes up. Windows only.

    .venv_compile\\Scripts\\python.exe devtools\\smoke_start.py [D:\\dist\\mesa]

Each program runs on a desktop of its own that is never shown, so neither its window nor an error
box reaches the screen. It gets a throwaway APPDATA and workspace, runs inside a job object (only
what this script started is ever stopped), and nothing in the distribution may change.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import build_installer

# Programs with a window: file -> text its window title must contain. None: the version the
# build carries, which is the whole title of the main window.
WINDOW_PROGRAMS = {
    "mesa.exe": None,
    "tools/combined_map.exe": "MESA maps",
    "tools/special_focus.exe": "Special focus",
    "tools/segmentation_setup.exe": "Classification (setup)",
}
# Programs without one: they must answer --help and exit cleanly.
CONSOLE_PROGRAMS = ("tools/segmentation_run.exe", "tools/tiles_create_raster.exe")

# Titles of the boxes a program shows when it fails before or instead of its own window.
ERROR_TITLES = ("unhandled exception", "fatal error", "failed to execute", "error")

START_TIMEOUT_S = 180   # a one-file helper unpacks hundreds of MB first
SETTLE_S = 10           # a window that is up must also stay up

_CREATE_SUSPENDED = 0x00000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_GENERIC_ALL = 0x10000000
_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_EXTENDED_LIMITS = 9
_STILL_ACTIVE = 259


class _StartupInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
                ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _win32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    handle, dword, bool_ = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
    enum_proc = ctypes.WINFUNCTYPE(bool_, wintypes.HWND, wintypes.LPARAM)
    startup, started = ctypes.POINTER(_StartupInfo), ctypes.POINTER(_ProcessInformation)
    for function, restype, argtypes in (
        (kernel32.CreateJobObjectW, handle, [ctypes.c_void_p, wintypes.LPCWSTR]),
        (kernel32.SetInformationJobObject, bool_, [handle, ctypes.c_int, ctypes.c_void_p, dword]),
        (kernel32.AssignProcessToJobObject, bool_, [handle, handle]),
        (kernel32.TerminateJobObject, bool_, [handle, wintypes.UINT]),
        (kernel32.CreateProcessW, bool_, [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                          bool_, dword, ctypes.c_void_p, wintypes.LPCWSTR, startup, started]),
        (kernel32.ResumeThread, dword, [handle]),
        (kernel32.GetExitCodeProcess, bool_, [handle, ctypes.POINTER(dword)]),
        (kernel32.CloseHandle, bool_, [handle]),
        (user32.CreateDesktopW, handle, [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p, dword, dword,
                                         ctypes.c_void_p]),
        (user32.CloseDesktop, bool_, [handle]),
        (user32.EnumDesktopWindows, bool_, [handle, enum_proc, wintypes.LPARAM]),
        (user32.GetWindowTextW, ctypes.c_int, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]),
        (user32.IsWindowVisible, bool_, [wintypes.HWND]),
    ):
        function.restype, function.argtypes = restype, argtypes
    return kernel32, user32, enum_proc


class _HiddenRun:
    """One program on the hidden desktop, with everything it starts, until close()."""

    def __init__(self, desktop_name: str, command: list[str], env: dict[str, str], cwd: Path):
        import subprocess
        self.kernel32, _, _ = _win32()
        self.job = self.kernel32.CreateJobObjectW(None, None)
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        if not self.kernel32.SetInformationJobObject(self.job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits),
                                                     ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupInfo(cb=ctypes.sizeof(_StartupInfo), lpDesktop=desktop_name)
        self.info = _ProcessInformation()
        block = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in sorted(env.items())) + "\0")
        line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
        flags = _CREATE_SUSPENDED | _CREATE_UNICODE_ENVIRONMENT
        if not self.kernel32.CreateProcessW(command[0], line, None, None, False, flags, block, str(cwd),
                                            ctypes.byref(startup), ctypes.byref(self.info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.kernel32.AssignProcessToJobObject(self.job, self.info.hProcess):
            error = ctypes.WinError(ctypes.get_last_error())
            self.kernel32.TerminateJobObject(self.job, 1)
            raise error
        self.kernel32.ResumeThread(self.info.hThread)

    def exit_code(self) -> int | None:
        code = wintypes.DWORD()
        self.kernel32.GetExitCodeProcess(self.info.hProcess, ctypes.byref(code))
        return None if code.value == _STILL_ACTIVE else code.value

    def close(self) -> None:
        self.kernel32.TerminateJobObject(self.job, 1)
        for handle in (self.info.hThread, self.info.hProcess, self.job):
            self.kernel32.CloseHandle(handle)


def _window_titles(desktop) -> list[str]:
    _, user32, enum_proc = _win32()
    titles: list[str] = []

    def one(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            text = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, text, 512)
            if text.value:
                titles.append(text.value)
        return True

    user32.EnumDesktopWindows(desktop, enum_proc(one), 0)
    return titles


def judge(titles: list[str], expected: str) -> str:
    """'error' if an error box is up, 'up' if the program's window is, else 'waiting'."""
    lowered = [t.strip().lower() for t in titles]
    if any(t == bad or (bad != "error" and bad in t) for t in lowered for bad in ERROR_TITLES):
        return "error"
    return "up" if any(expected.lower() in t for t in lowered) else "waiting"


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def _check_window(desktop, desktop_name: str, command: list[str], expected: str, env, cwd) -> str | None:
    run = _HiddenRun(desktop_name, command, env, cwd)
    try:
        started = time.monotonic()
        up_since = None
        titles: list[str] = []
        while time.monotonic() - started < START_TIMEOUT_S:
            titles = _window_titles(desktop)
            state = judge(titles, expected)
            if state == "error":
                return f"showed an error box: {titles}"
            if run.exit_code() is not None:
                return f"ended by itself with exit code {run.exit_code()}"
            if state == "up":
                up_since = up_since or time.monotonic()
                if time.monotonic() - up_since >= SETTLE_S:
                    return None
            time.sleep(0.5)
        return f"no window titled '{expected}' after {START_TIMEOUT_S} s; windows seen: {titles}"
    finally:
        run.close()
        time.sleep(2)  # let its windows leave the desktop before the next program


def _check_console(desktop, desktop_name: str, command: list[str], env, cwd) -> str | None:
    run = _HiddenRun(desktop_name, command, env, cwd)
    try:
        started = time.monotonic()
        while time.monotonic() - started < START_TIMEOUT_S:
            code = run.exit_code()
            if code is not None:
                return None if code == 0 else f"exit code {code}"
            titles = _window_titles(desktop)
            if judge(titles, "\0") == "error":
                return f"showed an error box: {titles}"
            time.sleep(0.5)
        return f"did not finish within {START_TIMEOUT_S} s"
    finally:
        run.close()


def check_distribution(dist: Path, log=print) -> list[str]:
    """Start each program found in dist. Returns what went wrong, one line per program."""
    if os.name != "nt":
        raise RuntimeError("smoke_start.py starts Windows programs only")
    dist = Path(dist).resolve()
    _, user32, _ = _win32()
    desktop_name = f"mesa_smoke_{os.getpid()}"
    desktop = user32.CreateDesktopW(desktop_name, None, None, 0, _GENERIC_ALL, None)
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    scratch = Path(tempfile.mkdtemp(prefix="mesa_smoke_"))
    problems: list[str] = []
    try:
        workspace = scratch / "workspace"
        (workspace / "output" / "geoparquet").mkdir(parents=True)
        shutil.copy2(dist / "_internal" / "config.ini", workspace / "config.ini")
        version = build_installer.dist_version(dist)
        pointer = scratch / "appdata" / "MESA" / "workspace.txt"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(str(workspace), encoding="utf-8")
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(("PYTHON", "QT_", "VIRTUAL_ENV", "MESA_", "_PYI", "_MEI"))}
        env["APPDATA"] = str(scratch / "appdata")
        before = _snapshot(dist)

        for relative, title in WINDOW_PROGRAMS.items():
            expected = title or version
            exe = dist / relative
            if not exe.is_file():
                problems.append(f"{relative}: not in the distribution")
                continue
            arguments = [] if relative == "mesa.exe" else ["--original_working_directory", str(workspace)]
            started = time.monotonic()
            problem = _check_window(desktop, desktop_name, [str(exe), *arguments], expected, env, scratch)
            log(f"[start] {relative}: {problem or f'window up ({time.monotonic() - started:.0f} s)'}")
            if problem:
                problems.append(f"{relative}: {problem}")
        for relative in CONSOLE_PROGRAMS:
            exe = dist / relative
            if not exe.is_file():
                problems.append(f"{relative}: not in the distribution")
                continue
            problem = _check_console(desktop, desktop_name, [str(exe), "--help"], env, scratch)
            log(f"[start] {relative}: {problem or 'answers --help'}")
            if problem:
                problems.append(f"{relative}: {problem}")

        after = _snapshot(dist)
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        if changed:
            problems.append(f"starting the programs changed the distribution: {changed[:6]}")
    finally:
        user32.CloseDesktop(desktop)
        shutil.rmtree(scratch, ignore_errors=True)
    return problems


def main(argv: list[str]) -> int:
    dist = Path(argv[0]) if argv else Path("D:/dist/mesa")
    problems = check_distribution(dist)
    for line in problems:
        print(f"[ERROR] {line}")
    print("[start] All programs start." if not problems else f"[start] {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
