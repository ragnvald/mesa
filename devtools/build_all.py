#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)

def fail(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", flush=True)
    sys.exit(code)


def oslo_now() -> datetime:
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo("Europe/Oslo"))
        except Exception:
            pass
    return datetime.now()


# Per-task build durations (seconds), keyed by label e.g. "helper:combined_map".
# Written from worker threads during parallel builds, so guard with a lock.
_BUILD_TIMINGS: dict[str, float] = {}
_BUILD_TIMINGS_LOCK = threading.Lock()


def record_timing(label: str, seconds: float) -> None:
    with _BUILD_TIMINGS_LOCK:
        _BUILD_TIMINGS[label] = seconds


def append_build_history(started_at: datetime, total_seconds: float) -> None:
    """Append one build record to a persistent history log.

    Lives at DIST_FOLDER_ROOT (D:/dist), which - unlike FINAL_DIST and
    BUILD_FOLDER_ROOT - is wiped by neither a main build nor MESA_BUILD_CLEAN,
    so durations accumulate across runs for comparison. Best-effort: a logging
    failure must never fail the build.
    """
    history_path = DIST_FOLDER_ROOT / "build_history.log"
    try:
        with _BUILD_TIMINGS_LOCK:
            timings = dict(_BUILD_TIMINGS)
        stamp = started_at.strftime("%Y-%m-%d %H:%M:%S %z").strip()
        scope = f"helpers={BUILD_HELPERS} main={BUILD_MAIN} parallel={BUILD_PARALLEL} clean={CLEAN_BUILD}"
        lines = [f"{stamp} | {scope} | total {total_seconds:.1f}s"]
        for label in sorted(timings):
            lines.append(f"    {label:<32} {timings[label]:.1f}s")
        DIST_FOLDER_ROOT.mkdir(parents=True, exist_ok=True)
        with open(history_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        log(f"Build history appended: {history_path}")
    except Exception as exc:  # noqa: BLE001 - never let logging fail the build
        log(f"[WARN] Could not write build history to '{history_path}': {exc}")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DEVTOOLS_DIR = Path(__file__).resolve().parent       # ...\mesa\devtools
PROJECT_ROOT = DEVTOOLS_DIR.parent                   # ...\mesa
CODE_DIR = PROJECT_ROOT / "code"                     # ...\mesa\code
PARENT_DIR = PROJECT_ROOT.parent                     # ...\wingide

# Build/dist roots live at the root of the D drive (outside d:\code) so that
# repo-tree tooling and IDE indexers don't see large generated artifacts.
BUILD_FOLDER_ROOT = Path("D:/build")
DIST_FOLDER_ROOT  = Path("D:/dist")
FINAL_DIST        = DIST_FOLDER_ROOT / "mesa"
TOOLS_DIST        = FINAL_DIST / "tools"

APP_NAME = "mesa"
ONEDIR_SUBDIR = FINAL_DIST / APP_NAME  # PyInstaller onedir output folder

# By default, keep the PyInstaller work folders to enable incremental builds.
# Set MESA_BUILD_CLEAN=1 to force a full rebuild (slower, but guarantees no stale artifacts).
CLEAN_BUILD = os.environ.get("MESA_BUILD_CLEAN", "0").strip().lower() in {"1", "true", "yes"}

# Build toggles (defaults keep current behavior)
BUILD_HELPERS = os.environ.get("MESA_BUILD_HELPERS", "1").strip().lower() not in {"0", "false", "no"}
BUILD_MAIN = os.environ.get("MESA_BUILD_MAIN", "1").strip().lower() not in {"0", "false", "no"}

# Parallelism: how many PyInstaller invocations may run concurrently.
# Each parallel PyInstaller analysis transiently holds the full module graph
# (~2 GB on the GIS-heavy helpers), so RAM is usually the gating constraint.
# Recommended: 4 on 16-core / 64+ GB hosts; 2 on 8-core / 32 GB; 1 on
# constrained machines or in CI. Default tuned for the primary dev box
# (16 logical cores, 128 GB RAM); override with MESA_BUILD_PARALLEL=N
# (e.g. =1 to fall back to sequential on a smaller host or in CI).
_DEFAULT_PARALLEL = "4"

def _resolve_parallel() -> int:
    raw = os.environ.get("MESA_BUILD_PARALLEL", _DEFAULT_PARALLEL).strip()
    try:
        n = int(raw)
    except ValueError:
        log(f"[NOTE] Invalid MESA_BUILD_PARALLEL='{raw}', "
            f"falling back to {_DEFAULT_PARALLEL}")
        return int(_DEFAULT_PARALLEL)
    return max(1, n)

BUILD_PARALLEL = _resolve_parallel()

# Signing: off unless asked for. MESA_SIGN=1 signs mesa.exe and tools/*.exe;
# MESA_SIGN=all also signs every exe, dll and pyd that carries no signature.
# Who signs is in secrets/signing.ini, see devtools/sign_win.py.
SIGN_MODE = os.environ.get("MESA_SIGN", "0").strip().lower()

# Helper dependency strategy:
# - Default: per-helper detection to keep bundles smaller.
# - Set MESA_HELPERS_FULL_DEPS=1 to bundle full dependency stacks for all helpers.
HELPERS_FULL_DEPS = os.environ.get("MESA_HELPERS_FULL_DEPS", "0").strip().lower() in {"1", "true", "yes"}

# Compression toggle for onefile helpers:
# - Compressed (default): smaller .exe, slower startup (decompression overhead)
# - Uncompressed: larger .exe, faster startup (no decompression, less AV scanning)
# Set MESA_NO_COMPRESS=1 to build uncompressed helpers for faster startup.
NO_COMPRESS = os.environ.get("MESA_NO_COMPRESS", "0").strip().lower() in {"1", "true", "yes"}
AUTO_CLEAN_LOCAL_TMP_DIRS = os.environ.get("MESA_CLEAN_LOCAL_TMP_DIRS", "1").strip().lower() not in {"0", "false", "no"}

LOCAL_TMP_DIR_PATTERNS = (
    ".tmpbuild*",
    ".tmpdist*",
)

def resolve_main_script() -> Path:
    """
    Locate the mesa entry-point. Prefer code/mesa.py, but fall back to the
    repo root where the real one currently lives.
    """
    candidates = [
        CODE_DIR / f"{APP_NAME}.py",
        PROJECT_ROOT / f"{APP_NAME}.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n  - ".join(str(c) for c in candidates)
    fail(f"Could not find '{APP_NAME}.py'. Searched:\n  - {searched}")


def resolve_app_icon() -> Path | None:
    candidates = [
        PROJECT_ROOT / "system_resources" / "mesa.ico",
        CODE_DIR / "system_resources" / "mesa.ico",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None

# ---------------------------------------------------------------------------
# Setup / Cleanup
# ---------------------------------------------------------------------------
def cleanup_local_tmp_dirs() -> None:
    """Remove leftover root-level tmp folders from ad-hoc PyInstaller runs.

    The official build uses D:/build and D:/dist. This cleanup targets
    only repo-root directories named like `.tmpbuild*` and `.tmpdist*`.
    """

    if not AUTO_CLEAN_LOCAL_TMP_DIRS:
        log("[NOTE] Skipping local tmp dir cleanup (MESA_CLEAN_LOCAL_TMP_DIRS=0).")
        return

    removed = 0
    for pattern in LOCAL_TMP_DIR_PATTERNS:
        for candidate in PROJECT_ROOT.glob(pattern):
            if not candidate.is_dir():
                continue
            try:
                shutil.rmtree(candidate, ignore_errors=False)
                log(f"Removed leftover local tmp dir: {candidate}")
                removed += 1
            except Exception as exc:
                log(f"[WARN] Could not remove local tmp dir '{candidate}': {exc}")

    if removed == 0:
        log("No leftover local tmp dirs found in project root.")


def clean_and_prepare() -> None:
    log("Preparing build folders...")
    cleanup_local_tmp_dirs()

    # IMPORTANT:
    # - When building the main app (mesa.exe), we want a clean dist to avoid stale DLLs/files.
    # - When building helpers only (MESA_BUILD_MAIN=0), do NOT wipe FINAL_DIST, otherwise we
    #   unintentionally delete an existing mesa.exe distribution.
    if BUILD_MAIN:
        log(f"Cleaning previous dist for main build: {FINAL_DIST}")
        # Only remove our app’s dist folder (keep siblings under dist/)
        shutil.rmtree(FINAL_DIST, ignore_errors=True)
    else:
        log(f"[NOTE] BUILD_MAIN=0 -> preserving existing dist folder (if any): {FINAL_DIST}")

    # Optionally remove build cache to force a clean rebuild.
    if CLEAN_BUILD:
        shutil.rmtree(BUILD_FOLDER_ROOT, ignore_errors=True)

    BUILD_FOLDER_ROOT.mkdir(parents=True, exist_ok=True)
    # Pre-create the shared helper-specs directory so parallel PyInstaller
    # subprocesses don't race on its creation (WinError 183 when two helpers
    # call os.makedirs at the same time after a clean build).
    (BUILD_FOLDER_ROOT / "helper_specs").mkdir(parents=True, exist_ok=True)
    FINAL_DIST.mkdir(parents=True, exist_ok=True)
    TOOLS_DIST.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# PyInstaller
# ---------------------------------------------------------------------------
def _pyinstaller_log_level() -> str:
    """Return a PyInstaller log level.

    Default is WARN to keep helper builds concise. Override via env var:
      MESA_PYINSTALLER_LOG_LEVEL=INFO
    """

    raw = os.environ.get("MESA_PYINSTALLER_LOG_LEVEL", "WARN").strip().upper()
    if raw == "WARNING":
        raw = "WARN"

    allowed = {"TRACE", "DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"}
    if raw not in allowed:
        log(f"[NOTE] Invalid MESA_PYINSTALLER_LOG_LEVEL='{raw}', using WARN")
        return "WARN"

    return raw

def ensure_pyinstaller() -> None:
    try:
        import PyInstaller  # noqa: F401
        from PyInstaller.__main__ import run as _run  # noqa: F401
    except Exception as e:
        fail(
            "PyInstaller is missing. Activate your venv and run:\n"
            "  pip install -U pyinstaller pyinstaller-hooks-contrib\n"
            f"Details: {e}"
        )

def ensure_pinned_environment() -> None:
    """Stop, before anything is emptied, unless this interpreter holds the pinned packages."""
    try:
        import check_requirements
    except ImportError as exc:
        fail(f"Cannot check the build environment ({exc}). Use .venv_compile, see devtools/setup_venvs.bat.")
    problem = check_requirements.check(PROJECT_ROOT / "requirements_compile_win.txt")
    if problem:
        fail(problem)

def run_pyinstaller(args: list[str]) -> None:
    # Each invocation runs as its own subprocess. This is required for parallel
    # builds (PyInstaller leaves global module state in the parent, so two
    # in-process runs cannot safely overlap), and matches PyInstaller's
    # documented "one process per build" model. The subprocess inherits stdio
    # so users still see PyInstaller's progress in the build log.
    #
    # The '-c' launcher bumps the recursion limit before importing PyInstaller.
    # MESA's import graph (PySide6 + pywebview + GIS stack) is deep enough that
    # PyInstaller's analysis step blows past Python's default 1000-frame limit
    # on some helpers (asset_map_view in particular).
    env = os.environ.copy()
    # Avoid picking up stray user-site packages (e.g., lingering CuPy).
    env.setdefault("PYTHONNOUSERSITE", "1")
    launcher = (
        "import sys; "
        "sys.setrecursionlimit(20000); "
        "from PyInstaller.__main__ import run; "
        "raise SystemExit(run() or 0)"
    )
    cmd = [sys.executable, "-c", launcher, *args]
    log("PyInstaller " + " ".join(args))
    completed = subprocess.run(cmd, env=env)
    if completed.returncode != 0:
        raise RuntimeError(
            f"PyInstaller failed (exit code {completed.returncode}). "
            "See the lines above for the underlying error."
        )

def add_data_arg(src_path: Path, dest_name: str) -> list[str]:
    """Build a --add-data argument. On Windows, separator is ';'."""
    return ["--add-data", f"{str(src_path)}{os.pathsep}{dest_name}"]

def tcltk_data_args() -> list[str]:
    """Return --add-data args to bundle Tcl/Tk runtime data.

    PyInstaller's tkinter runtime hook expects these folders to exist under
    sys._MEIPASS (onedir: typically <dist>/_internal/):
      - _tcl_data
      - _tk_data

    On some setups, the default hook detection can fail, producing:
      Failed to execute script 'pyi_rth__tkinter' ... Tk data directory ... not found
    """

    if os.environ.get("MESA_SKIP_TCLTK", "0").strip().lower() in {"1", "true", "yes"}:
        log("[NOTE] MESA_SKIP_TCLTK=1 -> skipping Tcl/Tk data collection")
        return []

    try:
        from tkinter import Tcl  # type: ignore
    except Exception as e:
        log(f"[NOTE] tkinter not available in build environment; skipping Tcl/Tk data collection. Details: {e}")
        return []

    tcl = Tcl()

    tcl_dir: Path | None = None
    tk_dir: Path | None = None

    try:
        # Typically returns .../tcl/tcl8.6
        tcl_dir = Path(tcl.eval("info library"))
    except Exception as e:
        log(f"[NOTE] Could not resolve Tcl 'info library'; skipping Tcl/Tk data collection. Details: {e}")
        return []

    try:
        # Load Tk into the interpreter (does not need to open a window).
        tcl.eval("package require Tk")
        tk_dir = Path(tcl.eval("set tk_library"))
    except Exception:
        # Fallback: infer from Tcl layout
        candidate = (tcl_dir.parent / "tk8.6")
        if candidate.exists():
            tk_dir = candidate

    args: list[str] = []

    if tcl_dir and tcl_dir.exists():
        log(f"Including Tcl data: {tcl_dir} -> _tcl_data")
        args += add_data_arg(tcl_dir, "_tcl_data")
    else:
        log(f"[NOTE] Tcl data dir not found: {tcl_dir}")

    if tk_dir and tk_dir.exists():
        log(f"Including Tk data: {tk_dir} -> _tk_data")
        args += add_data_arg(tk_dir, "_tk_data")
    else:
        log(f"[NOTE] Tk data dir not found: {tk_dir}")

    return args

# ---------------------------------------------------------------------------
# Build profiles
#   Helpers: full GIS stack, onefile
#   Main: lean (no GIS), onedir then flattened to FINAL_DIST
# ---------------------------------------------------------------------------
COLLECT_PYSIDE6 = [
    # PySide6 ships Qt plugins, platform themes, and shared libraries.
    "--collect-all", "PySide6",
]

COLLECT_GIS_STACK = [
    "--collect-all", "shapely",
    "--collect-all", "pyproj",
    "--collect-all", "pyogrio",
    "--collect-submodules", "geopandas",
]

COLLECT_PANDAS = [
    "--collect-data", "pandas",      # data only, avoid tests
]

COLLECT_PYARROW = [
    "--collect-data", "pyarrow",     # data only, avoid tests
]

COLLECT_H3 = [
    "--collect-all", "h3",
]

COLLECT_WEBVIEW = [
    "--collect-all", "webview",
]

COLLECT_DOCX = [
    # python-docx uses package data (templates). Collect-all ensures those
    # resources are bundled into frozen helper executables.
    "--collect-all", "docx",
]

# Multivariate segmentation (segmentation_run) — clustering + spatial regionalisation.
# Heavy and only needed by segmentation_run, so it is bundled per-helper (never into
# mesa.exe). The Classification engine uses Gaussian Mixture Models (sklearn) on the
# (importance, susceptibility) histogram; scipy is sklearn's heavy dependency. The old
# spatial-clustering stack (libpysal/spopt/hdbscan) is no longer used and is dropped.
COLLECT_SKLEARN = [
    "--collect-all", "sklearn",
    "--collect-all", "scipy",
]

# setuptools/pkg_resources runtime deps
#
# PyInstaller may bundle pkg_resources (via transitive deps), which in newer
# setuptools versions imports jaraco.* modules at runtime. If these aren't
# bundled, frozen helpers can fail immediately with:
#   ModuleNotFoundError: No module named 'jaraco'
#
# NOTE: 'jaraco' is a namespace package; bundling the concrete subpackages is
# more reliable than trying to collect the namespace root.
PKG_RESOURCES_HIDDEN_IMPORTS: list[str] = [
    "--hidden-import", "jaraco.text",
    "--hidden-import", "jaraco.functools",
    "--hidden-import", "jaraco.context",
    "--hidden-import", "more_itertools",
    "--hidden-import", "platformdirs",
    "--hidden-import", "autocommand",
    "--hidden-import", "backports.tarfile",
]
HELPER_EXCLUDES = [
    "--exclude-module", "cupy",
    "--exclude-module", "cupy_backends",
    "--exclude-module", "numba",
    "--exclude-module", "pandas.tests",
    "--exclude-module", "pyarrow.tests",
    "--exclude-module", "matplotlib.tests",
    "--exclude-module", "pytest",
    "--exclude-module", "scipy",
    "--exclude-module", "IPython",
    "--exclude-module", "jedi",
    "--exclude-module", "pysqlite2",
    "--exclude-module", "MySQLdb",
    "--exclude-module", "psycopg2",
    # Exclude Android platform to avoid jnius warnings (Windows-only app)
    "--exclude-module", "jnius",
    "--exclude-module", "webview.platforms.android",
]

MAIN_COLLECTS = [
    # Core data stack
    "--collect-data", "pandas",
    "--collect-data", "pyarrow",
    # PySide6 ships Qt plugins, platform themes, and shared libraries.
    "--collect-all", "PySide6",
    # Full GIS stack - required by the 7 helpers that now run in-process inside mesa.exe
    "--collect-all", "shapely",
    "--collect-all", "pyproj",
    "--collect-all", "pyogrio",
    "--collect-submodules", "geopandas",
    # Chart rendering (atlas_manage, analysis_present, report_generate)
    "--collect-all", "matplotlib",
    # Word-document generation (report_generate)
    "--collect-all", "docx",
    # H3 geospatial indexing (geocode_manage)
    "--collect-all", "h3",
    # Excel I/O: pandas.read_excel/to_excel lazily import openpyxl (+ et_xmlfile),
    # which PyInstaller's static analysis misses — without these, loading the asset
    # vulnerability settings.xlsx in processing_setup fails silently in the frozen
    # app. openpyxl must be >= 3.1.5 (pandas refuses older); see requirements_*.txt.
    "--collect-submodules", "openpyxl",
    "--hidden-import", "et_xmlfile",
]
MAIN_EXCLUDES = [
    "--exclude-module", "cupy",
    "--exclude-module", "cupy_backends",
    "--exclude-module", "numba",
    "--exclude-module", "pandas.tests",
    "--exclude-module", "pyarrow.tests",
    "--exclude-module", "matplotlib.tests",
    "--exclude-module", "pytest",
    "--exclude-module", "scipy",
    "--exclude-module", "IPython",
    "--exclude-module", "jedi",
    "--exclude-module", "pysqlite2",
    "--exclude-module", "MySQLdb",
    "--exclude-module", "psycopg2",
    "--exclude-module", "tkinterweb",
    "--exclude-module", "influxdb_client",
]

FLAGS_HELPER = [
    "--windowed",
    "--noconfirm",
    "--onefile",
    f"--log-level={_pyinstaller_log_level()}",
] + HELPER_EXCLUDES

# Add compression flags based on NO_COMPRESS setting
if NO_COMPRESS:
    FLAGS_HELPER.extend(["--noupx", "--no-compress"])

if CLEAN_BUILD:
    FLAGS_HELPER.insert(4, "--clean")

_HELPER_SOURCE_CACHE: dict[str, str] = {}

def _read_helper_source(basename: str) -> str:
    cached = _HELPER_SOURCE_CACHE.get(basename)
    if cached is not None:
        return cached
    pyfile = CODE_DIR / f"{basename}.py"
    try:
        text = pyfile.read_text(encoding="utf-8")
    except Exception:
        try:
            text = pyfile.read_text(encoding="latin-1")
        except Exception:
            text = ""
    _HELPER_SOURCE_CACHE[basename] = text
    return text

def _imports_any_module(source_text: str, module_names: set[str]) -> bool:
    """Best-effort detection of 'import X' / 'from X import ...' patterns."""
    if not source_text:
        return False
    # Keep it simple + fast: regex on lines. This intentionally ignores dynamic imports.
    import re

    # Precompile a single regex that matches any of the module names.
    # Examples matched:
    #   import geopandas as gpd
    #   from shapely.geometry import box
    mods = "|".join(re.escape(m) for m in sorted(module_names, key=len, reverse=True))
    pattern = re.compile(rf"^\s*(?:from|import)\s+(?:{mods})(?:\s|\.|$)", re.MULTILINE)
    return pattern.search(source_text) is not None

def _mentions_any(source_text: str, needles: set[str]) -> bool:
    if not source_text:
        return False
    lower = source_text.lower()
    return any(n.lower() in lower for n in needles)

def helper_collects_for(basename: str) -> list[str]:
    """Return collect flags for a helper tool.

    Goal: keep most helper EXEs smaller/faster to build by only bundling large
    dependency stacks when the script actually needs them.

    Some helpers lazy-import GIS (geopandas, shapely, etc.) to speed up UI init.
    We still bundle GIS if we detect top-level imports OR if the helper's purpose
    clearly requires spatial processing.
    """

    if HELPERS_FULL_DEPS:
        collects: list[str] = []
        collects += COLLECT_PYSIDE6
        collects += PKG_RESOURCES_HIDDEN_IMPORTS
        collects += COLLECT_GIS_STACK
        collects += COLLECT_PANDAS
        collects += COLLECT_PYARROW
        collects += COLLECT_WEBVIEW
        collects += COLLECT_H3
        collects += COLLECT_DOCX
        return collects

    src = _read_helper_source(basename)

    # Helpers that don't bundle GIS (either they don't use it, or they lazy-import it)
    # - geocode_manage: UI-focused helper with lightweight startup and selective GIS usage
    #
    # Note: PyInstaller may still show warnings like "Datas for pyproj not found" for
    # lazy-import helpers because it scans source code, but no GIS code is actually bundled.
    never_gis = {
        "geocode_manage",
    }
    uses_gis = (
        basename not in never_gis
        and _imports_any_module(src, {"geopandas", "shapely", "pyogrio", "pyproj"})
    )

    # Some helpers depend on pywebview for their main UI. Keep these explicit so
    # packaging does not rely only on import-pattern detection.
    force_webview = {
        "analysis_setup",
        "combined_map",
        "line_manage",
        "special_focus",   # hosts line_manage + analysis_setup as iframe tabs
    }
    uses_webview = basename in force_webview or _imports_any_module(src, {"webview"})

    # PySide6 (Qt) is large (~100 MB). Only the helpers that actually render a Qt
    # UI need it - the webview-based helpers (combined_map, line_manage) and the
    # pure-compute tile generator (tiles_create_raster) do not. Keep an explicit
    # force set for Qt helpers that might lazy-import to avoid relying solely on
    # source scanning. See learning.md "PySide6 bundling in standalone helpers".
    force_qt = {
        "analysis_setup",
        "special_focus",   # embeds analysis_setup, which renders Qt file dialogs
    }
    uses_qt = basename in force_qt or _imports_any_module(src, {"PySide6", "PyQt5", "PyQt6"})
    uses_h3 = _imports_any_module(src, {"h3"})
    uses_docx = _imports_any_module(src, {"docx"})

    uses_pandas = uses_gis or _imports_any_module(src, {"pandas"})

    # pyarrow is large; include it when the helper clearly uses parquet/arrow.
    uses_pyarrow = (
        _imports_any_module(src, {"pyarrow"})
        or _mentions_any(src, {"read_parquet", "to_parquet", ".parquet"})
    )

    collects: list[str] = []
    if uses_qt:
        collects += COLLECT_PYSIDE6
    # Always include these small runtime deps to prevent frozen-startup failures
    # caused by transitive pkg_resources imports.
    collects += PKG_RESOURCES_HIDDEN_IMPORTS

    if uses_gis:
        collects += COLLECT_GIS_STACK

    if uses_pandas:
        collects += COLLECT_PANDAS

    if uses_pyarrow:
        collects += COLLECT_PYARROW

    if uses_webview:
        collects += COLLECT_WEBVIEW

    if uses_h3:
        collects += COLLECT_H3

    if uses_docx:
        collects += COLLECT_DOCX

    # Multivariate segmentation helpers. segmentation_run lazy-imports the heavy
    # clustering stack (auto-detected), but bundle it explicitly to be safe.
    # segmentation_setup reaches pandas/pyarrow only *indirectly* (via
    # `import segmentation`/`segmentation_run`), so source scanning misses them —
    # force the data stack for it. GIS and sklearn stay OUT of segmentation_setup:
    # everything its config UI calls (list_geocode_layers, detect_pressure_columns,
    # params_from_config) reads parquet via pandas/pyarrow only, never geopandas;
    # the clustering + GIS work runs solely in the spawned segmentation_run.exe.
    # They're explicitly excluded below to override PyInstaller's static discovery
    # of the lazy imports nested inside segmentation_run.py's functions.
    force_sklearn = {"segmentation_run"}
    if basename in force_sklearn or _imports_any_module(src, {"sklearn", "libpysal", "spopt"}):
        collects += COLLECT_SKLEARN

    if basename in {"segmentation_setup", "segmentation_run"}:
        if not uses_qt and basename == "segmentation_setup":
            collects += COLLECT_PYSIDE6
        if not uses_gis and basename == "segmentation_run":
            collects += COLLECT_GIS_STACK
        # segmentation_setup's config UI is pyarrow-only (list_geocode_layers +
        # detect_pressure_columns read parquet via pyarrow; params_from_config is
        # config-only). pandas runs solely in the spawned segmentation_run.exe and
        # is excluded below, so do NOT collect pandas data into segmentation_setup
        # (it would contradict --exclude-module pandas). segmentation_run still needs it.
        if not uses_pandas and basename == "segmentation_run":
            collects += COLLECT_PANDAS
        if not uses_pyarrow:
            collects += COLLECT_PYARROW

    # special_focus embeds line_manage + analysis_setup (Lines/Analysis tabs) but
    # imports them indirectly, so source scanning misses their GIS/data stack.
    # Qt + webview are forced via the sets above; force the data/GIS stack here.
    if basename == "special_focus":
        if not uses_gis:
            collects += COLLECT_GIS_STACK
        if not uses_pandas:
            collects += COLLECT_PANDAS
        if not uses_pyarrow:
            collects += COLLECT_PYARROW

    # Footprint trim: drop libs a helper pulls only via lazy in-function imports
    # that never execute in THAT exe (they run in a spawned sibling process).
    # PyInstaller's static analysis bundles them anyway, so exclude explicitly.
    helper_exclude_modules = {
        # The light Classification config UI imports `segmentation_run` (for config
        # parsing + pressure detection), whose clustering stack runs ONLY in the
        # spawned segmentation_run.exe — never here. Since the shared Qt stylesheet
        # now comes from the GIS-free ui_style module (not asset_manage), the GIS
        # stack also has no module-level path into this exe and can be dropped too:
        # the only GIS use is lazy, inside segmentation_run funcs that run in the
        # spawned process. ~250 MB (GIS) + clustering trimmed.
        "segmentation_setup": [
            "sklearn", "scipy", "libpysal", "spopt", "hdbscan",
            "geopandas", "shapely", "pyproj", "pyogrio",
            # matplotlib is imported only inside segmentation_run's PNG-plot helper
            # (lazy + try/except), which runs in the spawned segmentation_run.exe —
            # never in this config UI. Static analysis bundles it anyway (~50 MB).
            "matplotlib",
            # pandas: the only three segmentation funcs this UI calls
            # (params_from_config = config parse, detect_pressure_columns +
            # list_geocode_layers = pyarrow schema/column reads) are pandas-free.
            # Every other `import pandas` in segmentation*/segmentation_run lives in
            # a function that runs only in the spawned exe. ~45 MB. INVARIANT: if a
            # future edit adds a pandas-using path to segmentation_setup, drop this
            # exclude or the helper ImportErrors at runtime (not build time).
            "pandas",
        ],
    }
    for _mod in helper_exclude_modules.get(basename, []):
        collects += ["--exclude-module", _mod]

    return collects

# Hidden imports for the 7 helpers that run in-process inside mesa.exe.
# PyInstaller cannot detect these via static analysis (they are loaded with
# importlib.import_module at runtime), so we declare them explicitly.
# Also includes shared local modules they depend on.
MESA_INPROCESS_HIDDEN_IMPORTS: list[str] = [
    "--hidden-import", "geocode_manage",
    "--hidden-import", "asset_manage",
    "--hidden-import", "atlas_manage",
    "--hidden-import", "processing_setup",
    "--hidden-import", "processing_pipeline_run",
    "--hidden-import", "report_generate",
    "--hidden-import", "analysis_present",
    # Shared local modules imported by the helpers above
    "--hidden-import", "mesa_shared",
    "--hidden-import", "mesa_constants",
    "--hidden-import", "analysis_setup",   # imported by processing_pipeline_run
    "--hidden-import", "mesa_osm_tiles",   # optional shared helper
    "--hidden-import", "report_progress",  # imported by report_generate
    "--hidden-import", "qgis_results_project",  # lazy import in processing_internal's tiles finally
    "--hidden-import", "distributable_map",  # lazy import in the QGIS stage
    "--hidden-import", "arcgis_export",  # lazy import in the QGIS stage
    # matplotlib TkAgg backend (needed by atlas_manage + analysis_present)
    "--hidden-import", "matplotlib.backends.backend_tkagg",
    "--hidden-import", "matplotlib.backends.backend_agg",
]

FLAGS_MAIN = [
    "--windowed",
    "--noconfirm",
    f"--log-level={_pyinstaller_log_level()}",
] + MAIN_COLLECTS + MAIN_EXCLUDES

if CLEAN_BUILD:
    FLAGS_MAIN.insert(3, "--clean")

# ---------------------------------------------------------------------------
# Build steps
# ---------------------------------------------------------------------------
def _strip_exclude_module(flags: list[str], module: str) -> list[str]:
    """Drop every consecutive `--exclude-module <module>` pair from a flag list."""
    out: list[str] = []
    i = 0
    while i < len(flags):
        if flags[i] == "--exclude-module" and i + 1 < len(flags) and flags[i + 1] == module:
            i += 2
            continue
        out.append(flags[i])
        i += 1
    return out


def _helper_needs_scipy(basename: str, src: str) -> bool:
    """Helpers that bundle the sklearn stack also need a WORKING scipy. scipy is in
    the default HELPER_EXCLUDES (it's dead weight in the GIS/UI helpers), but pairing
    `--exclude-module scipy` with COLLECT_SKLEARN's `--collect-all scipy` copies
    scipy's .py files while pruning its compiled extensions (e.g. _ccallback_c.pyd),
    yielding a half-broken scipy that crashes at `import sklearn`. So for these
    helpers the exclude must be removed. See learning.md."""
    return basename in {"segmentation_run"} or _imports_any_module(
        src, {"sklearn", "libpysal", "spopt", "scipy"}
    )


def build_helper(basename: str) -> None:
    pyfile = CODE_DIR / f"{basename}.py"
    if not pyfile.exists():
        log(f"[NOTE] Skipping helper '{basename}' (not found).")
        return

    start = time.perf_counter()
    log(f"[HELPER] Building '{basename}'...")

    hidden_imports: list[str] = []
    extra_collects: list[str] = []
    # processing_pipeline_run runs the area pipeline by importing the internal module.
    # Add an explicit hidden import so PyInstaller always bundles it.
    if basename == "processing_pipeline_run":
        hidden_imports += ["--hidden-import", "processing_internal"]
        # Minimap uses pywebview from the internal module.
        extra_collects += COLLECT_WEBVIEW

    # Ensure Tcl/Tk data is bundled (some helpers may still need it indirectly).
    icon_path = resolve_app_icon()
    base_flags = FLAGS_HELPER
    if _helper_needs_scipy(basename, _read_helper_source(basename)):
        # COLLECT_SKLEARN bundles scipy for this helper; the default scipy exclude
        # would half-strip it (compiled extensions pruned) and crash sklearn.
        base_flags = _strip_exclude_module(FLAGS_HELPER, "scipy")
    args = base_flags + tcltk_data_args() + hidden_imports + helper_collects_for(basename) + extra_collects + [
        "--name", basename,
        "--distpath", str(TOOLS_DIST),
        "--workpath", str(BUILD_FOLDER_ROOT / f"{basename}_build"),
        "--specpath", str(BUILD_FOLDER_ROOT / "helper_specs"),
        str(pyfile),
    ]
    if icon_path is not None:
        args[0:0] = ["--icon", str(icon_path)]
    run_pyinstaller(args)
    elapsed = time.perf_counter() - start
    record_timing(f"helper:{basename}", elapsed)
    log(f"[HELPER] Finished '{basename}' in {elapsed:.1f}s")

def build_main() -> None:
    start = time.perf_counter()
    log("[MAIN] Building 'mesa'...")
    # Keep the main app lean; UI launcher only needs PySide6, pandas, and pyarrow.
    # GIS stack (geopandas/shapely/pyproj/pyogrio) is lazy-imported in mesa.py only when
    # status metrics need geometry calculations, and will be loaded from system Python.
    data_args: list[str] = []

    # Ensure Tcl/Tk data is bundled (Tcl/Tk may still be needed indirectly).
    # (Fixes runtime error: "Tk data directory ... not found" in compiled builds.)
    data_args += tcltk_data_args()

    # Optional: embed system_resources into onedir (redundant but harmless)
    sysres = CODE_DIR / "system_resources"
    if sysres.exists():
        data_args += add_data_arg(sysres, "system_resources")

    entry_point = resolve_main_script()
    icon_path = resolve_app_icon()

    args = FLAGS_MAIN + [
        "--name", APP_NAME,
        "--distpath", str(FINAL_DIST),
        "--workpath", str(BUILD_FOLDER_ROOT / f"{APP_NAME}_build"),
        "--specpath", str(BUILD_FOLDER_ROOT),
        # Allow PyInstaller to find local helper modules (geocode_manage, etc.)
        "--paths", str(CODE_DIR),
    ] + PKG_RESOURCES_HIDDEN_IMPORTS + MESA_INPROCESS_HIDDEN_IMPORTS + data_args + [str(entry_point)]
    if icon_path is not None:
        args[0:0] = ["--icon", str(icon_path)]

    run_pyinstaller(args)
    elapsed = time.perf_counter() - start
    record_timing("main:mesa", elapsed)
    log(f"[MAIN] Finished 'mesa' in {elapsed:.1f}s")

def flatten_onedir_output() -> None:
    """
    PyInstaller ONEDIR outputs into FINAL_DIST/APP_NAME/.
    Move its contents up into FINAL_DIST so mesa.exe sits next to config.ini.
    """
    src_dir = ONEDIR_SUBDIR
    if not src_dir.is_dir():
        log(f"[NOTE] Expected onedir output at '{src_dir}' was not found (build may have failed earlier).")
        return

    log(f"Flattening onedir output from '{src_dir}' into '{FINAL_DIST}'...")
    for item in src_dir.iterdir():
        dest = FINAL_DIST / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
            shutil.rmtree(item, ignore_errors=True)
        else:
            if dest.exists():
                try:
                    dest.unlink()
                except Exception:
                    pass
            shutil.move(str(item), str(dest))

    # Remove now-empty onedir folder
    try:
        src_dir.rmdir()
    except OSError:
        shutil.rmtree(src_dir, ignore_errors=True)

# ---------------------------------------------------------------------------
# Copy resources next to the app (runtime layout)
# ---------------------------------------------------------------------------

# A distribution carries no project data and no developer state. Whatever sits in
# the working tree while developing (a restored demo project, a tuned config.ini,
# the QGIS project of the last run) stays out: these resources are taken from what
# git tracks at HEAD, not from the folder. See learning.md "A build ships what git
# tracks, not what the working folder holds".
INPUT_SKELETON_FOLDERS = ("asset", "geocode", "lines", "images")
# The templates a first start copies into the user's data folder. They sit inside
# _internal/ (PyInstaller's sys._MEIPASS, where mesa.py's resolve_path() finds them),
# not beside mesa.exe: an input/ and a config.ini next to the program looked like the
# place to put data, and nothing put there is ever read.
SEED_SUBDIR = "_internal"
SEEDED_NAMES = ("config.ini", "docs", "qgis", "input", "system_resources")
READ_ME_NAME = "READ ME FIRST.txt"
# Shipped in docs/ for the application; correspondence with the sibling projects is not.
DOCS_NOT_SHIPPED = ("exchange",)
# Extensions that only a project or a run produces.
DATA_EXTENSIONS = (".parquet", ".mbtiles", ".gpkg", ".shp", ".geojson", ".tif", ".tiff", ".xlsx", ".csv", ".zip")


def _git(*args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True)
    if result.returncode != 0:
        fail(f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}\n"
             "The build takes config.ini, the input skeleton and qgis/ from git, so it must run in the repository.")
    return result.stdout


def _git_tracked(prefix: str) -> list[str]:
    """Paths under prefix that exist in HEAD (not the working tree, which may have lost or gained files)."""
    out = _git("ls-tree", "-r", "--name-only", "HEAD", "--", prefix).decode("utf-8", errors="replace")
    return [line.strip() for line in out.splitlines() if line.strip()]


def _write_from_head(repo_path: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_git("show", f"HEAD:{repo_path}"))


def copy_input_skeleton(dst: Path) -> None:
    """input/ as the four empty folders with their readme.txt, straight from git."""
    shutil.rmtree(dst, ignore_errors=True)
    for name in INPUT_SKELETON_FOLDERS:
        (dst / name).mkdir(parents=True, exist_ok=True)
    wanted = {f"input/{name}/readme.txt" for name in INPUT_SKELETON_FOLDERS}
    for repo_path in _git_tracked("input"):
        if repo_path in wanted:
            _write_from_head(repo_path, dst.parent / repo_path)


def copy_tracked_folder(folder: str, dst: Path) -> None:
    """A folder exactly as git has it at HEAD; files a run has added locally are left behind."""
    shutil.rmtree(dst, ignore_errors=True)
    tracked = _git_tracked(folder)
    for repo_path in tracked:
        _write_from_head(repo_path, dst.parent / repo_path)
    local_only = sorted(str(q.relative_to(PROJECT_ROOT)).replace("\\", "/")
                        for q in (PROJECT_ROOT / folder).rglob("*") if q.is_file())
    local_only = [q for q in local_only if q not in set(tracked)]
    if local_only:
        log(f"[NOTE] Not shipped from {folder}/ (not in git): {', '.join(local_only)}")


def copy_resources() -> None:
    # Copy runtime dirs next to mesa.exe (recursive)
    for folder in ["qgis", "docs", "input", "output", "system_resources"]:
        # IMPORTANT: qgis/ must be taken from repo root (same level as mesa.py).
        # Avoid accidentally copying a stale/partial code/qgis folder.
        if folder == "qgis":
            candidates = [PROJECT_ROOT / folder]
        else:
            # Prefer repo root; fall back to code/ for legacy layouts.
            candidates = [PROJECT_ROOT / folder, CODE_DIR / folder]

        src = next((c for c in candidates if c.exists()), None)
        if not src:
            continue
        if folder == "output":
            continue      # made in the data folder at run time; the program folder has none
        dst = FINAL_DIST / SEED_SUBDIR / folder
        dst.parent.mkdir(parents=True, exist_ok=True)
        if folder == "input":
            log("Writing 'input/' skeleton (four folders + readme.txt) from git ...")
            copy_input_skeleton(dst)
        elif folder == "qgis":
            log("Writing 'qgis/' from git ...")
            copy_tracked_folder(folder, dst)
        elif folder == "docs":
            log(f"Copying '{folder}/' from {src} (without {', '.join(DOCS_NOT_SHIPPED)}/) ...")
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*DOCS_NOT_SHIPPED))
        else:
            log(f"Copying '{folder}/' from {src} ...")
            shutil.copytree(src, dst, dirs_exist_ok=True)

    # Also include legacy QGIS packages if they live outside the repo (e.g. "qgis older")
    qgis_older_names = ["qgis older", "qgis_older"]
    qgis_older_roots = [CODE_DIR, PROJECT_ROOT, PARENT_DIR]
    copied_qgis_older = False
    for root in qgis_older_roots:
        for name in qgis_older_names:
            candidate = root / name
            if candidate.exists():
                dst = FINAL_DIST / name
                log(f"Copying '{name}/' from {candidate} ...")
                shutil.copytree(candidate, dst, dirs_exist_ok=True)
                copied_qgis_older = True
                break
        if copied_qgis_older:
            break
    if not copied_qgis_older:
        log("[NOTE] 'qgis older' folder not found in code/, repo root, or parent; skipping.")

    # config.ini next to mesa.exe: the committed template, never the working copy,
    # which is usually tuned for whatever project the developer has loaded.
    seed_cfg = FINAL_DIST / SEED_SUBDIR / "config.ini"
    _write_from_head("config.ini", seed_cfg)
    working_cfg = PROJECT_ROOT / "config.ini"
    if working_cfg.exists() and working_cfg.read_bytes().replace(b"\r\n", b"\n") != \
            seed_cfg.read_bytes().replace(b"\r\n", b"\n"):
        log("[NOTE] config.ini in the working folder differs from git; the distribution gets the one in git.")

    # The one text file beside mesa.exe: what this folder is, and where the data goes.
    shutil.copy2(DEVTOOLS_DIR / "READ_ME_FIRST.txt", FINAL_DIST / READ_ME_NAME)

    # NOTE: Intentionally do NOT copy secrets/ into distributions.


def verify_distribution() -> None:
    """Stop the build if the distribution carries project data or developer state."""
    problems: list[str] = []
    seed = FINAL_DIST / SEED_SUBDIR
    # Beside mesa.exe: the program only. Nothing there may look like a place for data.
    for name in (*SEEDED_NAMES, "output", "secrets", "backup", "devtools", "tests", "plans_oversight", "log.txt"):
        if (FINAL_DIST / name).exists():
            problems.append(f"{name} must not be beside mesa.exe")
    if not (FINAL_DIST / READ_ME_NAME).is_file():
        problems.append(f"{READ_ME_NAME} is missing")
    for q in FINAL_DIST.glob("*"):
        if q.is_file() and q.suffix.lower() in (".parquet", ".mbtiles", ".gpkg", ".xlsx"):
            problems.append(f"{q.name} beside mesa.exe looks like project data")
    # The templates.
    in_dir = seed / "input"
    if not in_dir.is_dir():
        problems.append(f"{SEED_SUBDIR}/input is missing")
    for q in (in_dir.rglob("*") if in_dir.exists() else []):
        rel = q.relative_to(in_dir)
        if q.is_dir():
            if len(rel.parts) != 1 or rel.parts[0] not in INPUT_SKELETON_FOLDERS:
                problems.append(f"input/{rel.as_posix()}/ is not part of the skeleton")
        elif q.name.lower() != "readme.txt":
            problems.append(f"input/{rel.as_posix()} is a data file")
    if (seed / "output").exists():
        problems.append("a template output/ folder must not ship")
    for name in DOCS_NOT_SHIPPED:
        if (seed / "docs" / name).exists():
            problems.append(f"docs/{name}/ must not ship")
    cfg = seed / "config.ini"
    if not cfg.exists():
        problems.append("config.ini is missing")
    elif cfg.read_bytes() != _git("show", "HEAD:config.ini"):
        problems.append("config.ini is not the committed template")
    tracked_qgis = set(_git_tracked("qgis"))
    for q in ((seed / "qgis").rglob("*") if (seed / "qgis").exists() else []):
        if q.is_file() and q.relative_to(seed).as_posix() not in tracked_qgis:
            problems.append(f"{q.relative_to(seed).as_posix()} is not in git")
    for top in ("input", "docs", "qgis"):
        base = seed / top
        for q in (base.rglob("*") if base.exists() else []):
            if q.is_file() and q.suffix.lower() in DATA_EXTENSIONS:
                problems.append(f"{q.relative_to(seed).as_posix()} looks like project data")
    if problems:
        fail("The distribution is not clean:\n  - " + "\n  - ".join(dict.fromkeys(problems)))
    log("[verify] Distribution carries no project data: beside mesa.exe there is only the program and "
        f"'{READ_ME_NAME}'; the templates in {SEED_SUBDIR}/ are the input skeleton and the committed config.ini.")


def write_build_metadata() -> None:
    stamp = oslo_now().replace(second=0, microsecond=0)
    payload = {
        "build_timestamp": stamp.strftime("%Y-%m-%d %H:%M"),
        "build_date": stamp.strftime("%Y-%m-%d"),
        "timezone": "Europe/Oslo",
        "build_main": BUILD_MAIN,
        "build_helpers": BUILD_HELPERS,
    }
    target = FINAL_DIST / "build_info.json"
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote build metadata: {target}")


def ensure_devtools_not_in_dist() -> None:
    """Safety guard: never ship devtools in distribution output."""
    devtools_in_dist = FINAL_DIST / "devtools"
    if devtools_in_dist.exists():
        log(f"[WARN] Removing unexpected 'devtools/' from dist: {devtools_in_dist}")
        shutil.rmtree(devtools_in_dist, ignore_errors=True)


# Developer-facing notes that must never end up in the distribution. Matched
# case-insensitively by FILENAME, so never list a name that a runtime asset also
# uses. Add new entries here as the dev-notes set grows.
#
# This is the belt, not the braces: developer material belongs in `devtools/docs/`
# (removed wholesale above) or at the repo root, neither of which the copy list in
# copy_resources() reaches. `docs/` is a user-facing folder: it ships, except docs/exchange/.
# See learning.md "Developer docs must live outside docs/".
DEVELOPER_ONLY_FILES = (
    "CLAUDE.md",
    "cooperation.md",
    "instructions.md",
    "learning.md",
    "plans.md",
)


def strip_developer_only_files() -> None:
    """Remove developer-only markdown notes from the distribution tree.

    Scans FINAL_DIST recursively so files are stripped wherever they end up
    (next to the exe, inside `docs/`, inside helper bundles, etc.). Match is
    case-insensitive so "Claude.md" / "CLAUDE.md" both get caught. Logs each
    file removed so the build output makes the intent visible.
    """
    if not FINAL_DIST.exists():
        return
    targets = {name.lower() for name in DEVELOPER_ONLY_FILES}
    removed = 0
    for path in FINAL_DIST.rglob("*"):
        if path.is_file() and path.name.lower() in targets:
            try:
                path.unlink()
                log(f"[strip] Removed developer-only file: "
                    f"{path.relative_to(FINAL_DIST)}")
                removed += 1
            except Exception as exc:
                log(f"[WARN] Could not remove {path}: {exc}")
    if removed:
        log(f"[strip] Total developer-only files removed: {removed}")

def sign_distribution() -> None:
    """Sign the finished distribution. Runs last: a signature covers the file as it ships."""
    if SIGN_MODE in {"", "0", "false", "no"}:
        log("[NOTE] Not signing (MESA_SIGN is not set).")
        return
    import sign_win
    try:
        sign_win.sign_tree(FINAL_DIST, everything=(SIGN_MODE == "all"), log=log)
    except sign_win.SigningError as exc:
        fail(f"Signing failed: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not CODE_DIR.is_dir():
        fail(f"Expected code directory at: {CODE_DIR}")

    run_start = time.perf_counter()
    started_at = oslo_now()

    log("\n==============================\n  Building MESA\n==============================\n")
    log(f"DEVTOOLS_DIR  = {DEVTOOLS_DIR}")
    log(f"CODE_DIR      = {CODE_DIR}")
    log(f"PROJECT_ROOT  = {PROJECT_ROOT}")
    log(f"PARENT_DIR    = {PARENT_DIR}")
    log(f"BUILD_FOLDER  = {BUILD_FOLDER_ROOT}")
    log(f"DIST_FOLDER   = {DIST_FOLDER_ROOT}")
    log(f"FINAL_DIST    = {FINAL_DIST}")
    log(f"TOOLS_DIST    = {TOOLS_DIST}\n")
    log(f"CLEAN_BUILD   = {CLEAN_BUILD}")
    log(f"BUILD_HELPERS = {BUILD_HELPERS}")
    log(f"BUILD_MAIN    = {BUILD_MAIN}\n")
    log(f"NO_COMPRESS   = {NO_COMPRESS} (faster startup, larger .exe)\n")
    log(f"SIGN_MODE     = {SIGN_MODE}\n")

    ensure_pinned_environment()
    clean_and_prepare()
    ensure_pyinstaller()

    helpers: list[str] = []
    if BUILD_HELPERS:
        helpers = [
            # These 4 remain as standalone subprocess exes:
            # - tiles_create_raster : spawned internally by processing_pipeline_run
            # - analysis_setup      : webview-based UI, cannot run in-process
            # - line_manage         : webview-based UI, cannot run in-process
            # - combined_map        : webview-based unified Maps window (Overview +
            #                         Segmentation + Assets). Replaced the two former
            #                         viewers asset_map_view + map_overview (since
            #                         removed), so the compiled product ships one
            #                         GIS-heavy map exe instead of two.
            #
            # The 7 former helpers (geocode_manage, asset_manage, atlas_manage,
            # processing_setup, processing_pipeline_run, report_generate,
            # analysis_present) are now bundled inside mesa.exe as hidden imports
            # and run in-process - no separate exe needed.
            "tiles_create_raster",
            "combined_map",
            # Configure → "Special focus": one webview window that EMBEDS
            # line_manage + analysis_setup as iframe tabs (it imports those modules).
            # So the standalone line_manage.exe / analysis_setup.exe are no longer
            # built — special_focus is their single packaged entry point, bundling
            # both apps' GIS/Qt/webview stack ONCE (~430 MB) instead of two exes
            # (~630 MB). See _collect_flags_for_helper.
            "special_focus",
            # Sensitivity generalisation (MESA v5+). Standalone exes so the heavy
            # clustering stack (sklearn/scipy/libpysal/spopt/hdbscan) bundles into
            # segmentation_run only — never into mesa.exe. segmentation_setup is the
            # light Qt config UI that spawns the run helper.
            "segmentation_setup",
            "segmentation_run",
        ]

        # Optional helper selection:
        # - MESA_HELPERS="a,b,c" builds only those helpers
        # - MESA_HELPERS_SKIP="a,b" skips those helpers
        only_raw = os.environ.get("MESA_HELPERS", "").strip()
        skip_raw = os.environ.get("MESA_HELPERS_SKIP", "").strip()

        if only_raw:
            only = {p.strip() for p in only_raw.split(",") if p.strip()}
            helpers = [h for h in helpers if h in only]

        if skip_raw:
            skip = {p.strip() for p in skip_raw.split(",") if p.strip()}
            helpers = [h for h in helpers if h not in skip]

    # Orchestrate helpers and main concurrently when MESA_BUILD_PARALLEL > 1.
    # Each task is an independent PyInstaller subprocess with its own work
    # folder; they share nothing on disk except the final dist tree, which
    # is only touched by build_main (mesa.exe) and the helper outputs go to
    # tools/. With parallel=1 this devolves to the previous sequential order
    # (helpers first, then main).
    log(f"BUILD_PARALLEL = {BUILD_PARALLEL}\n")
    tasks: list[tuple[str, callable]] = []
    if BUILD_HELPERS and helpers:
        log("Building helper tools (onefile, per-tool dependency profiles)...")
        for h in helpers:
            tasks.append((f"helper:{h}", lambda h=h: build_helper(h)))
    elif not BUILD_HELPERS:
        log("[NOTE] Skipping helper tools (MESA_BUILD_HELPERS=0).\n")

    if BUILD_MAIN:
        log("Building main app (ONEDIR, lean)...")
        tasks.append(("main:mesa", build_main))
    else:
        log("[NOTE] Skipping main app build (MESA_BUILD_MAIN=0).\n")

    if tasks:
        if BUILD_PARALLEL <= 1 or len(tasks) == 1:
            for label, fn in tasks:
                fn()
        else:
            workers = min(BUILD_PARALLEL, len(tasks))
            log(f"Running {len(tasks)} build task(s) with {workers} worker(s) in parallel.")
            errors: list[tuple[str, BaseException]] = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_label = {executor.submit(fn): label for label, fn in tasks}
                for fut in as_completed(future_to_label):
                    label = future_to_label[fut]
                    try:
                        fut.result()
                    except BaseException as exc:  # noqa: BLE001 - propagate any failure
                        errors.append((label, exc))
                        log(f"[ERROR] Task '{label}' failed: {exc}")
            if errors:
                fail(
                    "Parallel build had failures: "
                    + ", ".join(label for label, _ in errors)
                )
        if BUILD_HELPERS and helpers:
            log("Helper tools built.\n")
        if BUILD_MAIN:
            log("Main app built.\n")

    if BUILD_MAIN:
        log("Flattening main app into FINAL_DIST...")
        flatten_onedir_output()

    log("Copying runtime resources next to the app...")
    copy_resources()
    write_build_metadata()
    ensure_devtools_not_in_dist()
    strip_developer_only_files()
    verify_distribution()
    sign_distribution()

    exe_path = FINAL_DIST / f"{APP_NAME}.exe"
    if BUILD_MAIN:
        if exe_path.exists():
            log(f"\nBuild complete. Launch here:\n  {exe_path}\n")
        else:
            log("\n[NOTE] mesa.exe not found where expected. Listing FINAL_DIST for troubleshooting:")
            for p in sorted(FINAL_DIST.rglob("*")):
                if p.is_file():
                    log(f"  - {p.relative_to(FINAL_DIST)}")
    else:
        # Helper-only builds are useful, but they do not produce mesa.exe.
        if exe_path.exists():
            log(f"[NOTE] BUILD_MAIN=0 -> existing mesa.exe is present and was preserved: {exe_path}")
        else:
            log(
                "[WARN] BUILD_MAIN=0 -> mesa.exe was NOT built and is not present in the dist folder. "
                "This is expected for helper-only builds; the dist will contain tools/resources only. "
                "To build mesa.exe, re-run with MESA_BUILD_MAIN=1."
            )

    total_seconds = time.perf_counter() - run_start
    append_build_history(started_at, total_seconds)
    mins, secs = divmod(int(total_seconds), 60)
    log(f"Total build time: {total_seconds:.1f}s ({mins}m {secs}s)")

    log(f"\nDistribution ready at:\n  {FINAL_DIST}\n")
    sys.exit(0)

if __name__ == "__main__":
    main()
