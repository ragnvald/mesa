import os
import sys
import warnings
import importlib
from pathlib import Path

_MESA_SKIP_VENV_RELAUNCH = "MESA_SKIP_VENV_RELAUNCH"


def _preferred_repo_dev_python() -> Path | None:
    try:
        venv_dir = Path(__file__).resolve().parent / ".venv"
    except Exception:
        return None
    if os.name == "nt":
        scripts_dir = venv_dir / "Scripts"
        current_name = Path(sys.executable or "").name.lower()
        preferred_names = ["pythonw.exe", "python.exe"] if current_name == "pythonw.exe" else ["python.exe", "pythonw.exe"]
    else:
        scripts_dir = venv_dir / "bin"
        preferred_names = ["python3", "python"]
    for exe_name in preferred_names:
        candidate = scripts_dir / exe_name
        if candidate.exists():
            return candidate
    return None


def _venv_env_overrides(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    scripts_dir = python_exe.parent
    venv_dir = scripts_dir.parent
    env["VIRTUAL_ENV"] = str(venv_dir)
    scripts_dir_str = str(scripts_dir)
    path_value = env.get("PATH", "")
    path_entries = [p for p in path_value.split(os.pathsep) if p]
    scripts_norm = os.path.normcase(os.path.abspath(scripts_dir_str))
    if not any(os.path.normcase(os.path.abspath(p)) == scripts_norm for p in path_entries):
        env["PATH"] = os.pathsep.join([scripts_dir_str, *path_entries]) if path_entries else scripts_dir_str
    return env


def _ensure_repo_dev_venv() -> None:
    if __name__ != "__main__":
        return
    if getattr(sys, "frozen", False):
        return
    if os.environ.get(_MESA_SKIP_VENV_RELAUNCH) == "1":
        return
    preferred_python = _preferred_repo_dev_python()
    if preferred_python is None:
        return
    try:
        venv_dir = preferred_python.parent.parent.resolve()
        current_prefix = Path(getattr(sys, "prefix", "")).resolve()
    except Exception:
        return
    if current_prefix == venv_dir:
        return

    env = _venv_env_overrides(preferred_python)
    env[_MESA_SKIP_VENV_RELAUNCH] = "1"
    argv = [str(preferred_python), str(Path(__file__).resolve()), *sys.argv[1:]]
    import subprocess

    completed = subprocess.run(
        argv,
        cwd=str(Path(__file__).resolve().parent),
        env=env,
    )
    raise SystemExit(int(completed.returncode or 0))


_ensure_repo_dev_venv()

# pyogrio (used by GeoPandas by default when installed) warns that measured (M)
# geometries are not supported and will be converted.
warnings.filterwarnings(
    "ignore",
    message=r"Measured \(M\) geometry types are not supported\..*",
    category=UserWarning,
    module=r"pyogrio\..*",
)

# =====================================================================
# Imports
# =====================================================================
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QLabel, QPushButton, QPlainTextEdit, QTableWidget,
    QTableWidgetItem, QScrollArea, QFrame, QSizePolicy,
    QMessageBox, QFileDialog, QHeaderView, QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit,
    QDialog, QTextBrowser,
)
from PySide6.QtGui import QPixmap, QIcon, QFont, QFontMetrics, QColor, QDesktopServices
from PySide6.QtCore import Qt, QTimer, QUrl, QObject, Signal

import subprocess
import webbrowser
import pandas as pd
import configparser
import platform
import shutil
import json
import tempfile
from datetime import datetime, timezone
import threading
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import time
import struct
import ctypes
import re
import zipfile

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

try:
    from PIL import Image as PILImage
except Exception:
    PILImage = None

# ---------------------------------------------------------------------
# Project/base resolution (works in dev and when frozen)
# ---------------------------------------------------------------------
def _get_project_base() -> str:
    if getattr(sys, "frozen", False):
        env_dir = os.environ.get("MESA_BASE_DIR")
        if env_dir:
            return os.path.abspath(env_dir)
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

PROJECT_BASE = _get_project_base()
RESOURCE_BASE = getattr(sys, "_MEIPASS", PROJECT_BASE)


def _program_file(*names: str) -> Path | None:
    """A file or folder that comes with the program, never one from the data folder."""
    bases = [RESOURCE_BASE, os.path.dirname(os.path.abspath(__file__))]
    if getattr(sys, "frozen", False):
        bases.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
    return next((Path(base) / name for base in bases for name in names
                 if (Path(base) / name).exists()), None)


# Qt application reference (assigned when UI initializes)
app = None
main_window = None
_launched_helper_windows = []

INPROCESS_HELPERS = {
    "geocode_manage",
    "asset_manage",
    "processing_setup",
    "processing_pipeline_run",
    "atlas_manage",
    "report_generate",
    "analysis_present",
}

# ---------------------------------------------------------------------
# Path resolver
# ---------------------------------------------------------------------
def resolve_path(rel_path: str) -> str:
    p_disk_1 = os.path.join(PROJECT_BASE, rel_path)
    if os.path.exists(p_disk_1):
        return p_disk_1
    p_disk_2 = os.path.join(PROJECT_BASE, "code", rel_path)
    if os.path.exists(p_disk_2):
        return p_disk_2
    p_res_1 = os.path.join(RESOURCE_BASE, rel_path)
    if os.path.exists(p_res_1):
        return p_res_1
    p_res_2 = os.path.join(RESOURCE_BASE, "code", rel_path)
    if os.path.exists(p_res_2):
        return p_res_2
    return p_disk_1

def _candidate_tool_dirs() -> list[str]:
    bases = [PROJECT_BASE]
    if PROJECT_BASE != RESOURCE_BASE and RESOURCE_BASE:
        bases.append(RESOURCE_BASE)
    tool_dirs = []
    for base in bases:
        tool_dirs.append(os.path.join(base, "tools"))
        tool_dirs.append(os.path.join(base, "code", "tools"))
    seen = set()
    dedup = []
    for path in tool_dirs:
        ap = os.path.abspath(path)
        if ap not in seen:
            seen.add(ap)
            dedup.append(ap)
    return dedup

def _resolve_from_tool_dirs(file_name: str) -> str | None:
    if not file_name:
        return None
    for folder in _candidate_tool_dirs():
        candidate = os.path.join(folder, file_name)
        if os.path.exists(candidate):
            return candidate
    return None

# ---------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------
def _ensure_default_header_present(path: str):
    try:
        if not os.path.isfile(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        first = ""
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith(";") or s.startswith("#"):
                continue
            first = s
            break
        if first and not first.startswith("["):
            with open(path, "w", encoding="utf-8") as f:
                f.write("[DEFAULT]\n" + txt)
    except Exception:
        pass

def read_config(abs_or_rel_path: str):
    if os.path.isabs(abs_or_rel_path):
        cfg_path = abs_or_rel_path
    else:
        cfg_path = os.path.join(PROJECT_BASE, abs_or_rel_path)
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Configuration not found: {cfg_path}")
    _ensure_default_header_present(cfg_path)
    cfg = configparser.ConfigParser(inline_comment_prefixes=(';', '#'), strict=False)
    cfg.read(cfg_path, encoding="utf-8")
    if "DEFAULT" not in cfg:
        cfg["DEFAULT"] = {}
    return cfg

def check_and_create_folders():
    folders = [
        os.path.join(original_working_directory, "input", "asset"),
        os.path.join(original_working_directory, "input", "geocode"),
        os.path.join(original_working_directory, "input", "lines"),
        os.path.join(original_working_directory, "input", "images"),
        os.path.join(original_working_directory, "output"),
        os.path.join(original_working_directory, "qgis"),
    ]
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)

def log_to_logfile(message):
    ts = datetime.now().strftime("%Y.%m.%d %H:%M:%S")
    try:
        with open(os.path.join(original_working_directory, "log.txt"), "a", encoding="utf-8") as f:
            f.write(f"{ts} - {message}\n")
    except Exception:
        pass

def _dedup_paths(paths):
    seen = set()
    unique = []
    for path in paths:
        ap = os.path.abspath(path)
        if ap not in seen:
            seen.add(ap)
            unique.append(ap)
    return unique

def _geoparquet_base_candidates():
    candidates = [
        os.path.join(original_working_directory, "output", "geoparquet"),
        os.path.join(PROJECT_BASE, "output", "geoparquet"),
        os.path.join(PROJECT_BASE, "code", "output", "geoparquet"),
    ]
    if RESOURCE_BASE and RESOURCE_BASE != PROJECT_BASE:
        candidates.extend([
            os.path.join(RESOURCE_BASE, "output", "geoparquet"),
            os.path.join(RESOURCE_BASE, "code", "output", "geoparquet"),
        ])
    return _dedup_paths(candidates)

def _detect_geoparquet_dir() -> str:
    unique_candidates = _geoparquet_base_candidates()
    sentinel_files = [
        "tbl_asset_group.parquet",
        "tbl_geocode_group.parquet",
        "tbl_lines_original.parquet",
        "tbl_flat.parquet",
        "tbl_segment_flat.parquet",
    ]

    def has_data(path: str) -> bool:
        if not os.path.isdir(path):
            return False
        for sentinel in sentinel_files:
            if os.path.exists(os.path.join(path, sentinel)):
                return True
        try:
            for entry in os.listdir(path):
                if entry.lower().endswith(".parquet") and not entry.startswith("__"):
                    return True
        except OSError:
            pass
        return False

    def score(path: str) -> int:
        if not os.path.isdir(path):
            return -1
        hits = 0
        for sentinel in sentinel_files:
            fp = os.path.join(path, sentinel)
            if os.path.exists(fp):
                hits += 10
                continue
            alt = os.path.join(path, os.path.splitext(sentinel)[0])
            if os.path.isdir(alt):
                hits += 10
        try:
            extra = sum(
                1 for entry in os.listdir(path)
                if entry.lower().endswith(".parquet") and not entry.startswith("__")
            )
        except OSError:
            extra = 0
        return hits + extra

    for candidate in unique_candidates:
        if has_data(candidate):
            if unique_candidates and candidate != unique_candidates[0]:
                log_to_logfile(f"[status] Using geoparquet dir: {candidate}")
            return candidate

    best_path = None
    best_score = -1
    for candidate in unique_candidates:
        current = score(candidate)
        if current > best_score:
            best_score = current
            best_path = candidate

    if best_path and best_score >= 0:
        if unique_candidates and best_path != unique_candidates[0]:
            log_to_logfile(f"[status] Using geoparquet dir: {best_path}")
        return best_path

    for candidate in unique_candidates:
        if os.path.isdir(candidate):
            return candidate

    return unique_candidates[0] if unique_candidates else os.path.join(PROJECT_BASE, "output", "geoparquet")


def _geoparquet_search_paths() -> list[str]:
    detect_dir = _detect_geoparquet_dir()
    ordered = [detect_dir, *_geoparquet_base_candidates()]
    return _dedup_paths([path for path in ordered if path])


def _locate_geoparquet_file(layer_name: str) -> str | None:
    normalized = layer_name.strip()
    file_candidate = normalized if normalized.lower().endswith(".parquet") else f"{normalized}.parquet"
    dir_candidate = normalized[:-8] if normalized.lower().endswith(".parquet") else normalized
    search_names = [file_candidate]
    if dir_candidate:
        search_names.append(dir_candidate)
    for folder in _geoparquet_search_paths():
        for name in search_names:
            candidate = os.path.join(folder, name)
            if os.path.exists(candidate):
                return candidate
    return None


def _parquet_row_count(parquet_path: str | None) -> int | None:
    if not parquet_path:
        return None
    try:
        if os.path.isdir(parquet_path):
            try:
                dataset = ds.dataset(parquet_path, format="parquet")
                return dataset.count_rows()
            except Exception:
                return len(pd.read_parquet(parquet_path))
        metadata = pq.ParquetFile(parquet_path).metadata
        return metadata.num_rows if metadata else None
    except Exception:
        try:
            return len(pd.read_parquet(parquet_path))
        except Exception:
            return None

# ---------------------------------------------------------------------
# Status helpers (reads GeoParquet)
# ---------------------------------------------------------------------
def get_status(geoparquet_dir):
    status_list = []
    gpq_dirs = _dedup_paths([geoparquet_dir, *_geoparquet_base_candidates()])

    def _table_path_candidates(layer_name: str):
        return [os.path.join(base, f"{layer_name}.parquet") for base in gpq_dirs]

    def _existing_table_path(layer_name: str):
        for fp in _table_path_candidates(layer_name):
            if os.path.exists(fp):
                return fp
        return None

    def ppath(layer_name: str) -> str:
        fp = _existing_table_path(layer_name)
        if fp:
            return fp
        candidates = _table_path_candidates(layer_name)
        return candidates[0] if candidates else os.path.join(geoparquet_dir, f"{layer_name}.parquet")

    def read_table_and_count(layer_name: str):
        fp = ppath(layer_name)
        if not os.path.exists(fp):
            log_to_logfile(f"Parquet table {layer_name} does not exist.")
            return None
        try:
            return pq.ParquetFile(fp).metadata.num_rows
        except Exception as e:
            log_to_logfile(f"Parquet metadata read failed for {layer_name}: {e}; falling back to full read.")
            try:
                return len(pd.read_parquet(fp))
            except Exception as e2:
                log_to_logfile(f"Error counting rows for {layer_name}: {e2}")
                return None

    def read_setup_status():
        fp = ppath('tbl_asset_group')
        assets_ok = False
        missing_cols_msg = ""
        try:
            if os.path.exists(fp):
                cols = ['importance', 'susceptibility', 'sensitivity']
                df = pd.read_parquet(fp, columns=cols)
                have_all = all(c in df.columns for c in cols)
                if not have_all:
                    missing = [c for c in cols if c not in df.columns]
                    missing_cols_msg = f" Missing columns in tbl_asset_group: {', '.join(missing)}."
                if have_all:
                    num = df.apply(pd.to_numeric, errors='coerce').fillna(0)
                    assets_ok = all((num[c] > 0).any() for c in cols)
        except Exception as e:
            log_to_logfile(f"Error evaluating setup status on tbl_asset_group: {e}")

        if assets_ok:
            return "+", "Setup OK. Rerun after adjustments."

        parts = []
        if missing_cols_msg:
            parts.append(missing_cols_msg.strip())
        else:
            parts.append("importance, susceptibility and sensitivity values are not yet set in the asset table")
        detail = "; ".join([p for p in parts if p]) or "Incomplete setup."
        return "-", f"You need to set up the calculation. Press the Assets button to proceed ({detail})."

    def append_status(symbol, message, link):
        status_list.append({'Status': symbol, 'Message': message, 'Link': link})

    try:
        asset_group_count = read_table_and_count('tbl_asset_group')
        has_asset_group_rows = asset_group_count is not None and asset_group_count > 0
        append_status("+" if has_asset_group_rows else "-",
                      f"Asset layers imported: {asset_group_count}" if has_asset_group_rows else
                      "Assets are missing. Use the Assets button to import and register asset groups.",
                      "https://github.com/ragnvald/mesa/wiki/User-interface#prepare-data-step-1")

        geocode_group_count = read_table_and_count('tbl_geocode_group')
        append_status("+" if geocode_group_count is not None else "/",
                      f"Geocode layers: {geocode_group_count}" if geocode_group_count is not None else
                      "Geocodes are missing. Import assets by pressing the Assets button.",
                      "https://github.com/ragnvald/mesa/wiki/User-interface#prepare-data-step-1")

        # tbl_lines is what the Lines stage and the report use. tbl_lines_original is only
        # an import snapshot and is never updated by edits, so counting it showed a stale number.
        lines_original_count = read_table_and_count('tbl_lines_original')
        lines_processed_count = read_table_and_count('tbl_lines')
        visible_lines_count = lines_processed_count if lines_processed_count is not None else lines_original_count
        append_status("+" if visible_lines_count is not None else "/",
                  f"Lines: {visible_lines_count}" if visible_lines_count is not None else
                  "Lines are missing. Import or initiate lines if you want to use the line feature.",
                  "https://github.com/ragnvald/mesa/wiki/User-interface#process-step-3")

        symbol, message = read_setup_status()
        append_status(symbol, message, "https://github.com/ragnvald/mesa/wiki/User-interface#configure-step-2")

        flat_original_count = read_table_and_count('tbl_flat')
        append_status("+" if flat_original_count is not None else "-",
                      "Processing complete. Use Show maps or open the QGIS project."
                      if flat_original_count is not None else
                      "Processing incomplete. Press Process area.",
                      "https://github.com/ragnvald/mesa/wiki/User-interface#process-step-3")

        atlas_count = read_table_and_count('tbl_atlas')
        append_status("+" if atlas_count is not None else "/",
                      f"Atlas pages: {atlas_count}" if atlas_count is not None else
                      "Please create map tile.",
                      "https://github.com/ragnvald/mesa/wiki/Definitions#atlas")

        segments_flat_count = read_table_and_count('tbl_segment_flat')
        lines_count = lines_processed_count if lines_processed_count is not None else visible_lines_count
        lines_count_label = lines_count if lines_count is not None else "--"
        append_status("+" if segments_flat_count is not None else "/",
                  f"Segments are in place with {segments_flat_count} segments along {lines_count_label} lines."
                      if segments_flat_count is not None else
                      "Segments are missing. Import or initiate lines if you want to use the line feature.",
                      "https://github.com/ragnvald/mesa/wiki/User-interface#process-step-3")

        return pd.DataFrame(status_list)
    except Exception as e:
        return pd.DataFrame({'Status': ['Error'], 'Message': [f"Error accessing statistics: {e}"], 'Link': [""]})

# ---------------------------------------------------------------------
# Subprocess runner (+ unified env/cwd)
# ---------------------------------------------------------------------
def _infer_base_dir_from_cmd(cmd) -> str | None:
    try:
        if not cmd:
            return None
        if "--original_working_directory" in cmd:
            i = cmd.index("--original_working_directory")
            if i + 1 < len(cmd):
                base = str(cmd[i + 1]).strip()
                if base and os.path.isdir(base):
                    return os.path.abspath(base)
    except Exception:
        pass
    return None

def _sub_env(base_dir: str | None = None):
    env = os.environ.copy()
    env["MESA_BASE_DIR"] = os.path.abspath(base_dir) if base_dir else PROJECT_BASE
    return env

def _launch_gui_process(cmd: list[str], label: str):
    if not cmd:
        log_to_logfile(f"No command provided for {label}; skipping launch")
        return
    log_to_logfile(f"Launching {label}: {cmd}")

    try:
        if os.name == "nt" and cmd and isinstance(cmd[0], str):
            exe0 = os.path.abspath(cmd[0])
            if exe0.lower().endswith("python.exe"):
                candidate = exe0[:-len("python.exe")] + "pythonw.exe"
                if os.path.exists(candidate):
                    cmd = [candidate, *cmd[1:]]
    except Exception:
        pass

    base_dir = _infer_base_dir_from_cmd(cmd) or PROJECT_BASE

    stdout_target = subprocess.DEVNULL
    stderr_target = subprocess.DEVNULL
    log_handle = None
    try:
        log_path = os.path.join(base_dir, "log.txt")
        log_handle = open(log_path, "a", encoding="utf-8")
        log_handle.write(f"\n--- launch {label} {datetime.now().strftime('%Y.%m.%d %H:%M:%S')} ---\n")
        log_handle.flush()
        stdout_target = log_handle
        stderr_target = log_handle
    except Exception as exc:
        log_to_logfile(f"Unable to open child log file for {label}: {exc}")

    popen_kwargs = {
        "cwd": base_dir,
        "env": _sub_env(base_dir),
        "stdout": stdout_target,
        "stderr": stderr_target,
    }
    if os.name == "nt":
        creationflags = 0
        creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "DETACHED_PROCESS", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **popen_kwargs)
    except Exception as exc:
        log_to_logfile(f"Failed to launch {label}: {exc}")
    finally:
        try:
            if log_handle is not None:
                log_handle.close()
        except Exception:
            pass

def _resolve_tool_path(*rel_candidates: str) -> str:
    for rel in rel_candidates:
        candidate = resolve_path(rel)
        if os.path.exists(candidate):
            return candidate
        tool_candidate = _resolve_from_tool_dirs(os.path.basename(rel))
        if tool_candidate:
            return tool_candidate
    tool_fallback = _resolve_from_tool_dirs(os.path.basename(rel_candidates[0]))
    if tool_fallback:
        return tool_fallback
    return resolve_path(rel_candidates[0])

def get_script_paths(file_name: str):
    python_script = _resolve_tool_path(
        os.path.join("system", f"{file_name}.py"),
        f"{file_name}.py",
    )
    if sys.platform == "darwin":
        # macOS frozen helpers are bundled under system/ next to the main app
        # binary. Preferred layout is a nested .app (codesign can seal it), with
        # bare onedir/onefile paths kept as fallbacks. See devtools/build_mac.py.
        exe_file = _resolve_tool_path(
            os.path.join("system", f"{file_name}.app", "Contents", "MacOS", file_name),
            os.path.join("system", file_name),
            os.path.join("system", file_name, file_name),
            file_name,
        )
    else:
        exe_file = _resolve_tool_path(
            os.path.join("system", f"{file_name}.exe"),
            f"{file_name}.exe",
        )
    log_to_logfile(f"Python script path: {python_script}")
    log_to_logfile(f"Executable file path: {exe_file}")
    return python_script, exe_file

# ---------------------------------------------------------------------
# Helper launchers
# ---------------------------------------------------------------------
def _ensure_code_dir_on_syspath() -> None:
    code_dir = os.path.join(PROJECT_BASE, "code")
    if not os.path.isdir(code_dir):
        return

    norm_target = os.path.normcase(os.path.abspath(code_dir))
    for entry in sys.path:
        try:
            if os.path.normcase(os.path.abspath(entry)) == norm_target:
                return
        except Exception:
            continue
    sys.path.insert(0, code_dir)


def _track_helper_window(window):
    if window is None:
        return None
    _launched_helper_windows.append(window)
    return window


def _launch_helper_inprocess(file_name: str, base_dir: str | None = None):
    _ensure_code_dir_on_syspath()
    launch_base = os.path.abspath(base_dir or original_working_directory or PROJECT_BASE)
    log_to_logfile(f"Launching {file_name} in-process with base_dir={launch_base}")

    module = importlib.import_module(file_name)
    run_fn = getattr(module, "run", None)
    if not callable(run_fn):
        raise AttributeError(f"Module '{file_name}' does not expose a callable run() entry point")

    # These helpers are standalone Qt windows. Do not parent them to the
    # launcher main window, or Windows can treat them as owned child windows
    # with inconsistent title-bar/taskbar icon behaviour.
    window = _track_helper_window(run_fn(launch_base, master=None))
    # Not parented, so nothing puts it in front of the launcher by itself. Once now,
    # and once after the click that opened it has been delivered to the launcher.
    try:
        from mesa_shared import bring_qt_window_to_front
        bring_qt_window_to_front(window)
        QTimer.singleShot(200, lambda: bring_qt_window_to_front(window))
    except Exception as exc:
        log_to_logfile(f"Could not bring {file_name} to the front: {exc}")
    return window


def _maybe_run_helper() -> None:
    """macOS size optimization: rather than shipping a separate frozen bundle
    per subprocess helper (each duplicating the full Python/Qt/GIS stack,
    ~0.9 GB apiece), the frozen main binary re-execs ITSELF with
    --run-helper <name>. Run that helper module as __main__ and exit, before the
    main UI launches. No-op off macOS and whenever the flag is absent, so
    Windows and source runs are byte-for-byte unaffected. See devtools/build_mac.py."""
    if sys.platform != "darwin" or "--run-helper" not in sys.argv:
        return
    idx = sys.argv.index("--run-helper")
    try:
        helper_name = sys.argv[idx + 1]
    except IndexError:
        return
    # Present argv to the helper as if it had been launched directly.
    sys.argv = [helper_name] + sys.argv[idx + 2:]
    _ensure_code_dir_on_syspath()
    import runpy
    # alter_sys=True installs the helper as sys.modules['__main__'] for the run.
    # Without it a spawn Pool cannot pickle the helper's own module-level
    # functions (they resolve against mesa.py's __main__ and are not found).
    # See learning.md "--run-helper must own __main__".
    runpy.run_module(helper_name, run_name="__main__", alter_sys=True)
    raise SystemExit(0)


def _launch_helper_subprocess(file_name: str, extra_args: list[str] | None = None):
    """Launch a helper tool as a subprocess. Works for both source and frozen."""
    args = list(extra_args or [])
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        # Re-exec this binary as the helper — no separate bundle to duplicate
        # the stack. Handled by _maybe_run_helper at entry.
        _launch_gui_process([sys.executable, "--run-helper", file_name, *args],
                            f"{file_name} (self)")
        return
    python_script, exe_file = get_script_paths(file_name)
    if getattr(sys, "frozen", False):
        _launch_gui_process([exe_file, *args], f"{file_name} exe")
    else:
        python_exe = sys.executable or "python"
        _launch_gui_process([python_exe, python_script, *args], f"{file_name} script")


def _launch_helper(file_name: str, extra_args: list[str] | None = None, base_dir: str | None = None):
    if file_name in INPROCESS_HELPERS:
        try:
            return _launch_helper_inprocess(file_name, base_dir=base_dir)
        except Exception as exc:
            log_to_logfile(f"Failed to launch {file_name} in-process: {exc}")
            python_script, exe_file = get_script_paths(file_name)
            if os.path.exists(python_script) or os.path.exists(exe_file):
                log_to_logfile(f"Falling back to subprocess launch for {file_name}")
                return _launch_helper_subprocess(file_name, extra_args)

            if main_window is not None:
                QMessageBox.critical(
                    main_window,
                    "Launch failed",
                    f"Could not open '{file_name}'.\n\n{exc}",
                )
            return None

    return _launch_helper_subprocess(file_name, extra_args)


# ---------------------------------------------------------------------
# Button handlers
# ---------------------------------------------------------------------
def geocodes_grids():
    log_to_logfile("Launching geocode_manage")
    _launch_helper("geocode_manage", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def open_assets():
    log_to_logfile("Launching asset_manage")
    _launch_helper("asset_manage", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def edit_processing_setup():
    log_to_logfile("Launching processing_setup")
    _launch_helper("processing_setup", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def open_process_all():
    log_to_logfile("[Process] STARTED")
    log_to_logfile("Launching processing_pipeline_run")
    _launch_helper("processing_pipeline_run", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def make_atlas():
    log_to_logfile("Launching atlas_manage")
    _launch_helper("atlas_manage", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def open_combined_map():
    # Unified Maps window (Overview + Segmentation + Assets). Replaced the two
    # former standalone viewers (map_overview, asset_map_view), which are no
    # longer built — see devtools/build_all.py helpers list.
    log_to_logfile("Launching combined_map subprocess")
    # Must pass the working dir like every other helper: without it the child
    # falls back to PROJECT_BASE (the exe folder), which since 5.6 is no longer
    # the workspace. See learning.md "Workspace relocation broke helper lookup
    # and the Maps window".
    _launch_helper_subprocess("combined_map", ["--original_working_directory", original_working_directory])

def open_present_files():
    log_to_logfile("Launching report_generate")
    _launch_helper("report_generate", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def open_segmentation_setup():
    # Config-only popup (Configure → Classification): writes segmv_* to config.ini.
    # The clustering itself runs as the Classification stage of Process (step 3).
    # Launched as a subprocess for isolation, matching the other helper windows.
    log_to_logfile("Launching segmentation_setup subprocess")
    _launch_helper_subprocess("segmentation_setup", ["--original_working_directory", original_working_directory])

def open_data_analysis_presentation():
    log_to_logfile("Launching analysis_present")
    _launch_helper("analysis_present", ["--original_working_directory", original_working_directory], base_dir=original_working_directory)

def open_special_focus():
    """Configure → 'Special focus': one window hosting the Lines and Analysis
    setup tools as in-place button-tabs (like the Maps window). Replaces the two
    former Configure cards. The combined window lives in its own subprocess
    (special_focus.py) so its embedded apps' heavy deps stay out of mesa.exe."""
    log_to_logfile("Launching special_focus subprocess")
    _launch_helper_subprocess("special_focus", ["--original_working_directory", original_working_directory])


# ---------------------------------------------------------------------
# Backup / restore / clear (unchanged logic, Qt dialogs)
# ---------------------------------------------------------------------
class _BackupSignals(QObject):
    """Bridge progress updates from the backup/restore worker thread back to
    the GUI thread. Always create on the GUI thread so emitted signals are
    delivered there."""
    progress = Signal(int, int, str)        # current, total, current_arcname
    finished = Signal(str)                  # result_path (empty on failure)
    failed = Signal(str)                    # error message


class _ArchiveProgressDialog(QDialog):
    """Backup/restore progress dialog. Custom layout: status label, then a
    proper-height progress bar, then a *centered* action button below.

    The button reads "Exporting…" / "Importing…" while the worker is
    running (disabled), and flips to "OK" (primary-styled, enabled) when
    the work finishes. Closing the window is blocked until the worker
    finishes — the OK button is the only way to dismiss.
    """

    def __init__(self, parent, title: str, action_word: str):
        super().__init__(parent)
        self._action_word = action_word
        self._finished = False
        self._worker_thread = None  # set later via set_worker_thread()
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(480)
        # Strip the close button so the operator can't dismiss mid-zip
        # (the worker would keep running but the UI wouldn't know).
        try:
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)
        except Exception:
            pass

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        self._label = QLabel("Preparing…")
        self._label.setWordWrap(True)
        self._label.setMinimumHeight(44)
        layout.addWidget(self._label)

        self._bar = QProgressBar()
        self._bar.setMinimumHeight(24)
        self._bar.setTextVisible(True)
        self._bar.setAlignment(Qt.AlignCenter)
        self._bar.setFormat("%p%")
        self._bar.setRange(0, 0)  # busy spinner until first progress tick
        layout.addWidget(self._bar)

        self._btn_row = QHBoxLayout()
        self._btn_row.addStretch()
        self._btn = QPushButton(f"{action_word}…")
        self._btn.setEnabled(False)
        self._btn.setMinimumWidth(160)
        self._btn_row.addWidget(self._btn)
        self._btn_row.addStretch()
        layout.addLayout(self._btn_row)

    # --- Compatibility shims so existing progress-callback code still works ---
    def setLabelText(self, s: str) -> None:
        self._label.setText(s)

    def maximum(self) -> int:
        return self._bar.maximum()

    def setRange(self, lo: int, hi: int) -> None:
        self._bar.setRange(lo, hi)

    def setValue(self, v: int) -> None:
        self._bar.setValue(v)

    # --- Terminal state ---
    def finalize(self, label_text: str, *, success: bool,
                 extra_button: tuple[str, object] | None = None) -> None:
        if self._bar.maximum() <= 0:
            self._bar.setRange(0, 1)
        self._bar.setValue(self._bar.maximum() if success else 0)
        self._label.setText(label_text)
        if extra_button is not None:
            text, on_click = extra_button
            secondary = QPushButton(text)
            secondary.setMinimumWidth(160)
            secondary.clicked.connect(on_click)
            # btn_row is [stretch, _btn, stretch]; put this to the left of OK.
            self._btn_row.insertWidget(1, secondary)
        self._btn.setText("OK")
        self._btn.setEnabled(True)
        self._btn.setDefault(True)
        self._btn.setProperty("role", "primary" if success else "danger")
        # Re-polish so the role-based stylesheet picks up the new property.
        try:
            self._btn.style().unpolish(self._btn)
            self._btn.style().polish(self._btn)
        except Exception:
            pass
        try:
            self._btn.clicked.disconnect()
        except Exception:
            pass
        self._btn.clicked.connect(self.accept)
        self._finished = True

    def set_worker_thread(self, t) -> None:
        """Let the dialog know which worker thread is doing the zip; used
        by closeEvent so a missed finalize doesn't permanently trap the
        user (if worker has exited, close is allowed even without
        finalize)."""
        self._worker_thread = t

    def closeEvent(self, event):
        # Allow close if either the work has been finalised normally, OR
        # the worker thread has exited (e.g. finished/failed signal got
        # lost — we still let the operator dismiss instead of trapping
        # them in a dead modal).
        worker_alive = bool(self._worker_thread is not None
                            and self._worker_thread.is_alive())
        if self._finished or not worker_alive:
            event.accept()
        else:
            event.ignore()


def _iter_backup_files(root_path: Path):
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            yield Path(dirpath) / fn

# Classify a file under output/ into a backup category, or None for files that
# must never ship. Categories mirror the Manage-data export dialog:
#   - "tiles"     -> output/mbtiles/ (rendered H3 rasters)
#   - "reports"   -> output/reports/ (generated Word/Excel reports)
#   - "databases" -> output/geoparquet/, output/segmentation_mv/, and any other
#                    processed output (catch-all so nothing is silently dropped)
# Never shipped (return None): output/cache/ (regenerable basemap tile cache) and
# the runtime pipeline lock.
def _classify_output_file(file_path: Path, output_dir: Path):
    if file_path.name == ".pipeline.lock":
        return None
    try:
        parts = file_path.relative_to(output_dir).parts
    except ValueError:
        return "databases"
    top = parts[0] if parts else ""
    if top == "cache":
        return None
    if top.startswith("arcgis"):
        return None   # a second copy of the results; stage 7 writes it again
    if top == "mbtiles":
        return "tiles"
    if top == "reports":
        return "reports"
    return "databases"

# --- AI connection settings (secrets/ table) -------------------------------
# Stored in secrets/ai_connection.parquet, OUTSIDE output/ so it survives
# "Clear generated data" and is left out of backups unless the user opts in
# (secrets/ is not in the default backup set). Holds the AI backend connection
# only (provider + token + Ollama endpoint); whether descriptions run is a
# per-pass choice in Classification setup. The token lives only in this table.
def ai_connection_path(base_dir: str) -> str:
    return os.path.join(base_dir, "secrets", "ai_connection.parquet")

def read_ai_connection(base_dir: str) -> dict:
    path = ai_connection_path(base_dir)
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_parquet(path)
        if df is None or df.empty:
            return {}
        row = df.iloc[-1].to_dict()
        return {k: ("" if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v))
                for k, v in row.items()}
    except Exception:
        return {}

def write_ai_connection(base_dir: str, settings: dict) -> None:
    os.makedirs(os.path.join(base_dir, "secrets"), exist_ok=True)
    pd.DataFrame([settings]).to_parquet(ai_connection_path(base_dir), index=False)

# Demo packages from the mesa_demodata project carry a plain-text description of
# themselves: synthetic vs real data, sources and the credits they require, and the
# package's measured asset overlap.
#
# Matched by EXACT member name, never a `docs/` prefix. docs/ holds the user guides
# and docs/templates/report_about.md, which report_generate reads at runtime — a
# prefix match would let any archive replace either. _safe_zip_member_names blocks
# traversal but not a member legitimately naming an existing doc.
DEMO_README_MEMBER = "docs/readme_demodata.txt"


def _safe_zip_member_names(names: list[str]) -> list[str]:
    safe: list[str] = []
    for member in names:
        name = str(member or "").replace("\\", "/")
        if not name or name.startswith("/"):
            continue
        parts = [p for p in name.split("/") if p]
        if any(p == ".." for p in parts):
            continue
        safe.append("/".join(parts))
    return safe

def create_backup_archive(
    base_dir: str,
    destination_path: str,
    *,
    include_databases: bool = True,
    include_tiles: bool = True,
    include_reports: bool = True,
    compression_kind: str = "deflate",
    include_ai_token: bool = False,
    progress_cb=None,
) -> str:
    """Create a backup zip at destination_path.

    destination_path is the full zip path the caller wants the file written
    to; ``.zip`` is appended if no suffix is present, and parent directories
    are created as needed.

    Input data (input/ + config.ini) is always included. Output data ships by
    category, each independently toggleable (see _classify_output_file):
      include_databases: output/geoparquet/, output/segmentation_mv/, other
        processed output. Small but the analytical core of a project.
      include_tiles: output/mbtiles/. Large (often gigabytes) and regenerable
        from tbl_flat, so often dropped to keep the backup small.
      include_reports: output/reports/ (generated Word/Excel reports).
    The downloaded basemap cache (output/cache/) and the runtime pipeline lock
    are never included, regardless of the flags.

    compression_kind: "deflate" (universal, what zip always supported) or
    "lzma" (~30-40% smaller on text/parquet, requires modern unzip — Windows
    Explorer's built-in Extract can't open these; 7-Zip and macOS open them).
    """
    base = Path(base_dir)
    dest = Path(destination_path)
    if not dest.suffix:
        dest = dest.with_suffix(".zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dest
    config_path = base / "config.ini"
    input_dir = base / "input"
    output_dir = base / "output"
    files_to_add: list[tuple[Path, str]] = []
    if config_path.is_file():
        files_to_add.append((config_path, "config.ini"))
    # Input is always included in full.
    if input_dir.is_dir():
        for file_path in _iter_backup_files(input_dir):
            if file_path.is_file():
                files_to_add.append((file_path, file_path.relative_to(base).as_posix()))

    # Output is filtered per category; cache + runtime lock never ship.
    include_by_cat = {
        "databases": include_databases,
        "tiles": include_tiles,
        "reports": include_reports,
    }
    skipped_counts = {"databases": 0, "tiles": 0, "reports": 0}
    if output_dir.is_dir():
        for file_path in _iter_backup_files(output_dir):
            if not file_path.is_file():
                continue
            cat = _classify_output_file(file_path, output_dir)
            if cat is None:
                continue  # cache / lock: excluded unconditionally
            if not include_by_cat.get(cat, True):
                skipped_counts[cat] = skipped_counts.get(cat, 0) + 1
                continue
            files_to_add.append((file_path, file_path.relative_to(base).as_posix()))

    # DEMO_README_MEMBER is deliberately NOT added here. It describes the package as
    # delivered — including its measured asset overlap — so once the user has evolved
    # the project that claim no longer holds. Letting it fall away on the first backup
    # is the point: restore_backup_archive drops any stale copy, so the description
    # exists exactly while it is true. Do not "fix" this asymmetry.
    #
    # The AI token (secrets/ai_connection.parquet) lives outside input/ and
    # output/, so it never enters the archive unless the user explicitly opts in.
    if include_ai_token:
        ai_path = base / "secrets" / "ai_connection.parquet"
        if ai_path.is_file():
            files_to_add.append((ai_path, "secrets/ai_connection.parquet"))

    if compression_kind == "lzma":
        zf_kwargs = dict(compression=zipfile.ZIP_LZMA)
    else:
        zf_kwargs = dict(compression=zipfile.ZIP_DEFLATED, compresslevel=6)
    total = len(files_to_add)
    with zipfile.ZipFile(zip_path, mode="w", **zf_kwargs) as zf:
        for i, (file_path, arcname) in enumerate(files_to_add, start=1):
            # Per-entry override is needed because ZIP_LZMA isn't valid as a
            # default in older Python tarballs; passing it via write keeps
            # us safe across versions.
            zf.write(file_path, arcname=arcname, compress_type=zf_kwargs["compression"])
            if progress_cb is not None:
                try:
                    progress_cb(i, total, arcname)
                except Exception:
                    pass  # never let a UI callback break the backup
    skipped_summary = ", ".join(f"{cat}: {n} file(s)"
                                for cat, n in skipped_counts.items() if n)
    if skipped_summary:
        log_to_logfile(f"Created backup archive: {zip_path} "
                       f"(excluded by category — {skipped_summary})")
    else:
        log_to_logfile(f"Created backup archive: {zip_path}")
    return str(zip_path)

def _read_config_mesa_version(text: str) -> "str | None":
    """Extract the mesa_version value from raw config.ini text.

    Line-based rather than configparser: config.ini uses '#' as hex-colour DATA
    elsewhere, which a plain parser mishandles. mesa_version itself is a simple
    value, so a targeted match is both safe and robust.
    """
    m = re.search(r'(?mi)^\s*mesa_version\s*=\s*(.+?)\s*$', text or "")
    if not m:
        return None
    val = m.group(1).split('#', 1)[0].strip()
    return val or None


def _archive_mesa_version(zip_path: str) -> "str | None":
    """The mesa_version recorded in a backup's config.ini, or None."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            member = "config.ini" if "config.ini" in names else next(
                (n for n in names if n.endswith("/config.ini")), None)
            if not member:
                return None
            return _read_config_mesa_version(zf.read(member).decode("utf-8", "ignore"))
    except Exception:
        return None


def _archive_has_geoparquet_output(zip_path: str) -> bool:
    """True if the backup carries processed output (so 'upgrade in place' is even
    an option). Input-only backups have none, so re-import is their only path."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return any(n.startswith("output/geoparquet/") and n.endswith(".parquet")
                       for n in zf.namelist())
    except Exception:
        return False


def _version_tuple(s) -> tuple:
    return tuple(int(p) for p in re.findall(r'\d+', str(s or ""))[:3])


def _version_is_older(a, b) -> bool:
    """Is version a older than b? Pads so '5.3' < '5.6.0' compares correctly."""
    ta, tb = _version_tuple(a), _version_tuple(b)
    n = max(len(ta), len(tb), 1)
    return ta + (0,) * (n - len(ta)) < tb + (0,) * (n - len(tb))


def _stamp_config_version(cfg_path: Path, version: str) -> bool:
    """Rewrite the mesa_version value in a config.ini in place, preserving every
    other byte. Returns True if a mesa_version line was found and updated."""
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except Exception:
        return False
    new, n = re.subn(r'(?mi)^(\s*mesa_version\s*=\s*).*$',
                     lambda m: m.group(1) + version, text)
    if n == 0:
        return False
    try:
        cfg_path.write_text(new, encoding="utf-8")
        return True
    except Exception:
        return False


def _migrate_geocode_group_names(base_dir: str) -> None:
    """Pad pre-5.7 H3/QDGC group names in a workspace (no-op when already current)."""
    try:
        _ensure_code_dir_on_syspath()
        from mesa_shared import migrate_geocode_group_names
        migrate_geocode_group_names(base_dir, log=log_to_logfile)
    except Exception as exc:
        log_to_logfile(f"Geocode names: migration skipped: {exc}")


def restore_backup_archive(base_dir: str, zip_path: str, *, mode: str = "as_is",
                           stamp_version: "str | None" = None, progress_cb=None) -> None:
    """Restore a backup into base_dir.

    mode:
      "as_is"   — restore input/, output/, config.ini as stored (same-version).
      "upgrade" — like as_is, then stamp mesa_version to the running version
                  (keeps the stored, older-computed results; values may predate
                  fixes).
      "reimport"— restore input/ + config.ini but NOT output/, then stamp
                  mesa_version. The operator re-runs Process to regenerate a
                  current-version result from the raw inputs.
    See learning.md "Opening old backups in a newer MESA".
    """
    base = Path(base_dir)
    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(zip_path)
    include_output = (mode != "reimport")
    with zipfile.ZipFile(zip_file, mode="r") as zf:
        safe_members = _safe_zip_member_names(zf.namelist())
        to_extract = [
            m for m in safe_members
            if m == "config.ini" or m == DEMO_README_MEMBER
            or m.startswith("input/")
            or (include_output and m.startswith("output/"))
            or m.startswith("secrets/")  # restored only if the backup opted to include it
            or m.startswith("qgis/")     # a package may ship qgis/mesa_results.qgz (or mesa.qgz)
        ]
        has_config = "config.ini" in to_extract
        for folder_name in ("input", "output"):
            folder = base / folder_name
            if folder.exists() and folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
        # Only clear the current settings when the archive can put them back.
        # Deleting a config.ini we cannot replace leaves the project unstartable.
        cfg = base / "config.ini"
        if has_config and cfg.exists() and cfg.is_file():
            # Keep a one-level backup before the archive overwrites the config, so an
            # experimental/accidental restore is recoverable — restore is otherwise
            # irreversible and takes mesa_version from the archive. config.ini.bak is
            # the config as it was immediately before THIS restore.
            try:
                shutil.copy2(cfg, base / "config.ini.bak")
                log_to_logfile("Saved current config before restore: config.ini.bak")
            except Exception:
                pass
            try:
                cfg.unlink()
            except Exception:
                pass
        # The opposite rule applies to the package description, deliberately: it is a
        # claim ABOUT the archive (sources, credits, measured overlap), so one left
        # over from an earlier restore would credit the wrong data. config.ini is
        # infrastructure the project needs; a wrong readme is worse than none.
        stale_readme = base / DEMO_README_MEMBER
        if stale_readme.is_file():
            try:
                stale_readme.unlink()
            except Exception:
                pass
        if not has_config:
            log_to_logfile(
                f"Backup archive contains no config.ini: {zip_file.name} — "
                "keeping the current settings."
            )
        total = len(to_extract)
        for i, member in enumerate(to_extract, start=1):
            target = (base / Path(member)).resolve()
            base_resolved = base.resolve()
            if target != base_resolved and base_resolved not in target.parents:
                raise ValueError(f"Unsafe ZIP member: {member}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if progress_cb is not None:
                try:
                    progress_cb(i, total, member)
                except Exception:
                    pass
    if stamp_version:
        ok = _stamp_config_version(base / "config.ini", stamp_version)
        log_to_logfile(
            f"Restore [{mode}]: stamped mesa_version={stamp_version} "
            f"({'ok' if ok else 'no mesa_version line found — left unchanged'})"
        )
    # Packages from MESA 5.6 and earlier carry unpadded names (H3_R7).
    _migrate_geocode_group_names(str(base))
    check_and_create_folders()
    log_to_logfile(f"Restored backup archive: {zip_file} (mode={mode})")


# ---------------------------------------------------------------------
# Host capability snapshot
# ---------------------------------------------------------------------
def _powershell_json(command: str) -> object | None:
    if os.name != "nt":
        return None
    try:
        if str(os.environ.get("MESA_NO_POWERSHELL", "")).strip().lower() in ("1", "true", "yes", "on"):
            return None
        flags = 0
        try:
            flags = subprocess.CREATE_NO_WINDOW
        except Exception:
            flags = 0
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=flags,
        )
        out = (out or "").strip()
        if not out:
            return None
        return json.loads(out)
    except Exception:
        return None

def _windows_global_memory_status() -> dict | None:
    if os.name != "nt":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return {
            "ram_total_gb": round(float(stat.ullTotalPhys) / (1024 ** 3), 2),
            "ram_available_gb": round(float(stat.ullAvailPhys) / (1024 ** 3), 2),
        }
    except Exception:
        return None

def _wmic_list(command_args: list[str]) -> list[dict] | None:
    if os.name != "nt":
        return None
    try:
        if str(os.environ.get("MESA_NO_WMIC", "")).strip().lower() in ("1", "true", "yes", "on"):
            return None
        flags = 0
        try:
            flags = subprocess.CREATE_NO_WINDOW
        except Exception:
            flags = 0
        out = subprocess.check_output(
            command_args, stderr=subprocess.DEVNULL, text=True, creationflags=flags,
        )
        txt = (out or "").strip()
        if not txt:
            return None
        blocks: list[dict] = []
        cur: dict = {}
        for raw in txt.splitlines():
            line = raw.strip("\r\n")
            if not line:
                if cur:
                    blocks.append(cur)
                    cur = {}
                continue
            if "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if k:
                cur[k] = v
        if cur:
            blocks.append(cur)
        return blocks or None
    except Exception:
        return None

_FAKE_GPU_NAME_FRAGMENTS = (
    "microsoft basic display",
    "microsoft basic render",
    "remote display adapter",
    "idd driver",
)


def _is_real_gpu_name(name: str) -> bool:
    n = (name or "").strip().lower()
    if not n:
        return False
    return not any(frag in n for frag in _FAKE_GPU_NAME_FRAGMENTS)


def _query_gpu_vram_registry_gb() -> float | None:
    """Return the largest dedicated VRAM (in GB) reported via the GPU class
    registry key. Reads HardwareInformation.qwMemorySize (REG_QWORD), which
    is the true 64-bit size — Win32_VideoController.AdapterRAM is a 32-bit
    field capped at ~4 GB and is wrong on every modern card."""
    try:
        ps = (
            "$ErrorActionPreference='Stop';"
            "$items = Get-ItemProperty -Path "
            "'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\*' "
            "-ErrorAction SilentlyContinue;"
            "$vals = @($items | ForEach-Object { $_.'HardwareInformation.qwMemorySize' } "
            "| Where-Object { $_ -ne $null -and $_ -gt 0 });"
            "if ($vals.Count -gt 0) { ($vals | Measure-Object -Maximum).Maximum } else { 0 }"
        )
        flags = 0
        try:
            flags = subprocess.CREATE_NO_WINDOW
        except Exception:
            flags = 0
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            stderr=subprocess.DEVNULL, text=True, creationflags=flags, timeout=8,
        )
        v = float((out or "0").strip() or 0)
        if v <= 0:
            return None
        return round(v / (1024 ** 3), 1)
    except Exception:
        return None


def _collect_gpu_info_windows() -> dict:
    out: dict = {}
    gpus: list[dict] = []
    try:
        gpu = _powershell_json(
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name, DriverVersion, AdapterRAM | ConvertTo-Json -Depth 2"
        )
        if isinstance(gpu, list):
            gpus = [g for g in gpu if isinstance(g, dict)]
        elif isinstance(gpu, dict):
            gpus = [gpu]
        if gpus:
            out["gpu_probe_method"] = "powershell_cim"
    except Exception:
        gpus = []
    if not gpus:
        try:
            blocks = _wmic_list(["wmic", "path", "Win32_VideoController", "get", "Name,DriverVersion,AdapterRAM", "/format:list"])
            if blocks:
                out["gpu_probe_method"] = "wmic"
                for b in blocks:
                    try:
                        v = b.get("AdapterRAM")
                        if v is not None:
                            b["AdapterRAM"] = float(re.sub(r"[^0-9.]", "", str(v)) or 0)
                    except Exception:
                        b["AdapterRAM"] = None
                gpus = blocks
        except Exception:
            gpus = []
    if not gpus:
        out["gpu_probe_method"] = "unavailable"
        return out

    real = [g for g in gpus if _is_real_gpu_name(str(g.get("Name") or ""))]
    chosen = real or gpus
    names = [str(g.get("Name") or "").strip() for g in chosen if str(g.get("Name") or "").strip()]
    drivers = [str(g.get("DriverVersion") or "").strip() for g in chosen if str(g.get("DriverVersion") or "").strip()]

    wmi_max_gb: float | None = None
    for g in chosen:
        try:
            v = g.get("AdapterRAM")
            if v in (None, "", 0):
                continue
            gb = round(float(v) / (1024 ** 3), 1)
            if wmi_max_gb is None or gb > wmi_max_gb:
                wmi_max_gb = gb
        except Exception:
            continue

    # Win32_VideoController.AdapterRAM is a 32-bit field that caps near 4 GB.
    # Trust the registry's qwMemorySize whenever it reports a larger value.
    reg_gb = _query_gpu_vram_registry_gb()
    if reg_gb is not None and (wmi_max_gb is None or reg_gb > wmi_max_gb):
        ram_gb = reg_gb
    else:
        ram_gb = wmi_max_gb

    out["gpu_count"] = len(chosen)
    out["gpu_names"] = "; ".join(names) if names else None
    out["gpu_driver_versions"] = "; ".join(drivers) if drivers else None
    out["gpu_adapter_ram_gb"] = ram_gb if ram_gb is not None else None
    return out

def _windows_friendly_release() -> str:
    """Return '11' on Windows 11 instead of Python's misleading '10'."""
    release = platform.release()
    if platform.system() != "Windows" or release != "10":
        return release
    try:
        ver = platform.version()  # e.g. "10.0.22631"
        build = int(ver.split(".")[-1])
        if build >= 22000:
            return "11"
    except Exception:
        pass
    return release


def _friendly_platform_string() -> str:
    """A human-readable platform string.

    Windows 11 is named as such even though `platform.platform()` says
    "Windows-10-..." (kernel-level name). On macOS we render the user-
    facing release ("15.4") and arch family ("Apple Silicon" / "Intel")
    instead of `macOS-15.4-arm64-arm-64bit`. Falls back to
    `platform.platform()` on anything we don't special-case.
    """
    sys_name = platform.system()
    if sys_name == "Windows":
        rel = _windows_friendly_release()
        try:
            build = platform.version().split(".")[-1]
        except Exception:
            build = ""
        return f"Windows {rel}" + (f" build {build}" if build else "")
    if sys_name == "Darwin":
        try:
            release, _versioninfo, machine = platform.mac_ver()
        except Exception:
            release, machine = "", ""
        if not machine:
            try:
                machine = platform.machine()
            except Exception:
                machine = ""
        base = f"macOS {release}" if release else "macOS"
        if machine == "arm64":
            return f"{base} (Apple Silicon)"
        if machine == "x86_64":
            return f"{base} (Intel)"
        return f"{base} ({machine})" if machine else base
    return platform.platform()


def _collect_system_capabilities() -> dict:
    now_utc = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat() + "Z"
    try:
        if ZoneInfo is not None:
            now_local = datetime.now(ZoneInfo("Europe/Oslo")).replace(microsecond=0).isoformat()
        else:
            now_local = datetime.now().replace(microsecond=0).isoformat()
    except Exception:
        now_local = datetime.now().replace(microsecond=0).isoformat()

    out: dict = {
        "collected_at_utc": now_utc,
        "collected_at_local": now_local,
        "mesa_version": mesa_version_display,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os_name": platform.system(),
        "os_release": _windows_friendly_release(),
        "os_version": platform.version(),
        "platform": _friendly_platform_string(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count() or None,
        "project_base": PROJECT_BASE,
        "working_dir": original_working_directory,
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram_total_gb"] = round(float(vm.total) / (1024 ** 3), 2)
        out["ram_available_gb"] = round(float(vm.available) / (1024 ** 3), 2)
        out["cpu_count_physical"] = psutil.cpu_count(logical=False)
        try:
            out["cpu_freq_mhz"] = getattr(psutil.cpu_freq(), "current", None)
        except Exception:
            pass
    except Exception:
        try:
            m = _windows_global_memory_status()
            if m:
                out.update(m)
                out.setdefault("ram_probe_method", "ctypes_globalmemorystatusex")
        except Exception:
            pass
    try:
        usage = shutil.disk_usage(original_working_directory)
        out["disk_total_gb"] = round(float(usage.total) / (1024 ** 3), 2)
        out["disk_free_gb"] = round(float(usage.free) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        if os.name == "nt":
            out.update(_collect_gpu_info_windows())
    except Exception:
        pass
    return out

def _write_system_capabilities_parquet(geoparquet_dir: str, row: dict) -> str | None:
    try:
        os.makedirs(geoparquet_dir, exist_ok=True)
        out_path = os.path.join(geoparquet_dir, "tbl_system_capabilities.parquet")
        df = pd.DataFrame([row])
        try:
            wkb_point_0_0 = struct.pack("<BIdd", 1, 1, 0.0, 0.0)
        except Exception:
            wkb_point_0_0 = b""
        df["geometry"] = [wkb_point_0_0]
        import pyarrow as pa
        table = pa.Table.from_pandas(df, preserve_index=False)
        try:
            geo_md = {
                "version": "1.0.0",
                "primary_column": "geometry",
                "columns": {
                    "geometry": {
                        "encoding": "WKB",
                        "geometry_types": ["Point"],
                        "crs": {"id": {"authority": "EPSG", "code": 4326}},
                    }
                },
            }
            md = dict(table.schema.metadata or {})
            md[b"geo"] = json.dumps(geo_md, ensure_ascii=True).encode("utf-8")
            table = table.replace_schema_metadata(md)
        except Exception:
            pass
        pq.write_table(table, out_path)
        return out_path
    except Exception as e:
        try:
            log_to_logfile(f"[system] Failed to write system capabilities parquet: {e}")
        except Exception:
            pass
        return None

def _ensure_system_capabilities_snapshot(cfg: configparser.ConfigParser) -> None:
    try:
        present_keys = (
            "system_os", "system_ram_gb", "system_cpu", "system_cores",
            "system_gpu", "gpu_names", "cpu_count_logical",
        )
        default = cfg["DEFAULT"] if cfg and "DEFAULT" in cfg else {}
        has_info = any(str(default.get(k, "")).strip() for k in present_keys)
        if "SYSTEM" in cfg and cfg["SYSTEM"]:
            has_info = True
        geoparquet_dir = _detect_geoparquet_dir()
        out_path = os.path.join(geoparquet_dir, "tbl_system_capabilities.parquet")
        if has_info:
            return
        if os.path.exists(out_path) and not _snapshot_needs_refresh(out_path):
            return
        row = _collect_system_capabilities()
        written = _write_system_capabilities_parquet(geoparquet_dir, row)
        if written:
            log_to_logfile(f"[system] Wrote host capabilities snapshot: {written}")
    except Exception:
        pass


def _snapshot_needs_refresh(path: str) -> bool:
    """Detect legacy snapshot formats and re-collect when found.
    Currently triggers on the old '; '-joined gpu_adapter_ram_gb string
    (replaced by a single max value with registry fallback) and on a
    stale mesa_version that no longer matches config.ini."""
    try:
        df = pd.read_parquet(path)
        if df is None or df.empty:
            return True
        row = df.iloc[-1].to_dict()
        ram = str(row.get("gpu_adapter_ram_gb") or "")
        if "; " in ram or ram.count(".") > 1:
            return True
        recorded = str(row.get("mesa_version") or "").strip()
        if recorded and recorded != (mesa_version_display or "").strip():
            return True
    except Exception:
        return False
    return False

def _format_system_capabilities_for_about(row: dict | None) -> str:
    if not row:
        geoparquet_dir = _detect_geoparquet_dir()
        path = os.path.join(geoparquet_dir, "tbl_system_capabilities.parquet")
        return (
            "System profile not available yet.\n\n"
            "MESA writes a one-time host capability snapshot to:\n"
            f"{path}\n\n"
            "It will be created automatically on first run."
        )

    def _g(key: str) -> str:
        v = row.get(key)
        if v is None:
            return "--"
        s = str(v).strip()
        return s if s else "--"

    lines: list[str] = []
    lines.append(f"Collected (local): {_g('collected_at_local')}")
    lines.append(f"Collected (UTC):   {_g('collected_at_utc')}")
    lines.append("")
    lines.append(f"OS:        {_g('os_name')} {_g('os_release')}")
    lines.append(f"Platform:  {_g('platform')}")
    lines.append(f"Machine:   {_g('machine')}")
    lines.append("")
    cpu = _g("processor")
    if cpu == "--":
        cpu = _g("cpu")
    lines.append(f"CPU:       {cpu}")
    lines.append(f"Cores:     physical={_g('cpu_count_physical')}  logical={_g('cpu_count_logical')}")
    lines.append(f"RAM (GB):  total={_g('ram_total_gb')}  available={_g('ram_available_gb')}")
    lines.append("")
    lines.append(f"GPU:       {_g('gpu_names')}")
    lines.append(f"GPU drv:   {_g('gpu_driver_versions')}")
    lines.append(f"GPU RAM:   {_g('gpu_adapter_ram_gb')}")
    lines.append(f"GPU probe: {_g('gpu_probe_method')}")
    lines.append("")
    lines.append(f"Disk (GB): total={_g('disk_total_gb')}  free={_g('disk_free_gb')}")
    lines.append("")
    lines.append(f"Python:    {_g('python_version')}")
    lines.append(f"Exe:       {_g('python_executable')}")
    lines.append("")
    # Always show the running version, not whatever the snapshot was first
    # written with — config.ini is authoritative and the snapshot only refreshes
    # when its parquet is missing.
    lines.append(f"MESA:      {mesa_version_display or _g('mesa_version')}")
    if str(row.get("ram_probe_method") or "").strip():
        lines.append("")
        lines.append(f"RAM probe: {_g('ram_probe_method')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Main setup
# ---------------------------------------------------------------------
def _known_documents_dir() -> str:
    """The user's real Documents folder. On Windows this must come from the OS
    (SHGetKnownFolderPath) rather than expanduser("~/Documents"): the folder is
    frequently OneDrive-redirected or localized ("Dokumenter", "Documentos"),
    and the naive join would silently point at a wrong or non-existent path."""
    if sys.platform == "win32":
        try:
            from ctypes import windll, byref, c_wchar_p, Structure
            from ctypes import c_ulong, c_ushort, c_ubyte

            class _GUID(Structure):
                _fields_ = [("Data1", c_ulong), ("Data2", c_ushort),
                            ("Data3", c_ushort), ("Data4", c_ubyte * 8)]

            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            fid = _GUID(0xFDD39AD0, 0x238F, 0x46AF,
                        (c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))
            ptr = c_wchar_p()
            if windll.shell32.SHGetKnownFolderPath(byref(fid), 0, None, byref(ptr)) == 0:
                value = ptr.value
                windll.ole32.CoTaskMemFree(ptr)
                if value:
                    return value
        except Exception:
            pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def _workspace_pointer_path() -> str:
    """Where MESA remembers the workspace location — deliberately OUTSIDE the
    workspace itself (chicken-and-egg: we cannot read a setting stored in a
    folder whose location is the setting). Lives in the per-user app-config area,
    so relocating the workspace never loses the pointer to it."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Roaming")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config")
    return os.path.join(base, "MESA", "workspace.txt")


def _read_workspace_pointer() -> str | None:
    try:
        p = _workspace_pointer_path()
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val and os.path.isdir(val):
                return os.path.abspath(val)
    except Exception:
        pass
    return None


def _write_workspace_pointer(path: str) -> None:
    p = _workspace_pointer_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(os.path.abspath(path))


def _resolve_working_dir() -> str:
    """Where MESA keeps writable data (config, log, input/output, qgis, secrets).

    Running from source (dev) is unchanged: the working dir is PROJECT_BASE (the
    repo), so config_file below stays byte-for-byte PROJECT_BASE/config.ini.

    Frozen builds — the Windows .exe and the notarized macOS .app — must NOT
    write next to the executable (Program Files / the signed .app are read-only).
    They keep writable data under <Documents>/MESA, or wherever the user has
    relocated it (recorded in the workspace pointer file). The read-only
    reference material shipped next to the executable is copied in on first run
    by _seed_working_dir(). Nothing here ever deletes or overwrites existing
    data: os.makedirs(exist_ok=True) leaves a populated folder untouched."""
    if not getattr(sys, "frozen", False):
        return PROJECT_BASE
    pinned = _read_workspace_pointer()
    if pinned:
        os.makedirs(pinned, exist_ok=True)
        return pinned
    # Not created here: on a first start the user is asked where it should be
    # (_choose_workspace_at_start), and _bootstrap_config() creates what was chosen.
    return os.path.join(_known_documents_dir(), "MESA")

original_working_directory = _resolve_working_dir()
config_file = os.path.join(original_working_directory, "config.ini")
gpkg_file = os.path.join(original_working_directory, "output", "mesa.gpkg")

# First-run / migration outcome, recorded by _bootstrap_config() before the UI
# exists and surfaced to the user once the main window is up (see
# _maybe_show_workspace_notice). None/False until bootstrap runs.
_ws_first_run = False
_ws_migrated_from: str | None = None

# Populated by _bootstrap_config(), which only runs in the main process. Nothing
# here may read config.ini or touch disk at import time: in-process helpers spawn
# worker pools, and under "spawn" every child re-executes this file as
# __mp_main__. A raise at module level then kills each child before it can claim
# its task, and the pool answers by respawning it — forever.
# See learning.md "Module-level config in mesa.py hangs spawned worker pools".
config: configparser.ConfigParser | None = None
mesa_version = "MESA 5"


def _format_display_version(version: str) -> str:
    # Display the configured version string verbatim. The previous build
    # appended "(dev <sha>)" when running from a git checkout, but the
    # commit hash is internal noise for end users and analysts.
    return (version or "").strip() or "MESA"


def _read_packaged_build_info() -> dict:
    if not getattr(sys, "frozen", False):
        return {}
    try:
        info_path = resolve_path("build_info.json")
        if not os.path.exists(info_path):
            return {}
        with open(info_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


mesa_version_display = "MESA"
packaged_build_info: dict = {}
packaged_build_timestamp = ""


def _has_user_data(base: str) -> bool:
    """True when `base` holds data someone actually produced — real input or
    output, not empty scaffolding. Kept deliberately conservative: it gates both
    first-run seeding and legacy migration, so it must never mistake a fresh dir
    for a populated one (which would strand the real data) or vice-versa."""
    try:
        if os.path.isfile(os.path.join(base, "output", "mesa.gpkg")):
            return True
        gp = os.path.join(base, "output", "geoparquet")
        if os.path.isdir(gp) and any(f.endswith(".parquet") for f in os.listdir(gp)):
            return True
        for sub in ("asset", "geocode", "lines"):
            d = os.path.join(base, "input", sub)
            if os.path.isdir(d) and any(not f.startswith(".") and f.lower() != "readme.txt"
                                        for f in os.listdir(d)):
                return True
    except Exception:
        pass
    return False


def _migrate_legacy_workspace() -> str | None:
    """One-time upgrade path. Older frozen builds wrote input/output/config next
    to the executable; from 5.6 the working dir is <Documents>/MESA. If the
    legacy data still sits beside the exe AND the new working dir is still fresh,
    move it in so nothing 'disappears' for the user on upgrade.

    Fires at most once and NEVER writes into a populated workspace: it bails the
    moment the target already holds user data, and skips any item whose target
    already exists. Additive and non-destructive by construction. Returns the
    source path when something was moved, else None. Must run BEFORE
    _seed_working_dir() — otherwise seeded sample data would make the target look
    populated and suppress the migration."""
    if not getattr(sys, "frozen", False):
        return None
    legacy = PROJECT_BASE
    dst = original_working_directory
    if os.path.abspath(legacy) == os.path.abspath(dst):
        return None
    # log.txt is written at runtime and never shipped, so its presence beside the
    # exe means an OLDER MESA was actually run from this folder (an in-place
    # upgrade) — as opposed to a fresh extraction, whose shipped sample
    # input/output would otherwise look like user data and trigger a false move.
    if not os.path.isfile(os.path.join(legacy, "log.txt")):
        return None
    if not _has_user_data(legacy) or _has_user_data(dst):
        return None
    # config.ini carries the user's edited settings; input/output/secrets/log are
    # their data. docs/qgis/system_resources are shipped templates — left behind
    # and re-seeded fresh rather than moved.
    moved = False
    for name in ("config.ini", "input", "output", "secrets", "log.txt"):
        src = os.path.join(legacy, name)
        tgt = os.path.join(dst, name)
        if not os.path.exists(src) or os.path.exists(tgt):
            continue
        try:
            shutil.move(src, tgt)  # copy+delete across devices
            moved = True
        except Exception:
            # Deleting the source can fail (e.g. Program Files); a copy still
            # rescues the data, and the stale original is harmless.
            try:
                if os.path.isdir(src):
                    shutil.copytree(src, tgt)
                else:
                    shutil.copy2(src, tgt)
                moved = True
            except Exception:
                pass
    return legacy if moved else None


def _seed_working_dir() -> None:
    """First run in a fresh working dir: copy the read-only reference material
    bundled in the app (config.ini, docs, qgis templates, system_resources, and
    the sample input data) into original_working_directory, the way build_all.py
    stages them next to mesa.exe on Windows. Only what's MISSING is copied — seed
    is additive, never destructive: it must never overwrite or clear an existing
    item. On Windows/dev the bundled path resolves to the working dir itself, so
    every copy is a no-op. Empty runtime folders (input/*, output) are made by
    check_and_create_folders instead."""
    for name in ("config.ini", "docs", "qgis", "system_resources", "input"):
        dst = os.path.join(original_working_directory, name)
        if os.path.exists(dst):
            continue  # already present → never touch it
        try:
            src = resolve_path(name)
            if os.path.abspath(src) == os.path.abspath(dst) or not os.path.exists(src):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        except Exception:
            pass


# What the start-up questions below led to; read by the UI once it is up.
_ws_asked = False
_ws_archived_to: str | None = None


def _program_version() -> str:
    """mesa_version of the config.ini template this build ships."""
    from mesa_shared import config_mesa_version
    for base in (RESOURCE_BASE, PROJECT_BASE):
        version = config_mesa_version(os.path.join(base, "config.ini"))
        if version:
            return version
    return ""


def _upgrade_config_from_template() -> list[str]:
    """Add the settings this version's config.ini template has and the data
    folder's config.ini lacks. Values already there are never changed; running
    from source the two are the same file and nothing happens.
    See learning.md "config.ini is the one settings store"."""
    template = next((p for p in (os.path.join(b, "config.ini") for b in (RESOURCE_BASE, PROJECT_BASE))
                     if os.path.isfile(p)), "")
    if not template:
        return []
    try:
        # This runs before the __main__ block has put code/ on sys.path.
        _ensure_code_dir_on_syspath()
        from mesa_shared import upgrade_config_file
        added = upgrade_config_file(Path(config_file), Path(template))
    except Exception as exc:
        log_to_logfile(f"config.ini: could not add the settings this version expects: {exc}")
        return []
    if added:
        log_to_logfile(f"config.ini: added {len(added)} setting(s) this version expects, "
                       f"with their defaults: {', '.join(added)}")
    return added


def _set_working_dir(path: str) -> None:
    global original_working_directory, config_file, gpkg_file
    original_working_directory = os.path.abspath(path)
    config_file = os.path.join(original_working_directory, "config.ini")
    gpkg_file = os.path.join(original_working_directory, "output", "mesa.gpkg")


def _program_only_sentence() -> str:
    """What the program is on this system, for the first-start window."""
    if sys.platform == "darwin":
        return "The MESA application is only the program: nothing you put inside it is read."
    return "The folder with mesa.exe is only the program: nothing you put there is read."


def _ask_for_new_workspace(ms) -> None:
    """First start: let the user decide where the data folder goes, before anything is written."""
    from PySide6.QtWidgets import QApplication, QDialogButtonBox
    global _ws_asked
    QApplication.instance() or QApplication(sys.argv)
    documents_default = os.path.join(_known_documents_dir(), "MESA")
    suggested = ms.suggest_workspace_dir(_known_documents_dir(), os.path.expanduser("~"))

    dlg = QDialog()
    dlg.setWindowTitle("Welcome to MESA")
    dlg.setMinimumWidth(620)
    lay = QVBoxLayout(dlg)
    intro = QLabel(
        "MESA keeps a project's input data, results, reports and settings in a <b>data folder</b> "
        f"of its own, separate from the program. {_program_only_sentence()}<br><br>"
        "Choose where the data folder should be. You can open it or move it later under the "
        "Config tab.")
    intro.setWordWrap(True)
    lay.addWidget(intro)
    row = QHBoxLayout()
    field = QLineEdit(suggested)
    field.setReadOnly(True)
    browse = QPushButton("Choose another folder…")
    row.addWidget(field, 1)
    row.addWidget(browse)
    lay.addLayout(row)
    note = QLabel("")
    note.setWordWrap(True)
    lay.addWidget(note)

    def _refresh() -> None:
        provider = ms.cloud_sync_provider(field.text())
        if provider:
            note.setText(
                f"<b>This folder is synchronised by {provider}.</b> A MESA project is often several "
                "gigabytes of files that change while MESA runs. Synchronising them is slow and can "
                "interrupt processing. A folder outside the synchronised area is the safer choice.")
        elif os.path.normcase(field.text()) != os.path.normcase(documents_default) and \
                ms.cloud_sync_provider(documents_default):
            note.setText(
                f"Your Documents folder is synchronised by {ms.cloud_sync_provider(documents_default)}, "
                "so a folder outside it is proposed.")
        else:
            note.setText("")

    def _browse() -> None:
        picked = QFileDialog.getExistingDirectory(dlg, "Choose where MESA keeps your data",
                                                  os.path.dirname(field.text()) or os.path.expanduser("~"))
        if picked:
            field.setText(ms.resolve_workspace_choice(picked))
            _refresh()

    browse.clicked.connect(_browse)
    buttons = QDialogButtonBox()
    use_btn = buttons.addButton("Use this folder", QDialogButtonBox.AcceptRole)
    buttons.addButton("Exit", QDialogButtonBox.RejectRole)
    use_btn.setDefault(True)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    lay.addWidget(buttons)
    _refresh()

    if dlg.exec() != QDialog.Accepted:
        raise SystemExit(0)
    chosen = os.path.abspath(field.text())
    os.makedirs(chosen, exist_ok=True)
    if os.path.normcase(chosen) != os.path.normcase(os.path.abspath(documents_default)):
        _write_workspace_pointer(chosen)
    _set_working_dir(chosen)
    _ws_asked = True


def _ask_about_existing_workspace(ms, seen: str, program: str) -> None:
    """A data folder from another MESA version: keep working in it, or set it aside and start empty."""
    from PySide6.QtWidgets import QApplication
    global _ws_asked, _ws_archived_to
    QApplication.instance() or QApplication(sys.argv)
    workspace = os.path.abspath(original_working_directory)
    while True:
        box = QMessageBox()
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Existing MESA data found")
        box.setText(f"This is MESA {program}. Your data folder was last used with MESA {seen}:")
        box.setInformativeText(
            f"{workspace}\n\n"
            "Continue with this data: the project is kept as it is. Results made by the earlier "
            "version may not match this one, so run Process again if anything looks wrong.\n\n"
            "Start with an empty project: the folder above is renamed so the old data is kept, "
            "and a new, empty data folder takes its place. Nothing is deleted.")
        keep_btn = box.addButton("Continue with this data", QMessageBox.AcceptRole)
        fresh_btn = box.addButton("Start with an empty project", QMessageBox.DestructiveRole)
        box.addButton("Exit", QMessageBox.RejectRole)
        box.setDefaultButton(keep_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is keep_btn:
            _ws_asked = True
            return
        if clicked is not fresh_btn:
            raise SystemExit(0)
        try:
            _ws_archived_to = ms.archive_workspace(workspace, seen)
            _ws_asked = True
            return
        except OSError as exc:
            QMessageBox.warning(
                None, "Could not set the old data aside",
                f"The folder could not be renamed:\n\n{exc}\n\n"
                "A file in it is probably open in another program, or still being synchronised. "
                "Close what is using it and try again, or continue with the existing data.")


def _choose_workspace_at_start() -> None:
    """Packaged builds: ask where the data goes on a first start, and what to do with
    data from another version. Runs before anything is written, and never in a child process."""
    if not getattr(sys, "frozen", False):
        return
    try:
        import multiprocessing
        if multiprocessing.parent_process() is not None or any(
                str(a).startswith("--multiprocessing") for a in sys.argv[1:]):
            return
    except Exception:
        pass
    _ensure_code_dir_on_syspath()
    try:
        import mesa_shared as ms
    except Exception:
        return
    program = _program_version()
    seen = ms.workspace_version_seen(original_working_directory)
    if not seen:
        legacy_data_beside_exe = (os.path.isfile(os.path.join(PROJECT_BASE, "log.txt"))
                                  and _has_user_data(PROJECT_BASE))
        if legacy_data_beside_exe or _read_workspace_pointer():
            return      # an upgrade in place is migrated; a pinned folder was chosen already
        _ask_for_new_workspace(ms)
    elif program and seen != program:
        _ask_about_existing_workspace(ms, seen, program)


def _bootstrap_config() -> None:
    """Read config.ini and prepare project folders. Main process only."""
    global config, mesa_version, mesa_version_display
    global packaged_build_info, packaged_build_timestamp
    global _ws_first_run, _ws_migrated_from

    # Frozen first run = the working dir has no config.ini yet (checked before we
    # seed one in). Recorded here, surfaced to the user once the UI is up.
    os.makedirs(original_working_directory, exist_ok=True)
    _ws_first_run = getattr(sys, "frozen", False) and not os.path.exists(config_file)
    _ws_migrated_from = _migrate_legacy_workspace()
    _seed_working_dir()
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Configuration not found: {config_file}")
    _upgrade_config_from_template()
    # Before read_config: the migration may rewrite group names held in config.ini.
    _migrate_geocode_group_names(original_working_directory)
    config = read_config(config_file)
    mesa_version = config['DEFAULT'].get('mesa_version', 'MESA 5')
    # A packaged build is the version it ships. A data folder kept from an earlier
    # version has that version in its config.ini; see learning.md "The program's
    # version is the program's, not the data folder's".
    program_version = _program_version() if getattr(sys, "frozen", False) else ""
    if program_version and program_version != mesa_version:
        stamped = _stamp_config_version(Path(config_file), program_version)
        log_to_logfile(
            f"Data folder was last written by {mesa_version}; this is {program_version}. "
            f"config.ini {'updated' if stamped else 'could not be updated'}.")
        mesa_version = program_version
        config['DEFAULT']['mesa_version'] = program_version
    mesa_version_display = _format_display_version(mesa_version)
    packaged_build_info = _read_packaged_build_info()
    packaged_build_timestamp = str(packaged_build_info.get("build_timestamp", "") or "").strip()
    check_and_create_folders()
    if getattr(sys, "frozen", False):
        try:
            from mesa_shared import write_workspace_marker
            write_workspace_marker(original_working_directory, _program_version() or mesa_version)
        except Exception:
            pass

    if _ws_migrated_from:
        log_to_logfile(
            f"Workspace: migrated existing data from {_ws_migrated_from} "
            f"into {original_working_directory}")
    elif _ws_first_run:
        log_to_logfile(f"Workspace: initialised a new working folder at {original_working_directory}")


# Kept here rather than in the __main__ block at the foot of the file so the
# globals are ready before the module-level UI code below runs.
if __name__ == "__main__":
    # First: a packaged build's worker processes run this block too, and leave here.
    # See learning.md "A packaged worker runs mesa.py as __main__".
    import multiprocessing as _mp
    _mp.freeze_support()
    _maybe_run_helper()  # macOS: dispatch --run-helper re-exec before UI bootstrap (no-op elsewhere)
    _choose_workspace_at_start()
    _bootstrap_config()


# =====================================================================
# QSS Stylesheet
# =====================================================================
MESA_STYLESHEET = """
/* =============================================================
   MESA Qt stylesheet -- warm green/oker palette
   Inspired by GRASP Desktop earth-tone design system
   ============================================================= */

/* ---- Global ---- */
QMainWindow {
    background-color: #f3ecdf;
}
QWidget#CentralWidget {
    background-color: #f3ecdf;
}
QWidget {
    color: #3f3528;
    font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif;
    font-size: 11px;
}

/* ---- Tab widget ---- */
QTabWidget::pane {
    border: 1px solid #cbb791;
    border-top: none;
    background: #f3ecdf;
}
/* macOS centers QTabBar tabs by default; force left alignment to match Windows. */
QTabWidget::tab-bar {
    alignment: left;
}
QTabBar {
    background: #e6dac2;
}
QTabBar::tab {
    background: #e6dac2;
    color: #5c4a2f;
    padding: 8px 18px;
    margin-right: 2px;
    border: 1px solid #c6b089;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-weight: 500;
    font-size: 11px;
}
QTabBar::tab:selected {
    background: #f8f3e9;
    color: #3f3528;
    font-weight: 600;
}
QTabBar::tab:!selected {
    margin-top: 2px;
}
QTabBar::tab:hover:!selected {
    background: #efe3cc;
    color: #3f3528;
}

/* ---- Group boxes (card style) ---- */
QGroupBox {
    font-weight: 600;
    font-size: 11px;
    background: #faf6ee;
    border: 1px solid #d5c3a4;
    border-radius: 8px;
    margin-top: 12px;
    padding: 18px 16px 14px 16px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 3px 10px;
    color: #715a36;
    font-size: 11px;
}

/* ---- Buttons ---- */
QPushButton {
    background-color: #f2e7d3;
    color: #4d4029;
    border: 1px solid #c7b18c;
    border-radius: 7px;
    padding: 6px 16px;
    font-weight: 500;
    min-width: 100px;
}
QPushButton:hover {
    background-color: #eadbbd;
    border-color: #b99763;
}
QPushButton:pressed {
    background-color: #ddc89f;
}
QPushButton:disabled {
    background-color: #eee5d7;
    color: #a28f71;
    border-color: #d4c6af;
}

/* Role-based button variants */
QPushButton[role="primary"] {
    background-color: #d9bd7d;
    color: #3f3018;
    border: 1px solid #9b7c3d;
    font-weight: 600;
}
QPushButton[role="primary"]:hover {
    background-color: #e1c78d;
    border-color: #8c6d31;
}
QPushButton[role="primary"]:pressed {
    background-color: #cfb06f;
}
QPushButton[role="success"] {
    background-color: #e6ecd8;
    color: #34482a;
    border: 1px solid #9cad83;
}
QPushButton[role="success"]:hover {
    background-color: #edf2e3;
    border-color: #899b72;
}
QPushButton[role="success"]:pressed {
    background-color: #d9e3c7;
}
QPushButton[role="danger"] {
    background-color: #efdfd5;
    color: #5c3825;
    border: 1px solid #c4a08d;
    border-radius: 7px;
}
QPushButton[role="danger"]:hover {
    background-color: #f4e4da;
    border-color: #b58672;
}
QPushButton[role="danger"]:pressed {
    background-color: #e6d2c5;
}
/* Window Exit button, always placed top-right (tab-bar corner or header row). */
QPushButton[role="exit"] {
    background-color: #eadfc8;
    color: #453621;
    border: 1px solid #b79f73;
    border-radius: 7px;
    padding: 6px 16px;
    min-width: 80px;
}
QPushButton[role="exit"]:hover {
    background-color: #e1d1ae;
}
QPushButton[role="exit"]:pressed {
    background-color: #d4c094;
}
/* Role rules come after QPushButton:disabled and would otherwise win, so a
   disabled primary/success/danger button looked clickable. */
QPushButton[role="primary"]:disabled,
QPushButton[role="success"]:disabled,
QPushButton[role="danger"]:disabled,
QPushButton[role="exit"]:disabled {
    background-color: #eee5d7;
    color: #a28f71;
    border-color: #d4c6af;
}

/* ---- Labels ---- */
QLabel {
    background: transparent;
    color: #3f3528;
}
QLabel[role="heading"] {
    font-size: 11pt;
    font-weight: 700;
    color: #3f3528;
}
QLabel[role="description"] {
    color: #6a5533;
    font-size: 10px;
    line-height: 1.4;
}
QLabel[role="muted"] {
    color: #9a8a6e;
    font-size: 9px;
}

/* Status bullet colors */
QLabel[status="success"] { color: #4d7c0f; }
QLabel[status="warning"] { color: #b45309; }
QLabel[status="danger"]  { color: #b02a37; }

/* ---- Text editors ---- */
QPlainTextEdit, QTextEdit {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    padding: 8px;
    font-family: "Cascadia Code", "Consolas", "Fira Code", monospace;
    font-size: 10px;
    selection-background-color: #d7bb7f;
    selection-color: #2f2517;
}
QPlainTextEdit:focus, QTextEdit:focus {
    border-color: #b99763;
}
/* Running text, not code: the editors' monospace font does not suit it. */
QTextBrowser#WhatsNew {
    font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif;
    font-size: 11px;
}

/* ---- Tables ---- */
QTableWidget {
    background: #fffdf8;
    border: 1px solid #d9cab1;
    border-radius: 6px;
    gridline-color: #e2d5bf;
    font-size: 10px;
    alternate-background-color: #f6efdf;
}
QTableWidget::item {
    padding: 4px 8px;
}
QTableWidget::item:hover {
    background-color: #efe1bf;
}
QTableWidget::item:selected {
    background-color: #d7bb7f;
    color: #2f2517;
}
QHeaderView::section {
    background: #e7dbc4;
    color: #54462d;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid #cfbc99;
    padding: 4px 6px;
}

/* ---- Checkboxes ---- */
QCheckBox {
    spacing: 6px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 3px;
}
QCheckBox::indicator:unchecked {
    background: #f5edd8;
    border: 1.5px solid #9a8260;
}
QCheckBox::indicator:unchecked:hover {
    border-color: #715a36;
    background: #efe3cc;
}
QCheckBox::indicator:checked {
    background: #715a36;
    border: 1.5px solid #513912;
}
QCheckBox::indicator:checked:hover {
    background: #8a6d3a;
}
QCheckBox::indicator:disabled {
    background: #e5dcc9;
    border-color: #c4b699;
}

/* ---- Radio buttons ---- */
QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 8px;
}
QRadioButton::indicator:unchecked {
    background: #f5edd8;
    border: 1.5px solid #9a8260;
}
QRadioButton::indicator:unchecked:hover {
    border-color: #715a36;
    background: #efe3cc;
}
QRadioButton::indicator:checked {
    background: #715a36;
    border: 1.5px solid #513912;
}
QRadioButton::indicator:checked:hover {
    background: #8a6d3a;
}

/* ---- Scroll bars (thin, modern) ---- */
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #d0bc97;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #b99763;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #d0bc97;
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background: #b99763;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

/* ---- Progress dialog ---- */
QProgressDialog {
    background: #faf6ee;
}
QProgressBar {
    background: #e7dbc4;
    border: 1px solid #d3c29f;
    border-radius: 5px;
    height: 6px;
    text-align: center;
    color: #4f4129;
}
QProgressBar::chunk {
    background: #b79b67;
    border-radius: 4px;
}

/* ---- Scroll area ---- */
QScrollArea {
    border: none;
    background: transparent;
}

/* ---- Tooltips ---- */
QToolTip {
    background: #3f3528;
    color: #faf6ee;
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 10px;
}

/* ---- Status bar ---- */
QStatusBar {
    background: #eee4d2;
    border-top: 1px solid #cfbc99;
}

/* ---- Footer ---- */
QLabel[role="footer"] {
    color: #9a8a6e;
    font-size: 9px;
}
"""


# =====================================================================
# Custom widgets
# =====================================================================
from PySide6.QtGui import QPainter, QPen, QBrush
from PySide6.QtWidgets import QCheckBox, QProgressBar


class _ActionCard(QFrame):
    """Clickable card with title, description, and right-arrow indicator.

    Replaces the old button+label pair with a modern card that responds
    as a whole surface to hover and click.
    """

    def __init__(self, title: str, description: str, callback, parent=None):
        super().__init__(parent)
        self._callback = callback
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("ActionCard")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)

        # Text column
        text_col = QVBoxLayout()
        text_col.setSpacing(2)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            "font-weight: 600; font-size: 11px; color: #3f3528; background: transparent;"
        )
        text_col.addWidget(title_lbl)

        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet(
            "font-size: 10px; color: #6a5533; background: transparent;"
        )
        text_col.addWidget(desc_lbl)
        text_col.addStretch(1)  # keep title + description top-aligned when the card is stretched taller

        layout.addLayout(text_col, stretch=1)

        # Right-arrow indicator
        arrow = QLabel("\u203A")  # single right-pointing angle quotation mark
        arrow.setStyleSheet(
            "font-size: 16pt; color: #b99763; background: transparent;"
        )
        arrow.setAlignment(Qt.AlignCenter)
        arrow.setFixedWidth(20)
        layout.addWidget(arrow, 0, Qt.AlignTop)

        self.setStyleSheet("""
            #ActionCard {
                background: #fffdf8;
                border: 1px solid #e2d5bf;
                border-radius: 8px;
            }
            #ActionCard:hover {
                background: #f6efdf;
                border-color: #c6b089;
            }
        """)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._callback:
            self._callback()
        super().mousePressEvent(event)


class _BannerWidget(QFrame):
    """Full-width banner that paints the image edge-to-edge with rounded
    corners, overlaying title and version text.  Falls back to a plain
    gradient strip when no image is available."""

    _RADIUS = 10

    def __init__(self, pixmap: QPixmap | None = None, parent=None):
        super().__init__(parent)
        self._source = pixmap
        h = max(72, pixmap.height()) if pixmap and not pixmap.isNull() else 72
        self.setFixedHeight(max(48, h // 2))  # halved to free vertical space
        self.setStyleSheet("background: transparent;")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        r = self.rect()
        radius = self._RADIUS

        from PySide6.QtGui import QLinearGradient, QPainterPath
        # Clip to rounded rect
        path = QPainterPath()
        path.addRoundedRect(float(r.x()), float(r.y()),
                            float(r.width()), float(r.height()),
                            radius, radius)
        p.setClipPath(path)

        if self._source and not self._source.isNull():
            # Scale image to fill the full widget width
            scaled = self._source.scaled(
                r.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            p.drawPixmap(0, 0, scaled)
            # Semi-transparent overlay so text reads well
            p.fillRect(r, QColor(243, 236, 223, 140))
        else:
            # Gradient fallback
            grad = QLinearGradient(0, 0, r.width(), 0)
            grad.setColorAt(0.0, QColor("#e6dac2"))
            grad.setColorAt(1.0, QColor("#f3ecdf"))
            p.fillRect(r, grad)

        # Title left
        p.setPen(QColor("#3f3528"))
        p.setFont(QFont("Segoe UI", 16, QFont.Bold))
        fm = p.fontMetrics()
        text_y = (r.height() - fm.height()) // 2 + fm.ascent()
        p.drawText(20, text_y, "MESA tool")

        # Version right. Single line: "<version> Build <timestamp>" when
        # packaged with a build stamp, else just "<version>".
        version_text = mesa_version_display or "unknown"
        if packaged_build_timestamp:
            display = f"{version_text} Build {packaged_build_timestamp}"
        else:
            display = version_text
        p.setPen(QColor("#6a5533"))
        p.setFont(QFont("Segoe UI", 8))
        fm2 = p.fontMetrics()
        vw = fm2.horizontalAdvance(display)
        ver_x = r.width() - vw - 20
        ver_y = (r.height() - fm2.height()) // 2 + fm2.ascent()
        p.drawText(ver_x, ver_y, display)

        p.end()


class _InfoCircleLabel(QLabel):
    """Small painted circle with 'i' that opens a URL on click."""

    def __init__(self, url: str, parent=None):
        super().__init__(parent)
        self._url = url
        self.setFixedSize(20, 20)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Open in browser")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#9b7c3d"), 1.5))
        p.setBrush(QBrush(QColor("#faf6ee")))
        p.drawEllipse(2, 2, 15, 15)
        p.setPen(QColor("#715a36"))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(self.rect(), Qt.AlignCenter, "i")
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._url:
            webbrowser.open(self._url)


# =====================================================================
# GeoNode publish window (popup launched from Manage data tab)
# =====================================================================
class GeoNodePublishWindow(QMainWindow):
    """Standalone window for publishing MESA layers to a GeoNode server.

    Used to be a top-level tab in MesaMainWindow. Extracted to a popup so
    GeoNode publishing — a relatively rare operator action — doesn't sit
    at the same visual weight as the main workflow tabs. The widget tree
    and worker thread / log queue plumbing are unchanged; only the
    container changed from a QWidget tab to a top-level QMainWindow.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        _ensure_code_dir_on_syspath()
        import queue as _queue
        self._geonode_log_queue: _queue.Queue = _queue.Queue()
        self._geonode_cancel_event = __import__("threading").Event()
        self._geonode_layer_checkboxes: dict = {}   # id → QCheckBox
        self._geonode_dataset_title_edits: dict = {}   # id → QLineEdit
        self._geonode_map_title_edits: dict = {}       # id → QLineEdit (layers with a map)
        self._geonode_dash_title_edits: dict = {}      # id → QLineEdit (layers with a dashboard)
        saved_ds_titles, saved_map_titles, saved_dash_titles = self._geonode_load_titles()
        self._geonode_confirm_event = __import__("threading").Event()
        self._geonode_confirm_result: str = "skip"  # "replace" or "skip"

        self.setWindowTitle("Publish to GeoNode")
        self.resize(1000, 640)
        self.setMinimumSize(700, 500)
        try:
            ico = Path(original_working_directory) / "system_resources" / "mesa.ico"
            if ico.exists():
                self.setWindowIcon(QIcon(str(ico)))
        except Exception:
            pass

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # Connection (shared by both tabs) is inserted above the tabs further down.
        self._geonode_tabs = QTabWidget()
        outer.addWidget(self._geonode_tabs, stretch=1)

        # ── Publish tab: two-column body ─────────────────────────────────
        publish_page = QWidget()
        body = QHBoxLayout(publish_page)
        body.setContentsMargins(8, 8, 8, 8)
        body.setSpacing(12)
        self._geonode_tabs.addTab(publish_page, "Publish")

        # ── LEFT: layer list ─────────────────────────────────────────────
        layers_group = QGroupBox("Layers to publish")
        layers_group.setFixedWidth(380)
        layers_outer = QVBoxLayout(layers_group)
        layers_outer.setContentsMargins(8, 8, 8, 8)
        layers_outer.setSpacing(0)

        # Scrollable inner widget
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        inner_widget = QWidget()
        inner_vbox = QVBoxLayout(inner_widget)
        inner_vbox.setContentsMargins(0, 0, 4, 0)
        inner_vbox.setSpacing(0)

        # Load layer catalogue
        try:
            from geonode_export import layer_info as _layer_info  # type: ignore[import]
            gpq_dir = _detect_geoparquet_dir()
            info = _layer_info(gpq_dir)
            sens_layers = info["sensitivity"]
            seg_layers = info.get("segmentation", [])
            supp_layers = info["supporting"]
        except Exception:
            import geonode_export as _ge  # type: ignore[import]
            sens_layers, seg_layers = [], []
            supp_layers = [{**l, "available": False, "row_count": None}
                           for l in _ge.SUPPORTING_LAYERS]

        # Store all layer defs for use in export
        self._geonode_all_layers = sens_layers + seg_layers + supp_layers

        def _add_section_header(text: str):
            lbl = QLabel(text)
            lbl.setStyleSheet(
                "color: #6a5533; font-size: 9px; font-weight: bold;"
                "padding: 4px 0px 2px 0px;"
            )
            inner_vbox.addWidget(lbl)

        def _add_layer_row(layer: dict):
            available = layer.get("available", False)
            row_count = layer.get("row_count")

            row_widget = QWidget()
            row_layout = QVBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 2, 0, 2)
            row_layout.setSpacing(1)

            cb = QCheckBox(layer["label"])
            cb.setChecked(layer["default_checked"] and available)
            cb.setEnabled(available)
            cb.setToolTip(layer["hint"])
            if not available:
                cb.setStyleSheet("color: #aaa;")
            row_layout.addWidget(cb)
            self._geonode_layer_checkboxes[layer["id"]] = cb

            detail_parts = []
            if row_count is not None:
                detail_parts.append(f"{row_count:,} features")
            elif not available:
                detail_parts.append("not yet generated")
            if layer.get("size_note"):
                detail_parts.append(layer["size_note"])
            if layer.get("detail"):
                detail_parts.append(layer["detail"])
            if layer.get("dashboard"):
                detail_parts.append("dashboard")
            if detail_parts:
                detail = QLabel("    " + "  ·  ".join(detail_parts))
                detail.setStyleSheet(
                    "color: #888; font-size: 9px;" if available
                    else "color: #bbb; font-size: 9px;"
                )
                row_layout.addWidget(detail)

            if available:
                import geonode_export as _ge  # type: ignore[import]
                title_grid = QGridLayout()
                title_grid.setContentsMargins(20, 2, 0, 4)
                title_grid.setHorizontalSpacing(6)
                title_grid.setVerticalSpacing(3)
                title_grid.setColumnStretch(1, 1)

                def _title_row(r: int, caption: str, text: str, tip: str) -> QLineEdit:
                    lbl = QLabel(caption)
                    lbl.setStyleSheet("color: #6a5533; font-size: 9px;")
                    edit = QLineEdit(text)
                    edit.setToolTip(tip)
                    edit.setEnabled(cb.isChecked())
                    cb.toggled.connect(edit.setEnabled)
                    title_grid.addWidget(lbl, r, 0)
                    title_grid.addWidget(edit, r, 1)
                    return edit

                lid = layer["id"]
                self._geonode_dataset_title_edits[lid] = _title_row(
                    0, "Dataset title",
                    saved_ds_titles.get(lid, layer["layer_name"]),
                    f"Title shown on GeoNode. The technical name stays "
                    f"'{layer['layer_name']}'.")
                if layer.get("map"):
                    self._geonode_map_title_edits[lid] = _title_row(
                        1, "Map title",
                        saved_map_titles.get(lid, _ge.default_map_title(layer)),
                        "Title of the GeoNode map for this layer. Re-publishing "
                        "replaces an earlier MESA map with the same title.")
                if layer.get("dashboard"):
                    self._geonode_dash_title_edits[lid] = _title_row(
                        2, "Dashboard title",
                        saved_dash_titles.get(lid, _ge.default_dashboard_title(layer)),
                        "Title of the GeoNode dashboard for this layer. Re-publishing "
                        "replaces an earlier MESA dashboard with the same title.")
                row_layout.addLayout(title_grid)

            inner_vbox.addWidget(row_widget)

        # Section 1: sensitivity (one per geocode group)
        if sens_layers:
            _add_section_header("Geocode groups (one map each)")
            for layer in sens_layers:
                _add_layer_row(layer)
        else:
            _add_section_header("Geocode layers")
            placeholder = QLabel("    Run processing first to generate tbl_flat.")
            placeholder.setStyleSheet("color: #aaa; font-size: 9px;")
            inner_vbox.addWidget(placeholder)

        def _add_separator():
            sep = QFrame()
            sep.setFrameShape(QFrame.HLine)
            sep.setStyleSheet("color: #d4c8a8; margin: 6px 0px 2px 0px;")
            inner_vbox.addWidget(sep)

        # Section 2: segmentation (one per segmented geocode level)
        if seg_layers:
            _add_separator()
            _add_section_header("Segmentation (one map each)")
            for layer in seg_layers:
                _add_layer_row(layer)

        _add_separator()

        # Section 3: supporting layers
        _add_section_header("Supporting data")
        for layer in supp_layers:
            _add_layer_row(layer)

        inner_vbox.addStretch()
        scroll.setWidget(inner_widget)
        layers_outer.addWidget(scroll)

        uncheck_row = QHBoxLayout()
        uncheck_row.setContentsMargins(0, 6, 0, 0)
        uncheck_btn = QPushButton("Uncheck all")
        uncheck_btn.clicked.connect(
            lambda: [cb.setChecked(False) for cb in self._geonode_layer_checkboxes.values()])
        uncheck_row.addWidget(uncheck_btn)
        uncheck_row.addStretch()
        layers_outer.addLayout(uncheck_row)
        body.addWidget(layers_group)

        # ── RIGHT: connection + actions + log ────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, stretch=1)

        # Connection group
        conn_group = QGroupBox("GeoNode server")
        conn_layout = QGridLayout(conn_group)
        conn_layout.setSpacing(8)
        conn_layout.setColumnMinimumWidth(0, 80)
        conn_layout.setColumnStretch(1, 1)

        conn_layout.addWidget(QLabel("Server URL"), 0, 0)
        self._geonode_url = QLineEdit()
        self._geonode_url.setPlaceholderText("http://your-geonode-server/")
        conn_layout.addWidget(self._geonode_url, 0, 1)

        conn_layout.addWidget(QLabel("Username"), 1, 0)
        self._geonode_username = QLineEdit()
        self._geonode_username.setPlaceholderText("admin")
        conn_layout.addWidget(self._geonode_username, 1, 1)

        conn_layout.addWidget(QLabel("Password"), 2, 0)
        self._geonode_password = QLineEdit()
        self._geonode_password.setEchoMode(QLineEdit.Password)
        self._geonode_password.setPlaceholderText("password")
        conn_layout.addWidget(self._geonode_password, 2, 1)

        conn_btn_row = QHBoxLayout()
        test_btn = QPushButton("Test connection")
        test_btn.setFixedWidth(140)
        test_btn.clicked.connect(self._geonode_test_connection)
        conn_btn_row.addWidget(test_btn)
        self._geonode_conn_status = QLabel("Not tested")
        self._geonode_conn_status.setProperty("role", "muted")
        conn_btn_row.addWidget(self._geonode_conn_status)
        conn_btn_row.addStretch()
        conn_layout.addLayout(conn_btn_row, 3, 0, 1, 2)
        outer.insertWidget(0, conn_group)

        # Publish / cancel / exit buttons
        pub_row = QHBoxLayout()
        pub_row.setSpacing(8)
        self._geonode_export_btn = QPushButton("Publish selected layers")
        self._geonode_export_btn.setProperty("role", "primary")
        self._geonode_export_btn.setFixedWidth(190)
        self._geonode_export_btn.clicked.connect(self._geonode_start_export)
        pub_row.addWidget(self._geonode_export_btn)
        self._geonode_cancel_btn = QPushButton("Cancel")
        self._geonode_cancel_btn.setFixedWidth(80)
        self._geonode_cancel_btn.setEnabled(False)
        self._geonode_cancel_btn.clicked.connect(self._geonode_cancel)
        pub_row.addWidget(self._geonode_cancel_btn)
        pub_row.addStretch()
        right.addLayout(pub_row)

        # Exit sits top-right, above the connection group.
        exit_row = QHBoxLayout()
        exit_row.addStretch()
        exit_btn = QPushButton("Exit")
        exit_btn.setProperty("role", "exit")
        exit_btn.clicked.connect(self.close)
        exit_row.addWidget(exit_btn)
        outer.insertLayout(0, exit_row)

        # Map option
        # Short labels: a tick box does not wrap, and the long ones were cut off at the
        # edge of the window. The detail is in the tooltip.
        self._geonode_create_map_cb = QCheckBox("Create a map per geocode group and segmentation level")
        self._geonode_create_map_cb.setToolTip("A GeoNode map with one switchable layer per MESA style.")
        self._geonode_create_map_cb.setChecked(True)
        right.addWidget(self._geonode_create_map_cb)
        self._geonode_create_dash_cb = QCheckBox("Create a dashboard per geocode group and segmentation level")
        self._geonode_create_dash_cb.setToolTip("A GeoNode dashboard with area charts, counters and a map.")
        self._geonode_create_dash_cb.setChecked(True)
        right.addWidget(self._geonode_create_dash_cb)

        # Log
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(8, 8, 8, 8)
        self._geonode_log = QPlainTextEdit()
        self._geonode_log.setReadOnly(True)
        self._geonode_log.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 10px;"
        )
        log_layout.addWidget(self._geonode_log)
        right.addWidget(log_group, stretch=1)

        self._geonode_build_manage_tab()

        # Load saved connection settings
        self._geonode_load_settings()

        # Timer to drain the log queue
        self._geonode_log_timer = QTimer(self)
        self._geonode_log_timer.timeout.connect(self._geonode_drain_log)
        self._geonode_log_timer.start(200)

    # ── Manage server tab ────────────────────────────────────────────────
    _MANAGE_COLS = ["", "Type", "Title", "Name", "Owner", "Updated", "MESA", "ID"]

    def _geonode_build_manage_tab(self):
        import queue as _queue
        self._geonode_manage_queue: _queue.Queue = _queue.Queue()
        self._geonode_manage_loaded = False
        self._geonode_manage_busy = False

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        self._geonode_tabs.addTab(page, "Manage server")

        top = QHBoxLayout()
        self._geonode_refresh_btn = QPushButton("Refresh list")
        self._geonode_refresh_btn.setFixedWidth(120)
        self._geonode_refresh_btn.clicked.connect(self._geonode_manage_refresh)
        top.addWidget(self._geonode_refresh_btn)
        top.addWidget(QLabel("Show"))
        self._geonode_kind_combo = QComboBox()
        self._geonode_kind_combo.addItems(["All", "Datasets", "Maps", "Dashboards"])
        self._geonode_kind_combo.currentIndexChanged.connect(self._geonode_manage_apply_filter)
        top.addWidget(self._geonode_kind_combo)
        self._geonode_filter_edit = QLineEdit()
        self._geonode_filter_edit.setPlaceholderText("Filter on title, name or owner")
        self._geonode_filter_edit.textChanged.connect(self._geonode_manage_apply_filter)
        top.addWidget(self._geonode_filter_edit, stretch=1)
        lay.addLayout(top)

        self._geonode_res_table = QTableWidget(0, len(self._MANAGE_COLS))
        self._geonode_res_table.setHorizontalHeaderLabels(self._MANAGE_COLS)
        self._geonode_res_table.horizontalHeaderItem(6).setToolTip(
            "Published by MESA: dataset name starts with mesa_, or map/dashboard created by MESA.")
        hdr = self._geonode_res_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self._geonode_res_table.verticalHeader().setVisible(False)
        self._geonode_res_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._geonode_res_table.setSelectionMode(QTableWidget.NoSelection)
        self._geonode_res_table.setSortingEnabled(True)
        self._geonode_res_table.itemChanged.connect(lambda _i: self._geonode_manage_update_count())
        lay.addWidget(self._geonode_res_table, stretch=3)

        sel_row = QHBoxLayout()
        for text, fn in (("Select all shown", lambda: self._geonode_manage_check("all")),
                         ("Select MESA-published", lambda: self._geonode_manage_check("mesa")),
                         ("Select none", lambda: self._geonode_manage_check("none"))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            sel_row.addWidget(b)
        sel_row.addStretch()
        self._geonode_manage_count = QLabel("")
        self._geonode_manage_count.setProperty("role", "muted")
        sel_row.addWidget(self._geonode_manage_count)
        self._geonode_delete_btn = QPushButton("Delete selected")
        self._geonode_delete_btn.setProperty("role", "danger")
        self._geonode_delete_btn.setEnabled(False)
        self._geonode_delete_btn.clicked.connect(self._geonode_manage_delete)
        sel_row.addWidget(self._geonode_delete_btn)
        lay.addLayout(sel_row)

        self._geonode_manage_log = QPlainTextEdit()
        self._geonode_manage_log.setReadOnly(True)
        self._geonode_manage_log.setStyleSheet("font-family: Consolas, monospace; font-size: 10px;")
        lay.addWidget(self._geonode_manage_log, stretch=1)

        self._geonode_tabs.currentChanged.connect(self._geonode_tab_changed)

    def _geonode_credentials(self):
        url = self._geonode_url.text().strip()
        username = self._geonode_username.text().strip()
        password = self._geonode_password.text()
        return (url, username, password) if url and username and password else None

    def _geonode_tab_changed(self, index: int):
        if index == 1 and not self._geonode_manage_loaded and self._geonode_credentials():
            self._geonode_manage_refresh()

    def _geonode_manage_set_busy(self, busy: bool):
        self._geonode_manage_busy = busy
        self._geonode_refresh_btn.setEnabled(not busy)
        self._geonode_manage_update_count()

    def _geonode_manage_refresh(self):
        creds = self._geonode_credentials()
        if not creds:
            self._geonode_manage_log.appendPlainText("Fill in URL, username and password first.")
            return
        if self._geonode_manage_busy:
            return
        self._geonode_manage_set_busy(True)
        self._geonode_manage_log.appendPlainText("Reading datasets and maps from the server ...")

        def _run():
            from geonode_export import list_resources as _list  # type: ignore[import]
            try:
                res = [r for k in ("datasets", "maps", "dashboards") for r in _list(*creds, k)]
                self._geonode_manage_queue.put(("list", res, None))
            except Exception as exc:
                self._geonode_manage_queue.put(("list", None, str(exc)))

        threading.Thread(target=_run, daemon=True).start()

    def _geonode_manage_fill(self, resources: list):
        t = self._geonode_res_table
        t.blockSignals(True)
        t.setSortingEnabled(False)
        t.setRowCount(0)
        for res in resources:
            r = t.rowCount()
            t.insertRow(r)
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Unchecked)
            chk.setData(Qt.UserRole, res)
            t.setItem(r, 0, chk)
            for c, val in enumerate((res["kind"], res["title"], res["name"], res["owner"],
                                     res["updated"], "yes" if res["mesa"] else ""), start=1):
                t.setItem(r, c, QTableWidgetItem(str(val)))
            pk_item = QTableWidgetItem()
            pk_item.setData(Qt.DisplayRole, int(res["pk"]) if res["pk"] is not None else 0)
            t.setItem(r, 7, pk_item)
        t.setSortingEnabled(True)
        t.blockSignals(False)
        self._geonode_manage_apply_filter()

    def _geonode_manage_apply_filter(self, *_):
        kind = {1: "dataset", 2: "map", 3: "dashboard"}.get(self._geonode_kind_combo.currentIndex())
        needle = self._geonode_filter_edit.text().strip().lower()
        t = self._geonode_res_table
        for r in range(t.rowCount()):
            res = t.item(r, 0).data(Qt.UserRole)
            hay = f"{res['title']} {res['name']} {res['owner']}".lower()
            t.setRowHidden(r, (kind is not None and res["kind"] != kind) or (needle not in hay))
        self._geonode_manage_update_count()

    def _geonode_manage_check(self, how: str):
        t = self._geonode_res_table
        t.blockSignals(True)
        for r in range(t.rowCount()):
            item = t.item(r, 0)
            if how == "none":
                on = False
            elif t.isRowHidden(r):
                continue
            else:
                on = how == "all" or item.data(Qt.UserRole)["mesa"]
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
        t.blockSignals(False)
        self._geonode_manage_update_count()

    def _geonode_manage_checked(self) -> list:
        # Hidden rows are never deleted, so a filter can't hide what is about to go.
        t = self._geonode_res_table
        return [t.item(r, 0).data(Qt.UserRole) for r in range(t.rowCount())
                if not t.isRowHidden(r) and t.item(r, 0).checkState() == Qt.Checked]

    def _geonode_manage_update_count(self):
        n = len(self._geonode_manage_checked())
        self._geonode_manage_count.setText(f"{n} selected" if n else "")
        self._geonode_delete_btn.setEnabled(n > 0 and not self._geonode_manage_busy)

    def _geonode_manage_delete(self):
        creds = self._geonode_credentials()
        chosen = self._geonode_manage_checked()
        if not creds or not chosen:
            return
        n_ds = sum(1 for c in chosen if c["kind"] == "dataset")
        n_map = sum(1 for c in chosen if c["kind"] == "map")
        n_dash = len(chosen) - n_ds - n_map
        preview = "\n".join(f"  {c['kind']}: {c['title']}" for c in chosen[:12])
        if len(chosen) > 12:
            preview += f"\n  … and {len(chosen) - 12} more"
        warn = ("\n\nMaps and dashboards that use a deleted dataset will lose it." if n_ds else "")
        ans = QMessageBox.warning(
            self, "Delete from GeoNode",
            f"Permanently delete {n_ds} dataset(s), {n_map} map(s) and {n_dash} "
            f"dashboard(s) from "
            f"{creds[0]}?\n\n{preview}{warn}\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._geonode_manage_set_busy(True)
        # Maps and dashboards first, so none is left pointing at a dataset already gone.
        ordered = sorted(chosen, key=lambda c: c["kind"] == "dataset")

        def _run():
            from geonode_export import delete_resource as _delete  # type: ignore[import]
            ok_n = 0
            for c in ordered:
                ok, msg = _delete(*creds, c["pk"])
                ok_n += ok
                self._geonode_manage_queue.put(
                    ("log", f"{'Deleted' if ok else 'FAILED'} {c['kind']} '{c['title']}' "
                            f"(id {c['pk']}): {msg}"))
            self._geonode_manage_queue.put(
                ("log", f"Done. {ok_n} of {len(ordered)} deleted."))
            self._geonode_manage_queue.put(("deleted",))

        threading.Thread(target=_run, daemon=True).start()

    def _geonode_drain_manage(self):
        import queue as _queue
        try:
            while True:
                msg = self._geonode_manage_queue.get_nowait()
                if msg[0] == "log":
                    self._geonode_manage_log.appendPlainText(msg[1])
                elif msg[0] == "list":
                    _, res, err = msg
                    self._geonode_manage_set_busy(False)
                    if err:
                        self._geonode_manage_log.appendPlainText(f"Could not read the list: {err}")
                    else:
                        self._geonode_manage_loaded = True
                        counts = {k: sum(1 for r in res if r["kind"] == k)
                                  for k in ("dataset", "map", "dashboard")}
                        self._geonode_manage_log.appendPlainText(
                            f"{counts['dataset']} dataset(s), {counts['map']} map(s) and "
                            f"{counts['dashboard']} dashboard(s) on the server.")
                        self._geonode_manage_fill(res)
                elif msg[0] == "deleted":
                    self._geonode_manage_set_busy(False)
                    self._geonode_manage_refresh()
        except _queue.Empty:
            pass

    def _geonode_settings_path(self) -> str:
        secrets_dir = os.path.join(original_working_directory, "secrets")
        os.makedirs(secrets_dir, exist_ok=True)
        return os.path.join(secrets_dir, "geonode.ini")

    def _geonode_settings_cfg(self):
        # Layer ids contain ':' and titles may contain '%', so only '=' delimits
        # and interpolation is off; optionxform keeps the ids' case.
        import configparser as _cp
        cfg = _cp.ConfigParser(interpolation=None, delimiters=("=",))
        cfg.optionxform = str
        try:
            cfg.read(self._geonode_settings_path(), encoding="utf-8")
        except Exception:
            pass
        return cfg

    _TITLE_SECTIONS = ("dataset_titles", "map_titles", "dashboard_titles")

    def _geonode_load_titles(self) -> tuple[dict, dict, dict]:
        try:
            cfg = self._geonode_settings_cfg()
            return tuple(dict(cfg[s]) if cfg.has_section(s) else {} for s in self._TITLE_SECTIONS)
        except Exception:
            return {}, {}, {}

    def _geonode_titles(self) -> tuple[dict, dict, dict]:
        """Current dataset, map and dashboard titles from the dialog, keyed by layer id."""
        return tuple({lid: e.text().strip() for lid, e in edits.items()}
                     for edits in (self._geonode_dataset_title_edits,
                                   self._geonode_map_title_edits,
                                   self._geonode_dash_title_edits))

    def _geonode_load_settings(self):
        try:
            cfg = self._geonode_settings_cfg()
            url = cfg.get("connection", "url", fallback="")
            username = cfg.get("connection", "username", fallback="")
            if url:
                self._geonode_url.setText(url)
            if username:
                self._geonode_username.setText(username)
        except Exception:
            pass

    def _geonode_save_settings(self):
        try:
            cfg = self._geonode_settings_cfg()
            cfg["connection"] = {
                "url": self._geonode_url.text().strip(),
                "username": self._geonode_username.text().strip(),
            }
            # Keep titles of layers not shown this time (e.g. a group not yet processed).
            for section, titles in zip(self._TITLE_SECTIONS, self._geonode_titles()):
                merged = dict(cfg[section]) if cfg.has_section(section) else {}
                for k, v in titles.items():
                    if v:
                        merged[k] = v
                    else:
                        merged.pop(k, None)   # blank = back to the default title
                cfg[section] = merged
            with open(self._geonode_settings_path(), "w", encoding="utf-8") as f:
                cfg.write(f)
        except Exception:
            pass

    def _geonode_test_connection(self):
        from geonode_export import test_connection as _test_conn  # type: ignore[import]
        url = self._geonode_url.text().strip()
        username = self._geonode_username.text().strip()
        password = self._geonode_password.text()
        if not url or not username or not password:
            self._geonode_conn_status.setText("Fill in URL, username, and password first.")
            return
        self._geonode_conn_status.setText("Testing …")
        QApplication.processEvents()
        ok, msg = _test_conn(url, username, password)
        self._geonode_conn_status.setText(msg)
        if ok:
            self._geonode_conn_status.setStyleSheet("color: #2a7a2a;")
            self._geonode_save_settings()
        else:
            self._geonode_conn_status.setStyleSheet("color: #b00;")

    def _geonode_start_export(self):
        from geonode_export import export_layers as _export_layers  # type: ignore[import]

        url = self._geonode_url.text().strip()
        username = self._geonode_username.text().strip()
        password = self._geonode_password.text()

        if not url or not username or not password:
            QMessageBox.warning(self, "Missing credentials",
                                "Please fill in the server URL, username, and password.")
            return

        selected = [
            lid for lid, cb in self._geonode_layer_checkboxes.items()
            if cb.isChecked()
        ]
        if not selected:
            QMessageBox.warning(self, "No layers selected",
                                "Select at least one layer to publish.")
            return

        import geonode_export as _ge  # type: ignore[import]
        ds_titles, map_titles, dash_titles = self._geonode_titles()
        create_map = self._geonode_create_map_cb.isChecked()
        create_dash = self._geonode_create_dash_cb.isChecked()
        # Publishing a map or dashboard replaces earlier MESA ones with the same
        # title, so two layers sharing a title would leave only the last one.
        layers_by_id = {l["id"]: l for l in getattr(self, "_geonode_all_layers", [])}
        for enabled, kind, titles, edits, default in (
                (create_map, "map", map_titles, self._geonode_map_title_edits,
                 _ge.default_map_title),
                (create_dash, "dashboard", dash_titles, self._geonode_dash_title_edits,
                 _ge.default_dashboard_title)):
            if not enabled:
                continue
            seen: dict = {}
            for lid in selected:
                if lid not in edits:
                    continue
                t = titles.get(lid) or default(layers_by_id[lid])
                if t in seen:
                    QMessageBox.warning(
                        self, f"Duplicate {kind} title",
                        f"'{seen[t]}' and '{layers_by_id[lid]['label']}' both have the {kind} "
                        f"title '{t}'. Give each its own {kind} title.")
                    return
                seen[t] = layers_by_id[lid]["label"]

        self._geonode_log.clear()
        self._geonode_cancel_event.clear()
        self._geonode_export_btn.setEnabled(False)
        self._geonode_cancel_btn.setEnabled(True)
        self._geonode_save_settings()

        gpq_dir = _detect_geoparquet_dir()
        config_path = os.path.join(original_working_directory, "config.ini")
        styles_dir = os.path.join(original_working_directory, "output", "geonode_styles")

        def _run():
            def _log(msg: str):
                self._geonode_log_queue.put(msg)

            def _confirm_cb(layer_name: str, existing_pk: int) -> bool:
                """Ask the main thread whether to replace an existing layer."""
                self._geonode_confirm_event.clear()
                self._geonode_confirm_result = "skip"
                self._geonode_log_queue.put(
                    f"__CONFIRM__:{layer_name}:{existing_pk}"
                )
                self._geonode_confirm_event.wait(timeout=120)
                return self._geonode_confirm_result == "replace"

            try:
                _log(f"Starting export to {url}")
                _log(f"Layers: {', '.join(selected)}\n")
                results = _export_layers(
                    url, username, password, selected, gpq_dir,
                    _log, self._geonode_cancel_event,
                    config_path=config_path,
                    styles_output_dir=styles_dir,
                    all_layers=getattr(self, "_geonode_all_layers", None),
                    confirm_cb=_confirm_cb,
                    create_map=create_map,
                    dataset_titles=ds_titles,
                    map_titles=map_titles,
                    create_dashboard=create_dash,
                    dashboard_titles=dash_titles,
                )
                success_count = sum(1 for r in results if r["success"])
                fail_count = len(results) - success_count
                _log(f"\n------------------------------")
                _log(f"Done. {success_count} layer(s) published, {fail_count} failed.")
            except Exception as _exc:
                import traceback as _tb
                _log(f"\nUnhandled error in export thread:")
                _log(_tb.format_exc())
            finally:
                self._geonode_log_queue.put("__DONE__")

        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def _geonode_cancel(self):
        self._geonode_cancel_event.set()
        self._geonode_cancel_btn.setEnabled(False)
        self._geonode_log.appendPlainText("Cancelling …")

    def _geonode_drain_log(self):
        import queue as _queue
        self._geonode_drain_manage()
        try:
            while True:
                msg = self._geonode_log_queue.get_nowait()
                if msg == "__DONE__":
                    self._geonode_export_btn.setEnabled(True)
                    self._geonode_cancel_btn.setEnabled(False)
                elif msg.startswith("__CONFIRM__:"):
                    # Format: __CONFIRM__:<layer_name>:<pk>
                    try:
                        parts = msg.split(":", 2)
                        layer_name = parts[1] if len(parts) > 1 else "?"
                        existing_pk = parts[2] if len(parts) > 2 else "?"
                        ans = QMessageBox.question(
                            self,
                            "Layer already exists",
                            f"'{layer_name}' already exists on GeoNode (pk={existing_pk}).\n\n"
                            "Replace it (delete and re-upload) or skip?",
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                            QMessageBox.StandardButton.No,
                        )
                        if ans == QMessageBox.StandardButton.Yes:
                            self._geonode_confirm_result = "replace"
                            self._geonode_log.appendPlainText(
                                f"  Replacing existing '{layer_name}' ..."
                            )
                        else:
                            self._geonode_confirm_result = "skip"
                            self._geonode_log.appendPlainText(
                                f"  Skipping '{layer_name}' (already exists)."
                            )
                    except Exception:
                        self._geonode_confirm_result = "skip"
                    finally:
                        self._geonode_confirm_event.set()
                elif msg.startswith("__MAP__:"):
                    map_url = msg[len("__MAP__:"):]
                    self._geonode_log.appendPlainText(f"  Map URL: {map_url}")
                elif msg.startswith("__DASHBOARD__:"):
                    self._geonode_log.appendPlainText(
                        f"  Dashboard URL: {msg[len('__DASHBOARD__:'):]}")
                else:
                    self._geonode_log.appendPlainText(msg)
        except _queue.Empty:
            pass


# =====================================================================
# Tune-processing window (popup launched from Config tab)
# =====================================================================
class TuneProcessingWindow(QMainWindow):
    """Standalone window for previewing and committing CPU/RAM-derived
    processing tuning values into config.ini.

    Used to be a top-level "Tune processing" tab. Extracted to a popup
    launched from a button on the Config tab, so casual users do not
    stumble into mutating worker counts and memory budgets without intent.
    The widget tree, the tuning evaluation/commit/restore logic, and all
    self._tune_* attributes are unchanged — only the container moved
    from a tab QWidget to a top-level QMainWindow.
    """

    def _refresh_main_config_tab(self, updates: dict) -> None:
        # The Config tab lives on the main window; without this it kept showing the
        # old values and a later "Save all" wrote them back over the tuning.
        main = self.parent()
        if main is not None and hasattr(main, "_config_apply_external"):
            main._config_apply_external(updates)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tune processing")
        self.resize(900, 640)
        self.setMinimumSize(700, 500)
        try:
            ico = Path(original_working_directory) / "system_resources" / "mesa.ico"
            if ico.exists():
                self.setWindowIcon(QIcon(str(ico)))
        except Exception:
            pass
        self._build_ui()
        # Populate "Current vs advised" on open so the window is never blank;
        # Evaluate is read-only (nothing is written until Commit).
        try:
            self._evaluate_processing_tuning()
        except Exception:
            pass

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Top: intro + buttons side by side
        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        intro_col = QVBoxLayout()
        intro_col.setSpacing(4)
        intro = QLabel(
            "Automatically tune processing settings based on this computer's CPU and RAM.\n"
            "This updates selected keys in [DEFAULT] in config.ini."
        )
        intro.setWordWrap(True)
        intro_col.addWidget(intro)

        self._tune_status_label = QLabel(
            "Ready. Press Evaluate to compare current and advised settings."
        )
        self._tune_status_label.setProperty("role", "muted")
        self._tune_status_label.setWordWrap(True)
        intro_col.addWidget(self._tune_status_label)
        intro_col.addStretch()
        top_row.addLayout(intro_col, stretch=1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)

        eval_btn = QPushButton("Evaluate")
        eval_btn.setProperty("role", "primary")
        eval_btn.setFixedWidth(180)
        eval_btn.clicked.connect(self._evaluate_processing_tuning)
        btn_col.addWidget(eval_btn)

        self._commit_tune_btn = QPushButton("Commit changes")
        self._commit_tune_btn.setProperty("role", "success")
        self._commit_tune_btn.setFixedWidth(180)
        self._commit_tune_btn.setEnabled(False)
        self._commit_tune_btn.clicked.connect(self._commit_processing_tuning)
        btn_col.addWidget(self._commit_tune_btn)

        restore_btn = QPushButton("Restore previous tuning")
        restore_btn.setFixedWidth(180)
        restore_btn.clicked.connect(self._restore_previous_tuning)
        btn_col.addWidget(restore_btn)

        btn_col.addStretch()
        top_row.addLayout(btn_col)

        exit_btn = QPushButton("Exit")
        exit_btn.setProperty("role", "exit")
        exit_btn.clicked.connect(self.close)
        top_row.addWidget(exit_btn, alignment=Qt.AlignTop)
        layout.addLayout(top_row)

        # Comparison table
        compare_group = QGroupBox("Current vs advised settings")
        compare_layout = QVBoxLayout(compare_group)
        compare_layout.setContentsMargins(10, 16, 10, 10)

        hdr_row = QHBoxLayout()
        hdr_l = QLabel("Current settings")
        hdr_l.setProperty("role", "muted")
        hdr_r = QLabel("Advised settings")
        hdr_r.setProperty("role", "muted")
        hdr_row.addWidget(hdr_l)
        hdr_row.addWidget(hdr_r)
        compare_layout.addLayout(hdr_row)

        self._tune_table = QTableWidget(0, 4)
        self._tune_table.setHorizontalHeaderLabels(["Key", "Current", "Advised", "Suggested"])
        self._tune_table.horizontalHeader().setStretchLastSection(True)
        self._tune_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tune_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tune_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._tune_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._tune_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._tune_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._tune_table.setAlternatingRowColors(True)
        self._tune_table.verticalHeader().setVisible(False)
        compare_layout.addWidget(self._tune_table)
        layout.addWidget(compare_group, stretch=1)

        # Explanation text
        self._tune_text = QPlainTextEdit()
        self._tune_text.setReadOnly(True)
        self._tune_text.setMaximumHeight(120)
        layout.addWidget(self._tune_text)

        # Internal state
        self._pending_tune_values: dict[str, str] = {}
        self._pending_before_values: dict[str, str] = {}
        self._pending_eval_rationale = ""
        self._tune_backup_path = os.path.join(original_working_directory, "output", "processing_tuning_backup.json")


    # ------------------------------------------------------------------
    # Tune processing: logic
    # ------------------------------------------------------------------
    def _recommended_processing_tuning(self, cap_row: dict):
        try:
            logical = int(float(cap_row.get("cpu_count_logical") or 0))
        except Exception:
            logical = int(os.cpu_count() or 4)
        logical = max(1, logical)

        try:
            ram_total = float(cap_row.get("ram_total_gb") or 0.0)
        except Exception:
            ram_total = 0.0
        if ram_total <= 0:
            ram_total = 16.0

        os_name = str(cap_row.get("os_name") or platform.system()).strip().lower()
        machine = str(cap_row.get("machine") or platform.machine()).strip().lower()
        is_apple_silicon = (os_name == "darwin") and machine.startswith("arm")

        # On Apple Silicon, read the performance-core count so the worker cap
        # reflects P-cores rather than counting slower E-cores as equals.
        p_cores = None
        if is_apple_silicon:
            try:
                res = subprocess.run(
                    ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                    capture_output=True, text=True, timeout=2,
                )
                if res.returncode == 0:
                    val = int((res.stdout or "").strip() or 0)
                    if val > 0:
                        p_cores = val
            except Exception:
                p_cores = None

        if is_apple_silicon:
            base = p_cores if p_cores else logical
            worker_cap = max(2, min(base - 2, base))
            worker_cap = min(worker_cap, 16)
        else:
            if logical <= 4:
                worker_cap = 2
            elif logical <= 8:
                worker_cap = 4
            elif logical <= 12:
                worker_cap = 6
            elif logical <= 16:
                worker_cap = 8
            elif logical <= 24:
                worker_cap = 10
            else:
                worker_cap = 12

        if ram_total <= 12:
            approx_gb_per_worker = 2.5
            geocode_soft_limit = 180
            asset_soft_limit = 30000
            target_geocodes = 1800
            chunk_size = 10000
            cell_size = 7000
        elif ram_total <= 24:
            approx_gb_per_worker = 3.5
            geocode_soft_limit = 260
            asset_soft_limit = 45000
            target_geocodes = 2600
            chunk_size = 14000
            cell_size = 8000
        elif ram_total <= 48:
            approx_gb_per_worker = 4.5
            geocode_soft_limit = 340
            asset_soft_limit = 70000
            target_geocodes = 3400
            chunk_size = 18000
            cell_size = 9000
        else:
            approx_gb_per_worker = 6.0
            geocode_soft_limit = 420
            asset_soft_limit = 100000
            target_geocodes = 4200
            chunk_size = 22000
            cell_size = 10000

        # Apple Silicon has unified memory (GPU + CPU share RAM) and a more
        # memory-efficient runtime, so shrink per-worker footprint and reserve
        # more headroom for the GPU/WindowServer.
        if is_apple_silicon:
            approx_gb_per_worker = max(2.5, approx_gb_per_worker - 2.0)
            mem_target_frac = 0.70
            # Tighter soft/hard for unified memory: 5% extra headroom for GPU.
            mem_soft_pct = 60
            mem_panic_pct = 80
        else:
            mem_target_frac = 0.85
            # Discrete RAM: standard 65/85 split (soft 65 → halve workers,
            # hard 85 → abort).
            mem_soft_pct = 65
            mem_panic_pct = 85

        # Per-stage caps. These are independent from the Stage 2 CPU cap so
        # that a memory-skewed stage (flatten large-partition phase) does not
        # drag every other stage down to its conservative limit.
        #
        # Scale flatten_approx_gb_per_worker by RAM tier so the auto RAM-budget
        # math gives a reasonable worker count on smaller hosts too.
        if ram_total <= 16:
            flatten_gb = 5.0
        elif ram_total <= 32:
            flatten_gb = 8.0
        elif ram_total <= 64:
            flatten_gb = 12.0
        else:
            flatten_gb = 14.0

        # All five worker caps that auto_tune.py manages at runtime are emitted
        # as "0" here so auto_tune is the unambiguous runtime authority.
        # See cooperation.md "Authority split" (2026-04-28).

        # Mosaic boundary extraction (basic_mosaic). Each worker holds a
        # bounded asset/grid slice and ~1.5 GB peak; CPU-bound, not RAM-bound.
        # Apple Silicon gets a tighter fraction and an explicit cap because
        # unified memory is shared with GPU/WindowServer; Windows/Linux let
        # the cpu*fraction product drive worker count (max=0 = unbounded,
        # still capped by per-worker RAM budget).
        if is_apple_silicon:
            mosaic_fraction = 0.65
            mosaic_max = 10 if ram_total <= 96 else 12
        else:
            mosaic_fraction = 0.75
            mosaic_max = 0
        # Smaller chunks improve load balancing on hosts with many workers;
        # the overhead is negligible above ~250.
        if logical >= 16:
            mosaic_chunk_size = 250
        elif logical >= 8:
            mosaic_chunk_size = 500
        else:
            mosaic_chunk_size = 1000

        # Coverage / line union batching. The "Reducing coverage" stage runs
        # GEOS unary_union pairwise — single-threaded and memory-bandwidth
        # sensitive. Bigger batches (= bigger but fewer unions) and a higher
        # partials ceiling (= fewer intermediate reduction rounds) cut total
        # time substantially on hosts with ample RAM. Apple Silicon stays a
        # touch tighter because unified memory is shared with the GPU.
        # See learning.md "Mosaic union reduction is the silent long-tail".
        if is_apple_silicon:
            if ram_total <= 16:
                mosaic_cov_batch, mosaic_line_partials = 500, 16
            elif ram_total <= 32:
                mosaic_cov_batch, mosaic_line_partials = 1000, 16
            elif ram_total <= 64:
                mosaic_cov_batch, mosaic_line_partials = 1500, 24
            else:
                mosaic_cov_batch, mosaic_line_partials = 2000, 32
        else:
            if ram_total <= 16:
                mosaic_cov_batch, mosaic_line_partials = 500, 16
            elif ram_total <= 32:
                mosaic_cov_batch, mosaic_line_partials = 1000, 24
            elif ram_total <= 64:
                mosaic_cov_batch, mosaic_line_partials = 2000, 32
            else:
                mosaic_cov_batch, mosaic_line_partials = 4000, 64
        recommendations = {
            "max_workers": "0",
            "auto_workers_min": "1",
            "auto_workers_max": str(worker_cap),
            "approx_gb_per_worker": f"{approx_gb_per_worker:.1f}",
            "mem_target_frac": f"{mem_target_frac:.2f}",
            "target_geocodes_per_chunk": str(int(target_geocodes)),
            "chunk_backlog_multiplier": "3.5",
            "chunk_cells_min": "2",
            "chunk_cells_max": "72",
            "chunk_overshoot_factor": "1.15",
            "geocode_soft_limit": str(int(geocode_soft_limit)),
            "asset_soft_limit": str(int(asset_soft_limit)),
            "chunk_size": str(int(chunk_size)),
            "cell_size": str(int(cell_size)),
            # Per-stage caps. The five keys auto_tune.py manages at runtime
            # (max_workers, flatten_max_workers, flatten_small_max_workers,
            # flatten_huge_partition_mb, tiles_max_workers) are emitted as "0"
            # so auto_tune is the unambiguous runtime authority.
            "flatten_max_workers": "0",
            "flatten_small_max_workers": "0",
            "flatten_approx_gb_per_worker": f"{flatten_gb:.1f}",
            "flatten_large_partition_mb": "50",
            "tiles_max_workers": "0",
            "tiles_approx_gb_per_worker": "3.0",
            # Mosaic (basic_mosaic boundary extraction)
            "mosaic_auto_worker_fraction": f"{mosaic_fraction:.2f}",
            "mosaic_auto_worker_max": str(mosaic_max),
            "mosaic_extract_chunk_size": str(mosaic_chunk_size),
            "mosaic_coverage_union_batch": str(mosaic_cov_batch),
            "mosaic_line_union_max_partials": str(mosaic_line_partials),
            # Memory watchdog thresholds (two-tier: soft = halve workers,
            # hard = abort). Apple Silicon gets tighter limits because the
            # GPU/WindowServer compete for the same unified memory pool.
            "mem_soft_throttle_percent": str(mem_soft_pct),
            "mem_soft_throttle_grace_secs": "5",
            "mem_panic_percent": str(mem_panic_pct),
            "mem_panic_grace_secs": "10",
        }

        if is_apple_silicon:
            p_note = f", P-cores: {p_cores}" if p_cores else ""
            rationale = (
                f"Detected Apple Silicon. Logical CPU: {logical}{p_note}. "
                f"RAM: {ram_total:.1f} GB (unified with GPU). "
                f"Stage 2 worker cap {worker_cap} sized from performance cores, "
                f"leaving headroom for OS/GPU. mem_target_frac={mem_target_frac:.2f}, "
                f"approx_gb_per_worker={approx_gb_per_worker:.1f}. "
                f"Per-stage worker counts (max_workers / flatten_max / "
                f"flatten_small / tiles) are delegated to auto_tune at "
                f"runtime. flatten_approx_gb_per_worker={flatten_gb:.1f} "
                f"scales the auto RAM budget for the skewed partition tail. "
                f"Mosaic: fraction={mosaic_fraction:.2f}, max={mosaic_max}, "
                f"chunk_size={mosaic_chunk_size} (capped to leave GPU/WindowServer headroom). "
                f"Union batching: coverage_batch={mosaic_cov_batch}, "
                f"line_partials={mosaic_line_partials} (smaller than non-Apple to keep peak "
                f"merge cost off unified memory)."
            )
        else:
            mosaic_max_label = "unbounded" if mosaic_max == 0 else str(mosaic_max)
            rationale = (
                f"Detected logical CPU: {logical}. Detected RAM: {ram_total:.1f} GB. "
                f"Stage 2 cap {worker_cap}, mem_target_frac={mem_target_frac:.2f}. "
                f"Per-stage worker counts (max_workers / flatten_max / "
                f"flatten_small / tiles) are delegated to auto_tune at "
                f"runtime. flatten_approx_gb_per_worker={flatten_gb:.1f}, "
                f"tiles_approx_gb_per_worker=3.0. "
                f"Mosaic: fraction={mosaic_fraction:.2f}, max={mosaic_max_label}, "
                f"chunk_size={mosaic_chunk_size}. "
                f"Union batching: coverage_batch={mosaic_cov_batch}, "
                f"line_partials={mosaic_line_partials} (larger batches/partials cut "
                f"GEOS unary_union reduction time on hosts with ample RAM)."
            )
        return recommendations, rationale

    def _update_default_keys_preserve_comments(self, path, updates):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        lines = text.splitlines(keepends=True)
        newline = "\n"
        for line in lines:
            if line.endswith("\r\n"):
                newline = "\r\n"
                break
        default_start = None
        default_end = None
        for i, line in enumerate(lines):
            if line.strip().lower() == "[default]":
                default_start = i
                break
        if default_start is None:
            lines = ["[DEFAULT]" + newline, newline] + lines
            default_start = 0
        for i in range(default_start + 1, len(lines)):
            s = lines[i].strip()
            if s.startswith("[") and s.endswith("]"):
                default_end = i
                break
        if default_end is None:
            default_end = len(lines)
        found = set()
        for idx in range(default_start + 1, default_end):
            line = lines[idx]
            for key, val in updates.items():
                pat = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)(.*?)(\s*(?:[;#].*)?)$", re.IGNORECASE)
                m = pat.match(line.rstrip("\r\n"))
                if not m:
                    continue
                lines[idx] = f"{m.group(1)}{val}{m.group(3)}{newline}"
                found.add(key)
                break
        missing = [k for k in updates.keys() if k not in found]
        if missing:
            insert_at = default_end
            if insert_at > 0 and lines[insert_at - 1].strip() != "":
                lines.insert(insert_at, newline)
                insert_at += 1
            for key in missing:
                lines.insert(insert_at, f"{key:<30} = {updates[key]}{newline}")
                insert_at += 1
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.writelines(lines)
        os.replace(tmp_path, path)

    def _write_tune_backup(self, previous_values, applied_values):
        os.makedirs(os.path.dirname(self._tune_backup_path), exist_ok=True)
        payload = {
            "created_at": datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat() + "Z",
            "config_path": config_file,
            "keys": sorted(list(applied_values.keys())),
            "previous_values": previous_values,
            "applied_values": applied_values,
        }
        tmp_path = self._tune_backup_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self._tune_backup_path)

    def _read_tune_backup(self):
        if not os.path.exists(self._tune_backup_path):
            return None
        try:
            with open(self._tune_backup_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _format_int_like(value):
        try:
            return f"{int(float(value)):,}"
        except Exception:
            return str(value)

    def _populate_tune_table(self, current_values, advised_values):
        self._tune_table.setRowCount(0)
        suggested_count = 0
        for key in sorted(advised_values.keys()):
            old_val = str(current_values.get(key, "(missing)")).strip() or "(empty)"
            new_val = str(advised_values.get(key, "")).strip() or "(empty)"
            changed = old_val != new_val
            if changed:
                suggested_count += 1
            row = self._tune_table.rowCount()
            self._tune_table.insertRow(row)
            self._tune_table.setItem(row, 0, QTableWidgetItem(key))
            self._tune_table.setItem(row, 1, QTableWidgetItem(old_val))
            self._tune_table.setItem(row, 2, QTableWidgetItem(new_val))
            self._tune_table.setItem(row, 3, QTableWidgetItem("Yes" if changed else "No"))
            if changed:
                highlight = QColor("#f6efdf")
                for col in range(4):
                    self._tune_table.item(row, col).setBackground(highlight)
        return suggested_count

    def _evaluate_processing_tuning(self):
        try:
            detected = _collect_system_capabilities() or {}
            tuning, rationale = self._recommended_processing_tuning(detected)

            cfg_before = read_config(config_file)
            before_default = cfg_before["DEFAULT"] if "DEFAULT" in cfg_before else {}
            current_values = {key: str(before_default.get(key, "(missing)")).strip() for key in tuning.keys()}

            self._pending_tune_values = {k: str(v) for k, v in tuning.items()}
            self._pending_before_values = {k: str(before_default.get(k, "")).strip() for k in tuning.keys()}
            self._pending_eval_rationale = rationale

            suggested_count = self._populate_tune_table(current_values, tuning)
            self._commit_tune_btn.setEnabled(suggested_count > 0)

            summary_lines = [
                "Evaluation completed.",
                rationale,
                f"Suggested changes: {suggested_count}",
                "Press Commit changes to apply the advised values to config.ini.",
                f"Config file: {config_file}",
            ]
            if suggested_count == 0:
                summary_lines.append("No changes suggested; config.ini already matches advised values.")
            self._tune_text.setPlainText("\n".join(summary_lines))

            if suggested_count > 0:
                self._tune_status_label.setText("Evaluation complete. Review highlighted rows, then Commit changes.")
            else:
                self._tune_status_label.setText("Evaluation complete. No changes needed.")
            log_to_logfile("Processing tuning evaluated from Tune processing tab")
        except Exception as exc:
            self._commit_tune_btn.setEnabled(False)
            self._tune_status_label.setText("Processing tuning evaluation failed")
            QMessageBox.critical(self, "Evaluate failed", f"Could not evaluate tuning:\n{exc}")

    def _commit_processing_tuning(self):
        if not self._pending_tune_values:
            QMessageBox.information(self, "Commit changes", "Run Evaluate first to generate advised settings.")
            return
        confirmed = QMessageBox.question(
            self, "Commit processing tuning",
            "Apply the advised processing settings to config.ini?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if confirmed != QMessageBox.Yes:
            return
        try:
            self._update_default_keys_preserve_comments(config_file, self._pending_tune_values)
            self._write_tune_backup(dict(self._pending_before_values), dict(self._pending_tune_values))

            global config
            config = read_config(config_file)
            self._refresh_main_config_tab(self._pending_tune_values)

            changed_lines = []
            for key, new_val in self._pending_tune_values.items():
                old_val = str(self._pending_before_values.get(key, "(missing)")).strip() or "(empty)"
                if old_val != str(new_val):
                    if key in ("chunk_size", "cell_size", "target_geocodes_per_chunk",
                               "geocode_soft_limit", "asset_soft_limit", "auto_workers_max"):
                        old_disp = self._format_int_like(old_val) if old_val != "(missing)" else old_val
                        new_disp = self._format_int_like(new_val)
                    else:
                        old_disp = old_val
                        new_disp = str(new_val)
                    changed_lines.append(f"- {key}: {old_disp} -> {new_disp}")
            if not changed_lines:
                changed_lines.append("- No effective changes (values were already tuned).")

            summary = "\n".join([
                "Tune processing committed.",
                self._pending_eval_rationale,
                "Applied keys:",
                *changed_lines,
                f"Backup saved: {self._tune_backup_path}",
                f"Config file: {config_file}",
            ])
            self._tune_text.setPlainText(summary)
            self._commit_tune_btn.setEnabled(False)
            self._tune_status_label.setText("Processing tuning committed and saved to config.ini")
            log_to_logfile("Processing tuning committed from Tune processing tab")
        except Exception as exc:
            self._tune_status_label.setText("Commit processing tuning failed")
            QMessageBox.critical(self, "Commit failed", f"Could not apply advised tuning:\n{exc}")

    def _restore_previous_tuning(self):
        backup = self._read_tune_backup()
        if not backup:
            QMessageBox.information(self, "Restore tuning", "No previous tuning backup was found.")
            return
        prev = backup.get("previous_values") if isinstance(backup, dict) else None
        if not isinstance(prev, dict) or not prev:
            QMessageBox.information(self, "Restore tuning", "Backup exists but does not contain restore values.")
            return
        confirmed = QMessageBox.question(
            self, "Restore previous tuning",
            "Restore the previously saved values for tuned processing keys in config.ini?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if confirmed != QMessageBox.Yes:
            return
        try:
            cfg_before = read_config(config_file)
            before_default = cfg_before["DEFAULT"] if "DEFAULT" in cfg_before else {}
            restore_updates = {str(k): str(v) for k, v in prev.items()}
            self._update_default_keys_preserve_comments(config_file, restore_updates)

            global config
            config = read_config(config_file)
            self._refresh_main_config_tab(restore_updates)

            changed_lines = []
            for key, restored_val in restore_updates.items():
                old_val = str(before_default.get(key, "(missing)")).strip()
                if old_val != str(restored_val):
                    if key in ("chunk_size", "cell_size", "target_geocodes_per_chunk",
                               "geocode_soft_limit", "asset_soft_limit", "auto_workers_max"):
                        old_disp = self._format_int_like(old_val) if old_val != "(missing)" else old_val
                        new_disp = self._format_int_like(restored_val) if str(restored_val).strip() else "(empty)"
                    else:
                        old_disp = old_val
                        new_disp = str(restored_val).strip() if str(restored_val).strip() else "(empty)"
                    changed_lines.append(f"- {key}: {old_disp} -> {new_disp}")
            if not changed_lines:
                changed_lines.append("- No effective changes (config already matched backup values).")

            created_at = str(backup.get("created_at", "--"))
            summary = "\n".join([
                "Restore previous tuning completed.",
                f"Backup timestamp: {created_at}",
                "Restored keys:",
                *changed_lines,
                f"Config file: {config_file}",
            ])
            self._tune_text.setPlainText(summary)
            self._tune_status_label.setText("Previous tuning values restored")
            log_to_logfile("Processing tuning restored from Tune processing tab")
        except Exception as exc:
            self._tune_status_label.setText("Restore previous tuning failed")
            QMessageBox.critical(self, "Restore tuning failed", f"Could not restore tuned values:\n{exc}")



# =====================================================================
# Main Window
# =====================================================================
class MesaMainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(mesa_version_display or "MESA")

        # Icon
        icon_path = resolve_path(os.path.join("system_resources", "mesa.ico"))
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Size: 5:3 aspect ratio, large enough for all content
        self.resize(1160, 740)
        self.setMinimumSize(900, 560)

        # Central widget
        central = QWidget()
        central.setObjectName("CentralWidget")
        self.setCentralWidget(central)
        self._main_layout = QVBoxLayout(central)
        self._main_layout.setContentsMargins(12, 6, 12, 6)
        self._main_layout.setSpacing(8)

        # Build UI
        self._build_header()
        self._build_tabs()
        self._build_workspace_line()

        # Open tall enough for the tallest tab, as far as the screen allows.
        QTimer.singleShot(0, self._fit_window_to_tabs)

        # Tell the user where their data lives — once, after the window is up.
        QTimer.singleShot(0, self._maybe_show_workspace_notice)

        # System capabilities snapshot (background thread)
        try:
            threading.Thread(
                target=_ensure_system_capabilities_snapshot,
                args=(config,),
                daemon=True,
            ).start()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _build_header(self):
        # --- Banner strip ---
        banner_path = resolve_path(os.path.join("system_resources", "top_graphics.png"))
        pixmap = None
        if os.path.exists(banner_path):
            px = QPixmap(banner_path)
            if not px.isNull():
                pixmap = px

        banner = _BannerWidget(pixmap)
        self._main_layout.addWidget(banner)

    # ------------------------------------------------------------------
    # Tabs (with Exit button right-aligned on the tab bar row)
    # ------------------------------------------------------------------
    def _build_tabs(self):
        self._tabs = QTabWidget()
        # Keep tabs left-aligned and natural width (macOS otherwise centers them).
        self._tabs.tabBar().setExpanding(False)

        # Compact Exit button embedded in the tab bar's corner
        exit_btn = QPushButton("Exit")
        exit_btn.setProperty("role", "exit")
        exit_btn.clicked.connect(self.close)
        self._tabs.setCornerWidget(exit_btn, Qt.TopRightCorner)

        self._main_layout.addWidget(self._tabs, stretch=1)

        self._build_welcome_tab()
        self._build_workflows_tab()
        self._build_status_tab()
        self._build_manage_tab()
        self._build_config_tab()
        self._build_about_tab()

    # ---- Tab 1: Welcome ----
    def _project_info_path(self):
        return os.path.join(
            original_working_directory, "output", "geoparquet", "tbl_project_info.parquet"
        )

    def _read_project_info(self):
        path = self._project_info_path()
        blank = {"project_name": "", "about": "", "updated_utc": ""}
        if not os.path.exists(path):
            return blank
        try:
            df = pd.read_parquet(path)
            if df.empty:
                return blank
            row = df.iloc[0]
            return {
                "project_name": str(row.get("project_name", "") or ""),
                "about": str(row.get("about", "") or ""),
                "updated_utc": str(row.get("updated_utc", "") or ""),
            }
        except Exception:
            return blank

    def _save_project_info(self):
        path = self._project_info_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        now_utc = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat() + "Z"
        # Merge with any existing columns (e.g. last_parameter_import_*
        # written by the asset importer) so saving here doesn't clobber
        # them.
        existing: dict = {}
        try:
            if os.path.exists(path):
                df = pd.read_parquet(path)
                if not df.empty:
                    existing = {
                        k: ("" if pd.isna(v) else v)
                        for k, v in df.iloc[0].to_dict().items()
                    }
        except Exception:
            existing = {}
        row = {
            **existing,
            "project_name": self._project_name_edit.text().strip(),
            "about": self._project_about_edit.toPlainText().strip(),
            "updated_utc": now_utc,
        }
        try:
            pd.DataFrame([row]).to_parquet(path, index=False)
            self._project_info_status.setText(f"Last saved: {now_utc}")
            self._project_continue_btn.setVisible(True)
            self._welcome_saved = self._welcome_values()
            return True
        except Exception as e:
            QMessageBox.warning(self, "Save failed", f"Could not save project info:\n{e}")
            return False

    def _welcome_values(self) -> tuple:
        return (self._project_name_edit.text().strip(),
                self._project_about_edit.toPlainText().strip())

    @staticmethod
    def _scrolling(page):
        """A tab page that keeps the height its content needs (ui_style.FitScrollArea)."""
        _ensure_code_dir_on_syspath()
        from ui_style import FitScrollArea
        return FitScrollArea(page)

    def _fit_window_to_tabs(self):
        """Grow the window so that no tab needs its scroll bar, within the screen."""
        try:
            from ui_style import fit_window_to_content
            pages = [self._tabs.widget(i) for i in range(self._tabs.count())]
            # around a page: the banner, the tab bar, the data folder line and the margins
            chrome_h = self.height() - self._tabs.currentWidget().viewport().height()
            chrome_w = self.width() - self._tabs.currentWidget().viewport().width()
            fit_window_to_content(self, pages, chrome=(chrome_w, chrome_h), grow_width=False)
        except Exception as exc:
            log_to_logfile(f"Could not fit the window to its tabs: {exc}")

    def _build_workspace_line(self):
        """One line under the tabs that says where the project is, with a way to open it."""
        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 0)
        label = QLabel(f"Data folder:  {os.path.abspath(original_working_directory)}")
        label.setStyleSheet("color: #6a5533; font-size: 10px;")
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setToolTip("Where MESA keeps this project's input, results, reports and settings.")
        provider = ""
        try:
            from mesa_shared import cloud_sync_provider
            provider = cloud_sync_provider(original_working_directory)
        except Exception:
            pass
        row.addWidget(label, 1)
        if provider:
            synced = QLabel(f"Synchronised by {provider}")
            synced.setStyleSheet("color: #9a5b12; font-size: 10px;")
            synced.setToolTip("Large projects are slow to synchronise and processing can be interrupted. "
                              "Move the data folder under the Config tab.")
            row.addWidget(synced)
        open_btn = QPushButton("Open folder")
        open_btn.setStyleSheet("font-size: 10px; padding: 2px 10px;")
        open_btn.clicked.connect(self._open_workspace_folder)
        row.addWidget(open_btn)
        self._main_layout.addLayout(row)

    def _build_welcome_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        intro_group = QGroupBox("Welcome to MESA")
        intro_layout = QVBoxLayout(intro_group)
        intro_text = QLabel(
            "MESA (Mapping Environmentally Sensitive Assets) helps you run a complete "
            "sensitivity assessment on your own machine: import spatial data, configure "
            "the analysis, run the processing pipeline, and produce maps and reports. "
            "All data stays local — nothing is uploaded to external services.\n\n"
            "Use the tabs above to move through the workflow. Start by giving this "
            "project a name and a short description below."
        )
        intro_text.setWordWrap(True)
        intro_layout.addWidget(intro_text)
        layout.addWidget(intro_group)

        form_group = QGroupBox("This project")
        form_layout = QVBoxLayout(form_group)
        form_layout.setSpacing(8)

        name_row = QHBoxLayout()
        name_label = QLabel("Project name:")
        name_label.setMinimumWidth(120)
        self._project_name_edit = QLineEdit()
        self._project_name_edit.setPlaceholderText("e.g. North Sea Wind Farm 2026")
        name_row.addWidget(name_label)
        name_row.addWidget(self._project_name_edit, stretch=1)
        form_layout.addLayout(name_row)

        about_label = QLabel("About this project:")
        form_layout.addWidget(about_label)
        self._project_about_edit = QPlainTextEdit()
        self._project_about_edit.setPlaceholderText(
            "A short description of the area, scope, stakeholders, or anything that helps "
            "you and collaborators remember what this project is about."
        )
        form_layout.addWidget(self._project_about_edit, stretch=1)

        button_row = QHBoxLayout()
        save_btn = QPushButton("Save")
        save_btn.setProperty("role", "primary")
        save_btn.clicked.connect(self._save_project_info)
        self._project_info_status = QLabel("")
        self._project_info_status.setStyleSheet("color: #6e5a37; font-size: 10px;")
        self._project_continue_btn = QPushButton("Continue to Workflows →")
        self._project_continue_btn.setProperty("role", "success")
        self._project_continue_btn.setVisible(False)
        self._project_continue_btn.clicked.connect(
            lambda: self._tabs.setCurrentWidget(self._tabs.widget(1))
        )
        button_row.addWidget(save_btn)
        button_row.addSpacing(12)
        button_row.addWidget(self._project_info_status)
        button_row.addStretch()
        button_row.addWidget(self._project_continue_btn)
        form_layout.addLayout(button_row)

        layout.addWidget(form_group, stretch=1)

        info = self._read_project_info()
        self._project_name_edit.setText(info["project_name"])
        self._project_about_edit.setPlainText(info["about"])
        self._welcome_saved = self._welcome_values()
        if info["updated_utc"]:
            self._project_info_status.setText(f"Last saved: {info['updated_utc']}")
            self._project_continue_btn.setVisible(True)

        self._tabs.addTab(self._scrolling(tab), "Welcome")

    # ---- Tab 2: Workflows ----
    def _build_workflows_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)

        intro = QLabel(
            "Launch the workflows grouped by phase. Pick the task that matches what you are "
            "trying to achieve, then glance at the Status tab to confirm progress and find "
            "project statistics."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        grid = QGridLayout()
        grid.setSpacing(12)
        layout.addLayout(grid, stretch=1)

        _WIKI = "https://github.com/ragnvald/mesa/wiki"
        workflow_sections = [
            ("Prepare data (step 1)", "Import or create new data and generate supporting geometries.",
             f"{_WIKI}/User-interface#prepare-data-step-1", [
                ("Assets", open_assets,
                 "Import assets and edit asset groups in one tool."),
                ("Geocodes", geocodes_grids,
                 "Create or refresh the hexagon/tile grids that support analysis."),
                ("Atlas", make_atlas,
                 "Create/import atlas polygons and edit atlas page metadata in one tool."),
            ]),
            ("Configure (step 2)", "Tune parameters/study areas before running heavy jobs.",
             f"{_WIKI}/User-interface#configure-step-2", [
                ("Parameters", edit_processing_setup,
                 "Adjust weights, thresholds and other processing rules."),
                ("Classification", open_segmentation_setup,
                 "Set up the \"what kind\" sensitivity-pattern typology and choose whether it runs during Process."),
                ("Special focus", open_special_focus,
                 "Lines and study areas for the line and area analyses, in one window."),
            ]),
            ("Process (step 3)", "Execute the automated steps that build fresh outputs.",
             f"{_WIKI}/User-interface#process-step-3", [
                ("Process", open_process_all,
                 "Runs area, classification, line, and analysis processing."),
            ]),
            ("Results (step 4)", "Open the interactive viewers and export the deliverables.",
             f"{_WIKI}/User-interface#results-step-4", [
                ("Maps", open_combined_map,
                 "Assets, results overview and segmentation in one tabbed window with linked zoom & pan."),
                ("Compare study areas", open_data_analysis_presentation,
                 "Open the dashboard for comparing study groups."),
                ("Report engine", open_present_files,
                 "Create a tailor made report based on the latest results."),
            ]),
        ]

        workflow_cards = []
        for col_idx, (title, description, wiki_url, actions) in enumerate(workflow_sections):
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            group_layout.setSpacing(4)

            # Description + a wiki info-icon (same widget as the Status tab) so each
            # workflow step links to its User-interface guide section.
            desc_row = QHBoxLayout()
            desc_row.setContentsMargins(0, 0, 0, 0)
            desc_row.setSpacing(6)
            desc = QLabel(description)
            desc.setStyleSheet("font-size: 10px; color: #6a5533; font-weight: 500;")
            desc.setWordWrap(True)
            desc_row.addWidget(desc, 1)
            _info = _InfoCircleLabel(wiki_url)
            _info.setToolTip("Open this step's guide in the wiki")
            desc_row.addWidget(_info, 0, Qt.AlignTop)
            group_layout.addLayout(desc_row)

            group_layout.addSpacing(6)

            for action_label, action_command, action_desc in actions:
                card = _ActionCard(action_label, action_desc, action_command)
                group_layout.addWidget(card)
                workflow_cards.append(card)

            group_layout.addStretch()
            grid.addWidget(group, 0, col_idx)
            grid.setColumnStretch(col_idx, 1)

        # Give every workflow card the same height (the tallest — Classification's),
        # so the four columns line up and text stays top-aligned. Deferred + re-run on
        # tab change because a word-wrapped label's height is only known once it has a
        # real width.
        self._workflow_cards = workflow_cards
        QTimer.singleShot(0, self._equalize_workflow_cards)
        # Defer through a singleShot so the page has been laid out (real widths)
        # by the time we re-measure when the Workflows tab is first shown.
        self._tabs.currentChanged.connect(
            lambda *_: QTimer.singleShot(0, self._equalize_workflow_cards))

        self._tabs.addTab(self._scrolling(tab), "Workflows")

    def _equalize_workflow_cards(self):
        cards = getattr(self, "_workflow_cards", None)
        if not cards:
            return
        try:
            # Clear any prior clamp first so sizeHint reflects the true wrapped
            # content at the card's real width, not an earlier (pre-layout)
            # over-measurement that would otherwise ratchet the height upward.
            for c in cards:
                c.setMinimumHeight(0)
                c.setMaximumHeight(16777215)  # QWIDGETSIZE_MAX
            h = max((c.sizeHint().height() for c in cards), default=0)
            if h > 0:
                # setFixedHeight caps the max too, so a lone card (e.g. Process)
                # can't stretch to fill its column — the group's trailing stretch
                # absorbs the slack instead.
                for c in cards:
                    c.setFixedHeight(h)
        except Exception:
            pass

    # ---- Tab 2: Status ----
    # ------------------------------------------------------------------
    # Status tab helpers (log parsing, timestamps, formatting)
    # ------------------------------------------------------------------
    _log_duration_cache = {"mtime": None, "durations": {}, "seconds": {}, "times": {}}
    _status_calc_runtime = {"seconds": None}
    # Asset extent area is now precomputed by Stage 1 (Prep) into
    # tbl_data_extent.parquet's area_km2 column, so no per-process cache is
    # needed — reads are constant-time.
    _lines_length_cache = {"path": None, "mtime": None, "length_km": None}

    @staticmethod
    def _parse_log_timestamp(line: str) -> datetime | None:
        if not line or len(line) < 19:
            return None
        ts = line[:19]
        try:
            return datetime.strptime(ts, "%Y.%m.%d %H:%M:%S")
        except Exception:
            return None

    @staticmethod
    def _scan_last_run_from_log(log_path, start_markers, end_markers_primary,
                                end_markers_secondary=None):
        try:
            if not os.path.exists(log_path):
                return None, None
        except Exception:
            return None, None

        current_start = None
        secondary_end = None
        last_duration = None
        last_end = None

        def _has_any(haystack, needles):
            return any(n in haystack for n in needles)

        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                for raw in f:
                    line = raw.rstrip("\n")
                    ts = MesaMainWindow._parse_log_timestamp(line)
                    if ts is None:
                        continue
                    if current_start is None:
                        if _has_any(line, start_markers):
                            current_start = ts
                            secondary_end = None
                        continue
                    if _has_any(line, start_markers):
                        if secondary_end is not None:
                            last_duration = (secondary_end - current_start).total_seconds()
                            last_end = secondary_end
                        current_start = ts
                        secondary_end = None
                        continue
                    if end_markers_secondary and _has_any(line, end_markers_secondary):
                        secondary_end = ts
                    if _has_any(line, end_markers_primary):
                        last_duration = (ts - current_start).total_seconds()
                        last_end = ts
                        current_start = None
                        secondary_end = None
            if current_start is not None and secondary_end is not None:
                last_duration = (secondary_end - current_start).total_seconds()
                last_end = secondary_end
        except Exception:
            return None, None
        return last_duration, last_end

    @staticmethod
    def _fmt_timestamp(ts_val):
        if not ts_val:
            return "--"
        try:
            return datetime.fromtimestamp(ts_val).strftime("%Y-%m-%d %H:%M")
        except Exception:
            return "--"

    @staticmethod
    def _path_mtime(path):
        try:
            return os.path.getmtime(path)
        except Exception:
            return None

    @staticmethod
    def _fmt_duration(seconds):
        if seconds is None:
            return "--"
        try:
            total = int(round(float(seconds)))
        except Exception:
            return "--"
        if total < 0:
            return "--"
        mins, sec = divmod(total, 60)
        hrs, mins = divmod(mins, 60)
        days, hrs = divmod(hrs, 24)
        if days:
            return f"{days}d {hrs}h"
        if hrs:
            return f"{hrs}h {mins:02d}m"
        if mins:
            return f"{mins}m {sec:02d}s"
        return f"{sec}s"

    @staticmethod
    def _fmt_stats_runtime(seconds):
        if seconds is None:
            return "--"
        try:
            s = float(seconds)
        except Exception:
            return "--"
        if s < 0:
            return "--"
        if s < 1.0:
            return f"{s * 1000.0:.0f} ms"
        if s < 60.0:
            return f"{s:.1f}s"
        return MesaMainWindow._fmt_duration(s)

    @staticmethod
    def _fmt_count(value):
        if value is None:
            return "--"
        try:
            return f"{int(value):,}"
        except Exception:
            return "--"

    @staticmethod
    def _fmt_km2(value):
        if value is None:
            return "--"
        try:
            return f"{float(value):,.1f}"
        except Exception:
            return "--"

    @staticmethod
    def _fmt_km(value):
        if value is None:
            return "--"
        try:
            return f"{float(value):,.1f}"
        except Exception:
            return "--"

    # ------------------------------------------------------------------
    # Status tab: build
    # ------------------------------------------------------------------
    def _build_status_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        intro = QLabel("Get on top of your project with key metrics statistics.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # ---- Top row: Status & help (left) + Recent activity (right) ----
        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        # --- Status and help ---
        self._status_group = QGroupBox("Status and help")
        self._status_group.setStyleSheet(
            "QGroupBox { border: 1px solid #c6b089; }"
            "QGroupBox::title { color: #715a36; }"
        )
        self._status_layout = QGridLayout(self._status_group)
        self._status_layout.setContentsMargins(10, 16, 10, 10)
        self._status_layout.setHorizontalSpacing(8)
        self._status_layout.setVerticalSpacing(6)
        self._status_layout.setColumnStretch(0, 0)   # bullet
        self._status_layout.setColumnStretch(1, 1)   # message
        self._status_layout.setColumnStretch(2, 0)   # info icon
        top_row.addWidget(self._status_group, stretch=1)

        # --- Recent activity ---
        timeline_group = QGroupBox("Recent activity")
        timeline_layout = QVBoxLayout(timeline_group)
        timeline_layout.setContentsMargins(10, 16, 10, 10)
        timeline_layout.setSpacing(6)

        self._timeline_entries = []
        for _ in range(6):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 2, 0, 2)
            row_layout.setSpacing(6)

            title_lbl = QLabel("Event")
            title_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            row_layout.addWidget(title_lbl, stretch=1)

            dur_lbl = QLabel("--")
            dur_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            dur_lbl.setFixedWidth(80)
            dur_lbl.setProperty("role", "muted")
            row_layout.addWidget(dur_lbl)

            time_lbl = QLabel("--")
            time_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            time_lbl.setFixedWidth(120)
            time_lbl.setProperty("role", "muted")
            row_layout.addWidget(time_lbl)

            timeline_layout.addWidget(row_widget)
            self._timeline_entries.append((title_lbl, dur_lbl, time_lbl))

        timeline_layout.addStretch()
        top_row.addWidget(timeline_group, stretch=1)
        layout.addLayout(top_row, stretch=1)

        # ---- Bottom row: Four insight boxes ----
        insights_row = QHBoxLayout()
        insights_row.setSpacing(10)

        def _make_insight_box(title, header_left, header_right, num_rows):
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(10, 16, 10, 8)
            group_layout.setSpacing(0)

            table = QGridLayout()
            table.setContentsMargins(0, 0, 0, 0)
            table.setHorizontalSpacing(8)
            table.setVerticalSpacing(3)
            table.setColumnStretch(0, 1)
            table.setColumnStretch(1, 0)

            hdr_l = QLabel(header_left)
            hdr_l.setFont(QFont("Segoe UI", 9, QFont.Bold))
            table.addWidget(hdr_l, 0, 0, Qt.AlignLeft)

            hdr_r = QLabel(header_right)
            hdr_r.setFont(QFont("Segoe UI", 9, QFont.Bold))
            hdr_r.setAlignment(Qt.AlignRight)
            table.addWidget(hdr_r, 0, 1, Qt.AlignRight)

            cells = []
            # Reserve room for up to two wrapped lines per row so labels like
            # "Analysis (tbl_stacked)" don't get clipped when the column is narrow.
            row_min_h = QFontMetrics(QFont("Segoe UI", 9)).height() * 2 + 4
            for i in range(num_rows):
                k_lbl = QLabel("--")
                k_lbl.setWordWrap(True)
                k_lbl.setMinimumHeight(row_min_h)
                v_lbl = QLabel("")
                v_lbl.setAlignment(Qt.AlignRight | Qt.AlignTop)
                v_lbl.setFixedWidth(70)
                table.setRowMinimumHeight(i + 1, row_min_h)
                table.addWidget(k_lbl, i + 1, 0, Qt.AlignLeft | Qt.AlignTop)
                table.addWidget(v_lbl, i + 1, 1, Qt.AlignRight | Qt.AlignTop)
                cells.append((k_lbl, v_lbl))

            group_layout.addLayout(table)
            group_layout.addStretch()
            return group, cells

        self._geocode_box, self._geocode_cells = _make_insight_box(
            "Objects per geocode", "Geocode", "Objects", 6)
        insights_row.addWidget(self._geocode_box)

        self._assets_box, self._assets_cells = _make_insight_box(
            "Assets overview", "Metric", "Value", 4)
        insights_row.addWidget(self._assets_box)

        self._lines_box, self._lines_cells = _make_insight_box(
            "Lines", "Metric", "Value", 4)
        insights_row.addWidget(self._lines_box)

        self._analysis_box, self._analysis_cells = _make_insight_box(
            "Results metrics", "Metric", "Count", 2)
        insights_row.addWidget(self._analysis_box)

        layout.addLayout(insights_row)

        self._tabs.addTab(self._scrolling(tab), "Status")

        # Refresh on tab change
        self._tabs.currentChanged.connect(self._on_tab_changed)

        # Deferred initial load
        QTimer.singleShot(500, self._refresh_status_tab)

    def _on_tab_changed(self, index):
        if self._tabs.tabText(index) == "Status":
            self._refresh_status_tab()

    def _refresh_status_tab(self):
        try:
            started = time.perf_counter()
            self.update_stats(gpkg_file)
            self._update_insight_boxes()
            self._status_calc_runtime["seconds"] = time.perf_counter() - started
            self._update_timeline()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Status tab: update status indicators
    # ------------------------------------------------------------------
    def update_stats(self, _gpkg_path):
        # Clear existing status widgets
        while self._status_layout.count():
            item = self._status_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        geoparquet_dir = _detect_geoparquet_dir()

        if not os.path.isdir(geoparquet_dir):
            self._add_status_row(0, "danger",
                                 "No data imported. Start by importing data.",
                                 "https://github.com/ragnvald/mesa/wiki")
        else:
            my_status = get_status(geoparquet_dir)
            if not my_status.empty and {'Status', 'Message', 'Link'}.issubset(my_status.columns):
                for idx, row in my_status.iterrows():
                    symbol = row['Status']
                    role = 'success' if symbol == "+" else 'warning' if symbol == "/" else 'danger'
                    self._add_status_row(idx, role, row['Message'], row['Link'])
            else:
                self._add_status_row(0, "danger",
                                     "To initiate the system please import assets. Press the Assets button.",
                                     "https://github.com/ragnvald/mesa/wiki")

    def _add_status_row(self, row_idx, status_role, message, link_url):
        STATUS_COLORS = {
            "success": "#4d7c0f",
            "warning": "#b45309",
            "danger":  "#b02a37",
        }
        color = STATUS_COLORS.get(status_role, "#ef4444")
        bullet = QLabel("\u2B24")  # filled circle
        bullet.setStyleSheet(f"QLabel {{ color: {color}; font-size: 14pt; }}")
        bullet.setFixedWidth(24)
        bullet.setAlignment(Qt.AlignCenter)
        self._status_layout.addWidget(bullet, row_idx, 0)

        msg = QLabel(message)
        msg.setWordWrap(True)
        self._status_layout.addWidget(msg, row_idx, 1)

        self._add_info_link(self._status_layout, link_url, row_idx, 2)

    def _add_info_link(self, grid_layout, url, row, col):
        icon = _InfoCircleLabel(url)
        grid_layout.addWidget(icon, row, col)

    # ------------------------------------------------------------------
    # Status tab: timeline
    # ------------------------------------------------------------------
    def _recent_activity_durations(self):
        log_path = os.path.join(original_working_directory, "log.txt")
        try:
            mtime = os.path.getmtime(log_path)
        except Exception:
            mtime = None
        cache = self._log_duration_cache
        if mtime and cache.get("mtime") == mtime:
            return cache.get("durations", {})

        seconds = {}
        times = {}

        seconds["Assets"] = self._scan_last_run_from_log(
            log_path,
            start_markers=["Step [Assets] STARTED"],
            end_markers_primary=["Step [Assets] COMPLETED", "Step [Assets] FAILED"],
        )[0]

        mosaic_secs, mosaic_end = self._scan_last_run_from_log(
            log_path,
            start_markers=["Step [Mosaic] STARTED"],
            end_markers_primary=["Step [Mosaic] COMPLETED", "Step [Mosaic] FAILED"],
        )
        seconds["Build basic_mosaic"] = mosaic_secs
        times["Build basic_mosaic"] = mosaic_end.strftime("%Y-%m-%d %H:%M") if mosaic_end else "--"

        # "Processing" = one full run of the unified pipeline, bracketed by the
        # outer [Process] wrapper ONLY. The per-stage markers (DATA/LINES/ANALYSIS
        # PROCESS …, [Tiles] …) must not be used here: they fragment a single run
        # into its sub-phases, so the scan reports just the last ~1 s micro-phase
        # instead of the whole run. open_process_all() and processing_pipeline_run
        # each log "[Process] STARTED" (button click, then pipeline start); the
        # reset-on-new-start scan keeps the pipeline's own start, i.e. execution
        # time excluding exe launch. See learning.md "Recent activity – Processing
        # duration reflects the last full [Process] run".
        proc_secs, proc_end = self._scan_last_run_from_log(
            log_path,
            start_markers=["[Process] STARTED"],
            end_markers_primary=["[Process] COMPLETED", "[Process] FAILED"],
        )
        seconds["Processing"] = proc_secs
        times["Processing"] = proc_end.strftime("%Y-%m-%d %H:%M") if proc_end else "--"

        seconds["Line processing"] = self._scan_last_run_from_log(
            log_path,
            start_markers=[
                "SEGMENT PROCESS START", "LINES PROCESS START",
                "LINES PROCESS START (Parquet)",
            ],
            end_markers_primary=[
                "COMPLETED: Segment processing", "FAILED: Segment processing",
                "LINES PROCESS COMPLETED", "ERROR: lines processing failed",
            ],
        )[0]

        report_secs, report_end = self._scan_last_run_from_log(
            log_path,
            start_markers=["Report mode selected:"],
            end_markers_primary=["Word report created:", "ERROR during report generation:"],
        )
        seconds["Newest report export"] = report_secs
        times["Newest report export"] = report_end.strftime("%Y-%m-%d %H:%M") if report_end else "--"

        durations = {k: self._fmt_duration(v) for k, v in seconds.items()}
        cache.update({"mtime": mtime, "seconds": seconds, "durations": durations, "times": times})
        return durations

    def _last_flat_timestamp(self):
        geoparquet_dir = _detect_geoparquet_dir()
        flat_path = os.path.join(geoparquet_dir, "tbl_flat.parquet")
        ts = self._path_mtime(flat_path)
        if ts:
            return self._fmt_timestamp(ts)
        return config['DEFAULT'].get('last_process_run', '--')

    def _last_asset_import_timestamp(self):
        geoparquet_dir = _detect_geoparquet_dir()
        candidates = [
            os.path.join(geoparquet_dir, "tbl_asset_group.parquet"),
            os.path.join(geoparquet_dir, "tbl_asset_object.parquet"),
        ]
        newest = None
        for p in candidates:
            ts = self._path_mtime(p)
            if ts and (newest is None or ts > newest):
                newest = ts
        return self._fmt_timestamp(newest) if newest else "--"

    def _last_line_processing_timestamp(self):
        geoparquet_dir = _detect_geoparquet_dir()
        segment_path = os.path.join(geoparquet_dir, "tbl_segment_flat.parquet")
        ts = self._path_mtime(segment_path)
        if ts:
            return self._fmt_timestamp(ts)
        return config['DEFAULT'].get('last_lines_process_run', '--')

    def _latest_report_timestamp(self):
        output_dir = os.path.join(original_working_directory, "output")
        reports_dir = os.path.join(output_dir, "reports")
        newest_ts = None

        def _consider_file(path):
            nonlocal newest_ts
            ts = self._path_mtime(path)
            if ts and (newest_ts is None or ts > newest_ts):
                newest_ts = ts

        def _scan_dir(dir_path, recursive):
            if not os.path.isdir(dir_path):
                return
            try:
                if recursive:
                    for root_dir, _dirs, files in os.walk(dir_path):
                        for name in files:
                            low = name.lower()
                            if low.endswith(".pdf") or low.endswith(".docx"):
                                _consider_file(os.path.join(root_dir, name))
                else:
                    for entry in os.scandir(dir_path):
                        if not entry.is_file():
                            continue
                        low = entry.name.lower()
                        if low.endswith(".pdf") or low.endswith(".docx"):
                            _consider_file(entry.path)
            except Exception:
                return

        _scan_dir(reports_dir, recursive=True)
        _scan_dir(output_dir, recursive=False)
        if newest_ts:
            return self._fmt_timestamp(newest_ts)
        return config['DEFAULT'].get('last_report_export', '--')

    def _update_timeline(self):
        durations = dict(self._recent_activity_durations())
        durations["Time to calculate stats on this page"] = self._fmt_stats_runtime(
            self._status_calc_runtime.get("seconds"))
        times = self._log_duration_cache.get("times", {})

        # Prefer file mtime for the "Newest report export" stamp (it tracks the
        # actual artefact on disk). When the report writes to a path outside
        # original_working_directory the file scan returns "--" — fall back to
        # the timestamp parsed from log.txt so the column stays informative.
        report_ts = self._latest_report_timestamp()
        if not report_ts or report_ts == "--":
            report_ts = times.get("Newest report export", "--")

        # Prefer the last [Process] run's end time so the stamp matches the
        # duration in the same row; fall back to tbl_flat's mtime (and then to
        # config's last_process_run) when the log carries no [Process] run.
        proc_ts = times.get("Processing", "--")
        if not proc_ts or proc_ts == "--":
            proc_ts = self._last_flat_timestamp()

        events = [
            ("Assets", self._last_asset_import_timestamp()),
            ("Build basic_mosaic", times.get("Build basic_mosaic", "--")),
            ("Processing", proc_ts),
            ("Line processing", self._last_line_processing_timestamp()),
            ("Newest report export", report_ts),
            ("Time to calculate stats on this page", ""),
        ]
        for idx, (title, timestamp) in enumerate(events):
            if idx >= len(self._timeline_entries):
                break
            title_lbl, dur_lbl, time_lbl = self._timeline_entries[idx]
            title_lbl.setText(title)
            dur_lbl.setText(durations.get(title, "--"))
            time_lbl.setText(timestamp)

    # ------------------------------------------------------------------
    # Status tab: insight boxes
    # ------------------------------------------------------------------
    def _populate_two_col_table(self, cells, rows):
        for i, (k_lbl, v_lbl) in enumerate(cells):
            if i < len(rows):
                k, v = rows[i]
                k_lbl.setText(k)
                v_lbl.setText(v)
            else:
                k_lbl.setText("")
                v_lbl.setText("")

    def _fetch_geocode_objects_summary(self):
        flat_path = _locate_geoparquet_file("tbl_flat")
        if not flat_path or not os.path.exists(flat_path):
            return [("No processing results yet.", "")]
        try:
            preferred_cols = ["geocode_category", "name_gis_geocodegroup", "ref_geocodegroup"]
            available_cols = []
            try:
                available_cols = pq.ParquetFile(flat_path).schema.names
            except Exception:
                pass
            target_col = next((col for col in preferred_cols if col in available_cols), None)
            if not target_col:
                df_all = pd.read_parquet(flat_path)
                target_col = next((col for col in preferred_cols if col in df_all.columns), None)
                if not target_col:
                    return [("No geocode identifiers found.", "")]
                data = df_all[target_col]
            else:
                data = pd.read_parquet(flat_path, columns=[target_col])[target_col]
            counts = data.value_counts(dropna=False).head(5)
            rows = []
            for idx, val in counts.items():
                key = "(missing)" if pd.isna(idx) else str(idx)
                try:
                    value = str(int(val))
                except Exception:
                    value = str(val)
                rows.append((key, value))
            if data.nunique(dropna=False) > 5:
                rows.append(("...", ""))
            return rows if rows else [("No records found.", "")]
        except Exception as exc:
            return [("Unable to read tbl_flat:", ""), (str(exc)[:160], "")]

    def _measurement_epsg(self):
        try:
            raw_area = (config["DEFAULT"].get("area_projection_epsg", "") or "").strip()
            if raw_area:
                return int(float(raw_area))
            raw_working = (config["DEFAULT"].get("working_projection_epsg", "") or "").strip()
            if raw_working:
                epsg = int(float(raw_working))
                if epsg in (4326, 4258):
                    return None
                return epsg
            return None
        except Exception:
            return None

    def _data_extent_area_km2(self):
        # Read the precomputed dissolved-asset area written by Stage 1 (Prep).
        # Cheap: one row, one float column, no geometry decoding. Returns None
        # if processing has not yet run or the column is missing — the caller
        # formats that as "--" so the operator can tell the number isn't ready.
        path = _locate_geoparquet_file("tbl_data_extent")
        if not path or not os.path.exists(path):
            return None
        try:
            available = pq.ParquetFile(path).schema.names
        except Exception:
            available = []
        if "area_km2" not in available:
            return None
        try:
            s = pd.read_parquet(path, columns=["area_km2"])["area_km2"]
        except Exception:
            return None
        if s is None or s.empty:
            return None
        try:
            val = float(s.iloc[0])
        except Exception:
            return None
        if val != val:  # NaN guard
            return None
        return val

    def _total_length_km_from_lines(self, lines_path):
        if not lines_path or not os.path.exists(lines_path):
            return None
        try:
            import geopandas as gpd
            mtime = self._path_mtime(lines_path)
            cache = self._lines_length_cache
            if mtime and cache.get("path") == lines_path and cache.get("mtime") == mtime:
                return cache.get("length_km")
            epsg = self._measurement_epsg()
            gdf = gpd.read_parquet(lines_path, columns=["geometry"])
            if epsg:
                try:
                    if gdf.crs is None:
                        gdf = gdf.set_crs(epsg=epsg, allow_override=True)
                    elif getattr(gdf.crs, "to_epsg", lambda: None)() != epsg:
                        gdf = gdf.to_crs(epsg=epsg)
                except Exception:
                    pass
            else:
                try:
                    gdf = gdf.to_crs(epsg=3857)
                except Exception:
                    pass
            total_m = float(gdf.geometry.length.fillna(0).sum()) if not gdf.empty else 0.0
            km = total_m / 1000.0
            cache.update({"path": lines_path, "mtime": mtime, "length_km": km})
            return km
        except Exception:
            return None

    def _fetch_asset_summary(self):
        asset_group_path = _locate_geoparquet_file("tbl_asset_group")
        if not asset_group_path:
            return [("Assets not imported yet.", "")]
        try:
            layers = _parquet_row_count(asset_group_path)
            objects = None
            try:
                cols = pq.ParquetFile(asset_group_path).schema.names
                if "total_asset_objects" in cols:
                    s = pd.read_parquet(asset_group_path, columns=["total_asset_objects"])["total_asset_objects"]
                    objects = int(s.fillna(0).sum())
            except Exception:
                pass
            total_area_km2 = self._data_extent_area_km2()
            return [
                ("Layers", self._fmt_count(layers)),
                ("Objects", self._fmt_count(objects)),
                ("Data extent (km2)", self._fmt_km2(total_area_km2)),
            ]
        except Exception as exc:
            return [("Unable to read assets:", ""), (str(exc)[:160], "")]

    def _fetch_lines_summary(self):
        lines_path = _locate_geoparquet_file("tbl_lines")
        if not lines_path:
            return [("Lines not imported yet.", "")]
        segments_path = _locate_geoparquet_file("tbl_segment_flat")
        try:
            lines_count = _parquet_row_count(lines_path)
            segments_count = _parquet_row_count(segments_path) if segments_path and os.path.exists(segments_path) else 0
            total_length_km = self._total_length_km_from_lines(lines_path)
            return [
                ("Lines", self._fmt_count(lines_count)),
                ("Segments", self._fmt_count(segments_count)),
                ("Length (km)", self._fmt_km(total_length_km)),
            ]
        except Exception as exc:
            return [("Unable to read lines:", ""), (str(exc)[:160], "")]

    def _fetch_analysis_summary(self):
        stacked_path = _locate_geoparquet_file("tbl_stacked")
        flat_path = _locate_geoparquet_file("tbl_flat")
        if not stacked_path and not flat_path:
            return [("Results missing.", "")]
        try:
            stacked_count = _parquet_row_count(stacked_path) if stacked_path else None
            flat_count = _parquet_row_count(flat_path) if flat_path else None
            return [
                ("Analysis (tbl_stacked)", "--" if stacked_count is None else str(stacked_count)),
                ("Presentation (tbl_flat)", "--" if flat_count is None else str(flat_count)),
            ]
        except Exception as exc:
            return [("Unable to read results:", ""), (str(exc)[:160], "")]

    def _update_insight_boxes(self):
        self._populate_two_col_table(self._geocode_cells, self._fetch_geocode_objects_summary())
        self._populate_two_col_table(self._assets_cells, self._fetch_asset_summary())
        self._populate_two_col_table(self._lines_cells, self._fetch_lines_summary())
        self._populate_two_col_table(self._analysis_cells, self._fetch_analysis_summary())

    # ---- Tab 3: Config ----
    # User-editable settings shown on the Config tab. Grouped by column —
    # each domain is one QGroupBox containing the relevant fields stacked
    # vertically. Anything outside this list is a tuning / developer knob
    # and stays behind the Tune processing popup or the "Open settings file
    # (advanced)" button. Per-field tuple:
    #   (key, label, kind, opts, help_text)
    # kind: "int" | "float" | "choice"; opts carries min/max/step/decimals/choices.
    _CONFIG_GROUPS = [
        ("Buffers", [
            ("default_line_buffer_m", "Default line buffer (m)", "int",
             {"min": 0, "max": 10000, "step": 5},
             "Lines without an area get this buffer when imported, so they still "
             "contribute to processing. Applied to both sides, so 30 m yields a "
             "60 m wide corridor."),
            ("default_point_buffer_m", "Default point buffer (m)", "int",
             {"min": 0, "max": 10000, "step": 5},
             "Points without an area get this buffer when imported, so they still "
             "contribute to processing. Used as a radius, so 30 m yields a "
             "60 m diameter circle."),
        ]),
        ("Tile zoom", [
            ("tiles_minzoom", "Minimum zoom level", "int",
             {"min": 0, "max": 22, "step": 1},
             "Lowest zoom level rendered into the map tiles (smaller = more "
             "zoomed out, fewer tiles)."),
            ("tiles_maxzoom", "Maximum zoom level", "int",
             {"min": 0, "max": 22, "step": 1},
             "Highest zoom level rendered. Each extra level roughly quadruples "
             "tile count, processing time, and disk size."),
        ]),
        ("Lines", [
            ("segment_width", "Segment width (m)", "int",
             {"min": 1, "max": 100000, "step": 50},
             "Cross-line buffer used when intersecting segments with assets. "
             "Wider = thicker corridor."),
            ("segment_length", "Segment length (m)", "int",
             {"min": 1, "max": 100000, "step": 50},
             "How far apart cuts are made along the line. Shorter = more, "
             "finer segments (and more processing)."),
        ]),
        # Atlas page sizing (atlas_lon_size_km / atlas_lat_size_km /
        # atlas_overlap_percent) is configured in the Atlas tool (Workflows →
        # Atlas), which already reads/writes these keys — kept off this tab so the
        # three remaining columns can widen and leave room for the AI box on top.
    ]

    def _build_config_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self._config_status_label = QLabel("")
        self._config_status_label.setProperty("role", "muted")
        self._config_status_label.setWordWrap(True)
        layout.addWidget(self._config_status_label)

        # Workspace location — where all input/output/config actually lives.
        layout.addWidget(self._build_workspace_box())

        # AI connection — a single box on top spanning the three setting columns.
        layout.addWidget(self._build_ai_connection_box())

        # One QGroupBox per domain, side by side. Each box stacks its fields
        # vertically; inputs sit at their natural width (left-aligned, no stretch).
        cols_host = QWidget()
        cols = QHBoxLayout(cols_host)
        cols.setContentsMargins(0, 0, 0, 0)
        cols.setSpacing(10)

        self._config_widgets: dict = {}  # key -> (widget, kind, opts)
        for group_title, fields in self._CONFIG_GROUPS:
            box = QGroupBox(group_title)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(10, 8, 10, 10)
            box_layout.setSpacing(10)

            for key, label, kind, opts, help_text in fields:
                field_label = QLabel(label)
                field_label.setStyleSheet("font-weight: 600;")
                box_layout.addWidget(field_label)

                widget = self._make_config_widget(kind, opts)
                widget.setToolTip(help_text)
                # Keep input widgets at their natural width — values here are
                # rarely more than a few digits, so a 110 px cap reads cleanly
                # without empty padding.
                widget.setMaximumWidth(110)
                widget.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
                box_layout.addWidget(widget, alignment=Qt.AlignLeft)

                help_label = QLabel(help_text)
                help_label.setWordWrap(True)
                help_label.setProperty("role", "muted")
                help_label.setStyleSheet("font-size: 11px;")
                box_layout.addWidget(help_label)

                self._config_widgets[key] = (widget, kind, opts)

            box_layout.addStretch()
            cols.addWidget(box, 1)  # stretch so the three columns widen evenly

        layout.addWidget(cols_host)
        layout.addStretch()

        # Button row: Tune processing | Open settings file (advanced) | spacer | Reload | Save all
        btn_row = QHBoxLayout()
        tune_btn = QPushButton("Tune processing…")
        tune_btn.setToolTip(
            "Compare current processing settings against values derived from "
            "this computer's CPU and RAM, and apply the recommended values."
        )
        tune_btn.clicked.connect(self._open_tune_processing)
        btn_row.addWidget(tune_btn)

        open_btn = QPushButton("Open settings file (advanced)…")
        open_btn.setToolTip(
            "Open the underlying settings file in your operating system's "
            "default text editor. Only needed for power users who want to "
            "change a setting that is not exposed on this tab."
        )
        open_btn.clicked.connect(self._open_config_file_externally)
        btn_row.addWidget(open_btn)

        btn_row.addStretch()
        reload_btn = QPushButton("Reload")
        reload_btn.setToolTip("Discard unsaved edits and re-read the saved values.")
        reload_btn.clicked.connect(self._on_config_reload_clicked)
        btn_row.addWidget(reload_btn)
        save_btn = QPushButton("Save all")
        save_btn.setProperty("role", "primary")
        save_btn.setToolTip("Apply all edited values.")
        save_btn.clicked.connect(self._save_config_editor)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

        self._tabs.addTab(self._scrolling(tab), "Config")
        self._load_config_editor()

    # ------------------------------------------------------------------
    # Workspace location
    # ------------------------------------------------------------------
    def _build_workspace_box(self):
        """Config-tab box that shows where MESA stores its data and lets the user
        move it. Installed builds keep the workspace under <Documents>/MESA (so
        the app dir stays read-only and signed); running from source it is fixed
        to the project folder, so the Move button is disabled there."""
        box = QGroupBox("Workspace (data location)")
        grid = QGridLayout(box)
        grid.setContentsMargins(10, 8, 10, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)

        intro = QLabel(
            "MESA keeps your <b>input</b>, <b>output</b>, settings and reports in the "
            "folder below. It is created automatically on first run and is kept "
            "separate from the application so upgrades never touch your data.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #6a5533; font-size: 10px;")
        grid.addWidget(intro, 0, 0, 1, 3)

        grid.addWidget(QLabel("Location:"), 1, 0, Qt.AlignRight)
        self._workspace_path_field = QLineEdit(os.path.abspath(original_working_directory))
        self._workspace_path_field.setReadOnly(True)
        self._workspace_path_field.setCursorPosition(0)
        grid.addWidget(self._workspace_path_field, 1, 1)

        open_btn = QPushButton("Open folder")
        open_btn.setToolTip("Open the workspace folder in your file manager.")
        open_btn.clicked.connect(self._open_workspace_folder)
        grid.addWidget(open_btn, 1, 2)

        move_btn = QPushButton("Move workspace…")
        move_btn.setToolTip(
            "Move all MESA data to another location. MESA closes afterwards; "
            "reopen it to continue at the new location.")
        move_btn.clicked.connect(self._relocate_workspace)
        grid.addWidget(move_btn, 2, 2)

        if not getattr(sys, "frozen", False):
            move_btn.setEnabled(False)
            note = QLabel("Running from source — the workspace is fixed to the project folder.")
            note.setProperty("role", "muted")
            note.setWordWrap(True)
            grid.addWidget(note, 2, 0, 1, 2)

        grid.setColumnStretch(1, 1)
        return box

    def _open_workspace_folder(self):
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(original_working_directory)))
        except Exception as e:
            self._config_status_label.setText(f"Could not open workspace folder: {e}")

    def _relocate_workspace(self):
        """Move the whole workspace to a user-chosen folder, then restart. Refuses
        to write into a non-empty target so an existing workspace can never be
        overwritten. Falls back to a copy if the live folder cannot be moved
        (e.g. an open file handle); the pointer is only written once the data is
        safely in place."""
        if not getattr(sys, "frozen", False):
            return
        cur = os.path.abspath(original_working_directory)
        parent = QFileDialog.getExistingDirectory(
            self, "Choose a folder to hold the MESA workspace",
            os.path.dirname(cur))
        if not parent:
            return
        target = os.path.join(parent, "MESA")
        if os.path.abspath(target) == cur:
            QMessageBox.information(self, "Workspace", "That is already the current location.")
            return
        if os.path.isdir(target) and os.listdir(target):
            QMessageBox.warning(
                self, "Workspace",
                f"{target}\n\nalready exists and is not empty. Choose a different "
                "folder — MESA never writes into an existing workspace, to avoid "
                "overwriting data.")
            return
        if QMessageBox.question(
                self, "Move workspace",
                f"Move your MESA data\n\nfrom:  {cur}\nto:      {target}\n\n"
                "MESA will close afterwards; reopen it to use the new location.",
                QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Ok:
            return

        copied_only = False
        try:
            os.makedirs(parent, exist_ok=True)
            shutil.move(cur, target)
        except Exception:
            try:
                shutil.copytree(cur, target)
                copied_only = True
            except Exception as e:
                QMessageBox.critical(self, "Workspace", f"Could not move the workspace:\n{e}")
                return
        try:
            _write_workspace_pointer(target)
        except Exception as e:
            QMessageBox.critical(
                self, "Workspace",
                f"Your data was placed at:\n{target}\n\nbut the new location could "
                f"not be saved:\n{e}\n\nMESA may still open the old location.")
            return

        tail = ("\n\nThe original folder was copied, not moved — delete it once you have "
                f"confirmed everything works:\n{cur}") if copied_only else ""
        QMessageBox.information(
            self, "Workspace moved",
            f"Your workspace is now at:\n{target}\n\nMESA will close now. "
            f"Reopen it to continue.{tail}")
        self.close()

    def _maybe_show_workspace_notice(self):
        """Once, on first run or after an upgrade migration, tell the user where
        their data now lives. Installed builds only — from source the location
        never changes, so there is nothing to announce."""
        if not getattr(sys, "frozen", False):
            return
        loc = os.path.abspath(original_working_directory)
        if _ws_migrated_from:
            QMessageBox.information(
                self, "Workspace moved to your Documents",
                f"Your existing MESA data has been moved into:\n\n{loc}\n\n"
                "Keeping it here (separate from the application) means future "
                "upgrades never touch your data. You can move it elsewhere under "
                "the Config tab.")
        elif _ws_archived_to:
            QMessageBox.information(
                self, "A new, empty project",
                f"MESA now works in a new, empty data folder:\n\n{loc}\n\n"
                f"Your earlier data is kept in:\n\n{_ws_archived_to}")
        elif _ws_first_run and not _ws_asked:
            QMessageBox.information(
                self, "Welcome to MESA",
                f"MESA stores your input, output and settings in:\n\n{loc}\n\n"
                "You can open or move this folder any time under the Config tab.")

    def _build_ai_connection_box(self):
        """Top box on the Config tab (spans the three setting columns). Configures
        the AI *connection* used to generate plain-language descriptions: a cloud
        provider with an access token, or a local Ollama server. The token is
        stored only in secrets/ai_connection.parquet — outside output/ (survives
        "Clear output") and excluded from backups unless opted in. Whether the
        descriptions actually run is chosen per pass in Classification setup."""
        box = QGroupBox("AI connection")
        grid = QGridLayout(box)
        grid.setContentsMargins(10, 8, 10, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)

        intro = QLabel(
            "Optional. Connect an AI backend for plain-language descriptions "
            "(e.g. Classification class summaries). The access token is stored only "
            "in <b>secrets/</b> — it survives “Clear output” and is left out of "
            "packages unless you tick “Include AI token” when creating one.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #6a5533; font-size: 10px;")
        grid.addWidget(intro, 0, 0, 1, 5)

        # Row 1: Provider + Access token + Delete (button inline to save height).
        grid.addWidget(QLabel("Provider:"), 1, 0, Qt.AlignRight)
        self._ai_provider = QComboBox()
        self._ai_provider.addItem("OpenAI (cloud, token)", userData="openai")
        self._ai_provider.addItem("Ollama (local server)", userData="ollama")
        self._ai_provider.currentIndexChanged.connect(self._ai_provider_changed)
        grid.addWidget(self._ai_provider, 1, 1)
        self._ai_token_label = QLabel("Access token:")
        grid.addWidget(self._ai_token_label, 1, 2, Qt.AlignRight)
        self._ai_token = QLineEdit()
        self._ai_token.setEchoMode(QLineEdit.Password)
        self._ai_token.setPlaceholderText("paste API token")
        grid.addWidget(self._ai_token, 1, 3)
        self._ai_delete_btn = QPushButton("Delete token")
        self._ai_delete_btn.setProperty("role", "danger")
        self._ai_delete_btn.setToolTip("Remove the stored token from secrets/.")
        self._ai_delete_btn.clicked.connect(self._delete_ai_token)
        grid.addWidget(self._ai_delete_btn, 1, 4)

        # Row 2: Ollama URL + Model + Save (button inline on the URL row).
        self._ai_ollama_url_label = QLabel("Ollama URL:")
        grid.addWidget(self._ai_ollama_url_label, 2, 0, Qt.AlignRight)
        self._ai_ollama_url = QLineEdit()
        self._ai_ollama_url.setPlaceholderText("http://localhost:11434/api/generate")
        grid.addWidget(self._ai_ollama_url, 2, 1)
        self._ai_ollama_model_label = QLabel("Model:")
        grid.addWidget(self._ai_ollama_model_label, 2, 2, Qt.AlignRight)
        self._ai_ollama_model = QLineEdit()
        self._ai_ollama_model.setPlaceholderText("mistral")
        grid.addWidget(self._ai_ollama_model, 2, 3)
        save_btn = QPushButton("Save AI connection")
        save_btn.setProperty("role", "primary")
        save_btn.clicked.connect(self._save_ai_connection)
        grid.addWidget(save_btn, 2, 4)

        self._ai_status = QLabel("")
        self._ai_status.setProperty("role", "muted")
        self._ai_status.setWordWrap(True)
        grid.addWidget(self._ai_status, 3, 0, 1, 5)

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self._load_ai_connection()
        return box

    def _ai_provider_changed(self, *args):
        is_openai = (self._ai_provider.currentData() == "openai")
        for w in (self._ai_token_label, self._ai_token, self._ai_delete_btn):
            w.setEnabled(is_openai)
        for w in (self._ai_ollama_url_label, self._ai_ollama_url,
                  self._ai_ollama_model_label, self._ai_ollama_model):
            w.setEnabled(not is_openai)

    def _load_ai_connection(self):
        s = read_ai_connection(original_working_directory)
        prov = (s.get("provider") or "openai").strip().lower()
        idx = self._ai_provider.findData(prov)
        self._ai_provider.setCurrentIndex(idx if idx >= 0 else 0)
        self._ai_token.setText(s.get("openai_token", "") or "")
        self._ai_ollama_url.setText(s.get("ollama_url", "") or "")
        self._ai_ollama_model.setText(s.get("ollama_model", "") or "")
        self._ai_provider_changed()
        self._ai_saved = self._ai_values()

    def _ai_values(self) -> dict:
        return {
            "provider": self._ai_provider.currentData() or "openai",
            "openai_token": self._ai_token.text().strip(),
            "ollama_url": self._ai_ollama_url.text().strip(),
            "ollama_model": self._ai_ollama_model.text().strip(),
        }

    def _save_ai_connection(self) -> bool:
        settings = self._ai_values()
        try:
            write_ai_connection(original_working_directory, settings)
            self._ai_status.setText("AI connection saved to secrets/.")
            self._ai_saved = settings
            return True
        except Exception as e:
            self._ai_status.setText(f"Could not save AI connection: {e}")
            return False

    def _delete_ai_token(self):
        if QMessageBox.question(
                self, "Delete token",
                "Remove the stored API token from secrets/?\n\n"
                "AI features stop working until a new token is saved.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        s = read_ai_connection(original_working_directory)
        s["openai_token"] = ""
        try:
            write_ai_connection(original_working_directory, s)
            self._ai_token.clear()
            self._ai_saved = {**getattr(self, "_ai_saved", {}), "openai_token": ""}
            self._ai_status.setText("Token deleted from secrets/.")
        except Exception as e:
            self._ai_status.setText(f"Could not delete token: {e}")

    def _make_config_widget(self, kind, opts):
        if kind == "int":
            sb = QSpinBox()
            sb.setRange(int(opts.get("min", 0)), int(opts.get("max", 1_000_000_000)))
            if "step" in opts:
                sb.setSingleStep(int(opts["step"]))
            sb.setGroupSeparatorShown(True)
            return sb
        if kind == "float":
            dsb = QDoubleSpinBox()
            dsb.setRange(float(opts.get("min", 0.0)), float(opts.get("max", 1e9)))
            dsb.setDecimals(int(opts.get("decimals", 2)))
            if "step" in opts:
                dsb.setSingleStep(float(opts["step"]))
            return dsb
        if kind == "choice":
            cb = QComboBox()
            cb.addItems([str(c) for c in opts.get("choices", [])])
            return cb
        # fallback: free-form text
        return QLineEdit()

    def _config_widget_value(self, widget, kind):
        if kind == "int":
            return str(int(widget.value()))
        if kind == "float":
            return str(float(widget.value()))
        if kind == "choice":
            return widget.currentText()
        return widget.text()

    def _config_widget_set(self, widget, kind, raw_value):
        if raw_value is None:
            return
        s = str(raw_value).strip()
        try:
            if kind == "int":
                widget.setValue(int(float(s)))
            elif kind == "float":
                widget.setValue(float(s))
            elif kind == "choice":
                idx = widget.findText(s)
                if idx >= 0:
                    widget.setCurrentIndex(idx)
                else:
                    widget.addItem(s)
                    widget.setCurrentText(s)
            else:
                widget.setText(s)
        except (TypeError, ValueError):
            # Out-of-range or unparseable value in config.ini — leave widget at
            # its default and surface in the status line on next save.
            pass

    def _load_config_editor(self):
        try:
            cfg = configparser.ConfigParser(inline_comment_prefixes=(';', '#'), strict=False)
            cfg.read(config_file, encoding="utf-8")
            for key, (widget, kind, _opts) in self._config_widgets.items():
                if cfg.has_option("DEFAULT", key):
                    self._config_widget_set(widget, kind, cfg.get("DEFAULT", key))
            self._config_status_label.clear()
            self._config_saved = self._config_values()
        except Exception as e:
            self._config_status_label.setText(f"Could not load settings: {e}")

    def _config_values(self) -> dict:
        return {key: self._config_widget_value(widget, kind)
                for key, (widget, kind, _opts) in self._config_widgets.items()}

    def _config_apply_external(self, updates: dict) -> None:
        """Show keys another window (Tune) just wrote to config.ini, keeping other unsaved edits."""
        for key, value in updates.items():
            entry = self._config_widgets.get(key)
            if entry is None:
                continue
            widget, kind, _opts = entry
            self._config_widget_set(widget, kind, str(value))
            if hasattr(self, "_config_saved"):
                self._config_saved[key] = self._config_widget_value(widget, kind)

    def _on_config_reload_clicked(self):
        from ui_style import confirm_unsaved
        if (self._config_values() == getattr(self, "_config_saved", None)
                or confirm_unsaved(self, "the Config tab", self._save_config_editor)):
            self._load_config_editor()

    def _save_config_editor(self) -> bool:
        try:
            updates = self._config_values()
            self._update_default_keys_preserve_comments(config_file, updates)
            self._config_status_label.setText("All changes saved.")
            log_to_logfile(f"Config tab saved {len(updates)} settings")
            self._config_saved = updates
            return True
        except Exception as e:
            self._config_status_label.setText(f"Could not save changes: {e}")
            log_to_logfile(f"Config save error: {e}")
            return False

    def _unsaved_sections(self) -> list[tuple]:
        """(name, save_fn) for each main-window section whose fields differ from the last load/save."""
        dirty = []
        if hasattr(self, "_welcome_saved") and self._welcome_values() != self._welcome_saved:
            dirty.append(("Welcome", self._save_project_info))
        if hasattr(self, "_config_saved") and self._config_values() != self._config_saved:
            dirty.append(("Config", self._save_config_editor))
        if hasattr(self, "_ai_saved") and self._ai_values() != self._ai_saved:
            dirty.append(("AI connection", self._save_ai_connection))
        return dirty

    def closeEvent(self, event):
        from ui_style import confirm_unsaved
        dirty = self._unsaved_sections()
        if dirty:
            names = ", ".join(name for name, _save in dirty)
            if not confirm_unsaved(self, names, lambda: all(save() for _name, save in dirty)):
                event.ignore()
                return
        super().closeEvent(event)

    def _open_config_file_externally(self):
        try:
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(config_file))
            if not opened:
                self._config_status_label.setText(
                    f"Could not open {config_file} via the system default editor."
                )
        except Exception as e:
            self._config_status_label.setText(f"Error opening config: {e}")

    def _open_demo_readme(self, readme_path) -> None:
        """Open a restored package's description in the system text viewer."""
        try:
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(readme_path)))
            if not opened:
                self._manage_status.setText(
                    f"Could not open {readme_path} via the system default viewer."
                )
        except Exception as e:
            self._manage_status.setText(f"Error opening package description: {e}")

    def _open_tune_processing(self):
        """Show the standalone Tune processing window (lazily constructed)."""
        win = getattr(self, "_tune_window", None)
        if win is None:
            self._tune_window = TuneProcessingWindow(self)
            self._tune_window.setAttribute(Qt.WA_DeleteOnClose, False)
            win = self._tune_window
        win.show()
        win.raise_()
        win.activateWindow()

    # ---- Tab 5: Manage data ----
    def _build_manage_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        intro = QLabel(
            "Store, restore and clean up your project data."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._manage_status = QLabel("")
        self._manage_status.setProperty("role", "muted")
        self._manage_status.setWordWrap(True)
        layout.addWidget(self._manage_status)

        # --- Backup section ---
        backup_group = QGroupBox("Store and restore data")
        backup_layout = QVBoxLayout(backup_group)
        backup_layout.setSpacing(8)

        backup_intro = QLabel(
            "A MESA package is a single ZIP file holding exactly one project: "
            "all imported data (input/), processed results (output/), and the "
            "configuration (config.ini). Store one before major changes, or to move a "
            "project to another computer.\n\n"
            "Restoring reads a package back in and replaces the current project "
            "entirely — one you stored yourself, a demo package, or an export from "
            "MESA server. The existing input/, output/, and config.ini are removed and "
            "replaced with the contents of the selected ZIP."
        )
        backup_intro.setWordWrap(True)
        backup_intro.setStyleSheet("color: #6a5533; font-size: 10px;")
        backup_layout.addWidget(backup_intro)

        backup_btn_row = QHBoxLayout()
        backup_btn_row.setSpacing(10)
        create_btn = QPushButton("Store data")
        create_btn.setProperty("role", "primary")
        create_btn.setFixedWidth(160)
        create_btn.clicked.connect(self._do_backup)
        backup_btn_row.addWidget(create_btn)

        restore_btn = QPushButton("Restore data")
        restore_btn.setProperty("role", "danger")
        restore_btn.setFixedWidth(160)
        restore_btn.clicked.connect(self._do_restore)
        backup_btn_row.addWidget(restore_btn)
        backup_btn_row.addStretch()
        backup_layout.addLayout(backup_btn_row)

        layout.addWidget(backup_group)

        # --- Clear output section ---
        clear_group = QGroupBox("Clear data")
        clear_layout = QVBoxLayout(clear_group)
        clear_layout.setSpacing(8)

        clear_intro = QLabel(
            "<b>Clear output</b> removes everything in the output/ folder: the tables "
            "MESA made when it imported your files, and all results. Your source files "
            "in input/ and your settings are kept. Afterwards, import the assets again "
            "under Workflows, Assets, and run Process.<br><br>"
            "<b>Delete all data</b> additionally empties the source folders "
            "input/asset, input/geocode, input/lines and input/images, leaving an "
            "empty project. config.ini and input/settings.xlsx are kept, so the "
            "project keeps its settings. To start over afterwards, restore a package "
            "with Restore data above, or add your own files under Workflows, Assets."
        )
        clear_intro.setWordWrap(True)
        clear_intro.setStyleSheet("color: #6a5533; font-size: 10px;")
        clear_layout.addWidget(clear_intro)

        clear_btn_row = QHBoxLayout()
        clear_btn_row.setSpacing(10)
        clear_btn = QPushButton("Clear output")
        clear_btn.setProperty("role", "danger")
        clear_btn.setFixedWidth(160)
        clear_btn.clicked.connect(self._do_clear_output)
        clear_btn_row.addWidget(clear_btn)

        delete_all_btn = QPushButton("Delete all data")
        delete_all_btn.setProperty("role", "danger")
        delete_all_btn.setFixedWidth(160)
        delete_all_btn.setToolTip("Empty both input/ and output/ — the project keeps its configuration.")
        delete_all_btn.clicked.connect(self._do_delete_all_data)
        clear_btn_row.addWidget(delete_all_btn)

        clear_btn_row.addStretch()
        clear_layout.addLayout(clear_btn_row)

        layout.addWidget(clear_group)

        # --- Publish to GeoNode section ---
        geonode_group = QGroupBox("Publish to GeoNode")
        geonode_layout = QVBoxLayout(geonode_group)
        geonode_layout.setSpacing(8)

        geonode_intro = QLabel(
            "Push selected MESA layers to a GeoNode server so they can be "
            "browsed, styled, and combined with other layers in a shared "
            "spatial data infrastructure. The popup lets you point at a "
            "GeoNode instance, save credentials, choose which layers to "
            "publish (geocode groups, segmentation levels, assets and "
            "supporting tables), and get a map and a dashboard per group.\n\n"
            "Existing layers with the same name are detected before upload "
            "so you can either replace or skip them per layer; partial runs "
            "and cancellation are supported. Use this when you want to "
            "share the analysis output beyond the local project folder."
        )
        geonode_intro.setWordWrap(True)
        geonode_intro.setStyleSheet("color: #6a5533; font-size: 10px;")
        geonode_layout.addWidget(geonode_intro)

        geonode_btn_row = QHBoxLayout()
        geonode_btn = QPushButton("Publish")
        geonode_btn.setProperty("role", "primary")
        geonode_btn.setFixedWidth(160)
        geonode_btn.clicked.connect(self._open_geonode_publisher)
        geonode_btn_row.addWidget(geonode_btn)
        geonode_btn_row.addStretch()
        geonode_layout.addLayout(geonode_btn_row)

        layout.addWidget(geonode_group)

        layout.addStretch()
        self._tabs.addTab(self._scrolling(tab), "Manage data")

    def _make_archive_progress_dialog(self, title: str, action_word: str):
        """Custom backup/restore dialog with the action button centered
        below the progress bar. See _ArchiveProgressDialog."""
        return _ArchiveProgressDialog(self, title, action_word)

    def _finalize_archive_dialog(self, progress, label_text: str,
                                 *, success: bool,
                                 extra_button: tuple[str, object] | None = None) -> None:
        progress.finalize(label_text, success=success, extra_button=extra_button)

    def _ask_backup_options(self):
        """Show a small modal dialog with backup options.

        Returns (include_databases: bool, include_tiles: bool,
        include_reports: bool, compression_kind: str, include_ai_token: bool)
        or None if the user cancelled.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle("Options")
        dlg.setModal(True)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(10)

        intro = QLabel(
            "Choose what to include in the package and how to compress it."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # Input data is the source of a project and is always included.
        input_cb = QCheckBox("Input data (input/, config.ini) — always included")
        input_cb.setChecked(True)
        input_cb.setEnabled(False)
        layout.addWidget(input_cb)

        out_label = QLabel("Output data:")
        layout.addWidget(out_label)

        out_box = QVBoxLayout()
        out_box.setContentsMargins(18, 0, 0, 0)
        out_box.setSpacing(6)
        db_cb = QCheckBox("Processed databases (output/geoparquet/, segmentation)")
        db_cb.setChecked(True)
        out_box.addWidget(db_cb)
        tiles_cb = QCheckBox("Tiles (output/mbtiles/)")
        tiles_cb.setChecked(True)
        out_box.addWidget(tiles_cb)
        reports_cb = QCheckBox("Reports (output/reports/)")
        reports_cb.setChecked(True)
        out_box.addWidget(reports_cb)
        layout.addLayout(out_box)

        out_hint = QLabel(
            "Tiles are large (often gigabytes) and regenerable from tbl_flat — "
            "untick them for a small package. The downloaded basemap cache "
            "(output/cache/) is never included."
        )
        out_hint.setWordWrap(True)
        out_hint.setStyleSheet("color: #6a5533; font-size: 10px;")
        layout.addWidget(out_hint)

        layout.addSpacing(4)

        fmt_label = QLabel("Compression:")
        layout.addWidget(fmt_label)
        fmt_combo = QComboBox()
        fmt_combo.addItem("Compatible (.zip, DEFLATE)", userData="deflate")
        fmt_combo.addItem("Smaller (.zip, LZMA)", userData="lzma")
        layout.addWidget(fmt_combo)
        fmt_hint = QLabel(
            "LZMA produces a ~30-40% smaller package on text + parquet data. "
            "Modern unzip tools (7-Zip on Windows, macOS, Linux) open it. "
            "Windows Explorer's built-in Extract does NOT — pick Compatible "
            "if recipients only have that."
        )
        fmt_hint.setWordWrap(True)
        fmt_hint.setStyleSheet("color: #6a5533; font-size: 10px;")
        layout.addWidget(fmt_hint)

        layout.addSpacing(4)
        ai_token_cb = QCheckBox("Include AI token (secrets/)")
        ai_token_cb.setChecked(False)
        ai_token_hint = QLabel(
            "Off by default: your AI access token is stripped from the package. "
            "Tick only if the recipient should inherit your token."
        )
        ai_token_hint.setWordWrap(True)
        ai_token_hint.setStyleSheet("color: #6a5533; font-size: 10px;")
        layout.addWidget(ai_token_cb)
        layout.addWidget(ai_token_hint)

        layout.addStretch()

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        ok_btn = QPushButton("Continue…")
        ok_btn.setProperty("role", "primary")
        ok_btn.setDefault(True)
        cancel_btn.clicked.connect(dlg.reject)
        ok_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

        dlg.resize(420, dlg.sizeHint().height())
        if dlg.exec() != QDialog.Accepted:
            return None
        return (bool(db_cb.isChecked()), bool(tiles_cb.isChecked()),
                bool(reports_cb.isChecked()), str(fmt_combo.currentData()),
                bool(ai_token_cb.isChecked()))

    def _do_backup(self):
        # Step 1: collect options (tiles + compression) before asking where to save.
        opts = self._ask_backup_options()
        if opts is None:
            return  # user cancelled
        (include_databases, include_tiles, include_reports,
         compression_kind, include_ai_token) = opts

        # Step 2: file dialog for save path.
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        default_name = f"mesa_package_{ts}.zip"
        default_path = os.path.join(original_working_directory, default_name)
        chosen_path, _ = QFileDialog.getSaveFileName(
            self,
            "Store package as",
            default_path,
            "ZIP files (*.zip);;All files (*.*)",
        )
        if not chosen_path:
            return
        if not chosen_path.lower().endswith(".zip"):
            chosen_path += ".zip"

        # The backup runs on a worker thread so the GUI (and macOS Finder
        # previews of the growing .zip) stays responsive. LZMA in particular
        # can take many seconds per file on the GUI thread.
        progress = self._make_archive_progress_dialog(
            "Storing data", "Exporting"
        )
        progress.show()

        # CRITICAL: store the signal bridge on self, NOT as a local. If left
        # local, the QObject is GC'd the moment the worker thread exits, and
        # the queued finished/failed signal is silently dropped — the dialog
        # then sits at 100% with no terminal-state transition. See
        # learning.md / memory feedback_pyside6_signal_lifetime.
        self._backup_signals = _BackupSignals()
        signals = self._backup_signals

        def _on_progress(current: int, total: int, arcname: str) -> None:
            if progress.maximum() != total:
                progress.setRange(0, total)
            progress.setValue(current)
            leaf = arcname.rsplit("/", 1)[-1]
            progress.setLabelText(
                f"Packing file {current:,} of {total:,}…\n{leaf}"
            )

        def _on_finished(result_path: str) -> None:
            fname = os.path.basename(result_path) if result_path else "package"
            fdir = os.path.dirname(result_path) if result_path else ""
            try:
                size_mb = os.path.getsize(result_path) / (1024 * 1024)
                size_str = f"  ·  {size_mb:.1f} MB"
            except Exception:
                size_str = ""
            self._manage_status.setText(f"Package stored: {result_path}")
            progress.setWindowTitle("Data stored")
            self._finalize_archive_dialog(
                progress,
                f"Package stored successfully.{size_str}\n\n"
                f"File: {fname}\nLocation: {fdir}",
                success=True,
            )

        def _on_failed(error_msg: str) -> None:
            self._manage_status.setText(f"Storing failed: {error_msg}")
            progress.setWindowTitle("Storing failed")
            self._finalize_archive_dialog(
                progress,
                f"Storing failed.\n\n{error_msg}",
                success=False,
            )

        signals.progress.connect(_on_progress)
        signals.finished.connect(_on_finished)
        signals.failed.connect(_on_failed)

        def _worker():
            try:
                result_path = create_backup_archive(
                    original_working_directory, chosen_path,
                    include_databases=include_databases,
                    include_tiles=include_tiles,
                    include_reports=include_reports,
                    compression_kind=compression_kind,
                    include_ai_token=include_ai_token,
                    progress_cb=lambda i, n, a: signals.progress.emit(i, n, a),
                )
                signals.finished.emit(result_path)
            except Exception as e:
                signals.failed.emit(str(e))

        self._backup_worker_thread = threading.Thread(target=_worker, daemon=True)
        progress.set_worker_thread(self._backup_worker_thread)
        self._backup_worker_thread.start()

    def _do_restore(self):
        zip_path, _ = QFileDialog.getOpenFileName(
            self, "Select MESA package",
            original_working_directory,
            "ZIP files (*.zip);;All files (*.*)",
        )
        if not zip_path:
            return

        # Version-aware restore. An older backup's schema is compatible with the
        # current reader (columns are a superset), but its *values* predate this
        # version's fixes, so offer to regenerate. See learning.md "Opening old
        # backups in a newer MESA".
        try:
            cur_ver = _read_config_mesa_version(
                (Path(original_working_directory) / "config.ini").read_text(encoding="utf-8")
            ) or ""
        except Exception:
            cur_ver = ""
        arch_ver = _archive_mesa_version(zip_path)
        restore_mode = "as_is"
        stamp_ver = None

        if arch_ver and cur_ver and _version_is_older(arch_ver, cur_ver):
            has_output = _archive_has_geoparquet_output(zip_path)
            if not has_output:
                # Input-only backup: there are no stored results to keep, so
                # re-import is the only path.
                confirm = QMessageBox.question(
                    self, "Older package — re-import",
                    f"This package was made with MESA {arch_ver}; you are running {cur_ver}.\n\n"
                    "It contains source data only (no processed results), so MESA will restore "
                    "the inputs and mark them current. Run Process afterwards to generate results "
                    "in this version.\n\n"
                    "This replaces current input/, output/ and config.ini. Continue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if confirm != QMessageBox.Yes:
                    return
                restore_mode, stamp_ver = "reimport", cur_ver
            else:
                box = QMessageBox(self)
                box.setWindowTitle("Older MESA package")
                box.setIcon(QMessageBox.Question)
                box.setText(
                    f"This package was made with MESA {arch_ver}; you are running {cur_ver}.\n\n"
                    "How do you want to open it?"
                )
                box.setInformativeText(
                    "Re-import from inputs (recommended): restore the source data and regenerate "
                    "results in the current version — you run Process afterwards. Slower, but the "
                    "numbers reflect this version's fixes.\n\n"
                    "Upgrade in place: keep the stored results and mark them current. Fast, but "
                    "the values were computed by MESA " + str(arch_ver) + " and may predate fixes.\n\n"
                    "Either way this replaces current input/, output/ and config.ini."
                )
                b_reimport = box.addButton("Re-import from inputs", QMessageBox.AcceptRole)
                box.addButton("Upgrade in place", QMessageBox.DestructiveRole)
                b_cancel = box.addButton(QMessageBox.Cancel)
                box.setDefaultButton(b_reimport)
                box.exec()
                clicked = box.clickedButton()
                if clicked is b_cancel or clicked is None:
                    return
                if clicked is b_reimport:
                    restore_mode, stamp_ver = "reimport", cur_ver
                else:
                    restore_mode, stamp_ver = "upgrade", cur_ver
            log_to_logfile(
                f"Restore: archive MESA {arch_ver} < running {cur_ver}; "
                f"operator chose mode={restore_mode}."
            )
        else:
            confirm = QMessageBox.question(
                self, "Confirm restore",
                "Restoring a package replaces the current project: input/, output/, and "
                "config.ini are deleted and replaced.\n\n"
                "Do you want to continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if confirm != QMessageBox.Yes:
                return

        progress = self._make_archive_progress_dialog(
            "Restore in progress", "Importing"
        )
        progress.show()

        # See _do_backup: keep the signal bridge on self so it survives worker exit.
        self._restore_signals = _BackupSignals()
        signals = self._restore_signals

        def _on_progress(current: int, total: int, member: str) -> None:
            if progress.maximum() != total:
                progress.setRange(0, total)
            progress.setValue(current)
            leaf = member.rsplit("/", 1)[-1]
            progress.setLabelText(
                f"Restoring file {current:,} of {total:,}…\n{leaf}"
            )

        def _on_finished(_unused: str) -> None:
            self._manage_status.setText(f"Package restored: {zip_path}")
            progress.setWindowTitle("Restore complete")
            # Demo packages describe themselves; ordinary projects have no such file,
            # so nothing extra appears for a normal restore. restore_backup_archive
            # drops any stale copy first, so this can only be THIS archive's readme.
            readme = Path(original_working_directory) / DEMO_README_MEMBER
            text = f"Package restored successfully.\n\nFrom: {zip_path}"
            # A package with input data only cannot go straight to Process: nothing is
            # imported yet. Say what comes first; demo packages are all of this kind.
            no_results = not os.path.isfile(
                os.path.join(original_working_directory, "output", "geoparquet", "tbl_flat.parquet"))
            next_steps = ("\n\nThis project has input data only. Before Process can run:\n"
                          "  1. Assets: Import assets from folder\n"
                          "  2. Parameters: Load from Excel (reads input/settings.xlsx)\n"
                          "  3. Geocodes: Build mosaic\n"
                          "Then run Process.")
            if restore_mode == "reimport":
                text += ("\n\nSource data restored and marked as MESA " + str(stamp_ver) +
                         ". There are no results yet in this version.") + next_steps
            elif no_results:
                text += next_steps
            elif restore_mode == "upgrade":
                text += ("\n\nMarked as MESA " + str(stamp_ver) + ", keeping the stored results. "
                         "Those numbers were computed by MESA " + str(arch_ver) +
                         "; re-import (restore again, choose Re-import) for this version's fixes.")
            extra = None
            if readme.is_file():
                text += ("\n\nThis package includes a description (sources, credits "
                         "and how its data is put together).")
                extra = ("Open description", lambda: self._open_demo_readme(readme))
            self._finalize_archive_dialog(
                progress, text, success=True, extra_button=extra,
            )
            try:
                self._refresh_status_tab()
            except Exception:
                pass

        def _on_failed(error_msg: str) -> None:
            self._manage_status.setText(f"Restore failed: {error_msg}")
            progress.setWindowTitle("Restore failed")
            self._finalize_archive_dialog(
                progress,
                f"Restore failed.\n\n{error_msg}",
                success=False,
            )

        signals.progress.connect(_on_progress)
        signals.finished.connect(_on_finished)
        signals.failed.connect(_on_failed)

        def _worker():
            try:
                restore_backup_archive(
                    original_working_directory, zip_path,
                    mode=restore_mode, stamp_version=stamp_ver,
                    progress_cb=lambda i, n, m: signals.progress.emit(i, n, m),
                )
                signals.finished.emit("")
            except Exception as e:
                signals.failed.emit(str(e))

        self._restore_worker_thread = threading.Thread(target=_worker, daemon=True)
        progress.set_worker_thread(self._restore_worker_thread)
        self._restore_worker_thread.start()

    @staticmethod
    def _purge_directory(directory: str, keep: tuple[str, ...] = ()) -> tuple[int, list[str], list[str]]:
        """Delete the contents of *directory*, keeping .git* entries, the files
        named in *keep* and the directory itself. Returns (removed, kept, failures)."""
        removed, kept, failed = 0, [], []
        if not os.path.isdir(directory):
            return removed, kept, failed
        keep_names = {k.lower() for k in keep}
        for name in os.listdir(directory):
            lname = name.strip().lower()
            if lname.startswith(".git") or lname == ".github" or lname in keep_names:
                kept.append(name)
                continue
            path = os.path.join(directory, name)
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                removed += 1
            except Exception as exc:
                failed.append(f"{name}: {exc}")
        return removed, kept, failed

    def _do_clear_output(self):
        output_dir = os.path.join(original_working_directory, "output")
        if not os.path.isdir(output_dir):
            QMessageBox.information(self, "Clear output",
                                    f"Output folder does not exist:\n{output_dir}")
            return
        confirm = QMessageBox.question(
            self, "Confirm clear output",
            "This permanently deletes everything in the output/ folder: the tables MESA made "
            "when it imported your files, and all results.\n\n"
            "Your source files in input/ and your settings are not affected. Afterwards you "
            "import the assets again under Workflows, Assets, and run Process.\n\n"
            "Do you want to continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        removed, kept, failed = self._purge_directory(output_dir)

        log_to_logfile(f"Clear output executed. removed={removed}, kept={len(kept)}, failed={len(failed)}")
        if failed:
            details = "\n".join(failed[:6])
            if len(failed) > 6:
                details += f"\n... and {len(failed) - 6} more"
            QMessageBox.warning(
                self, "Clear output completed with issues",
                f"Removed {removed} item(s) from output/, but {len(failed)} could not be removed:\n\n{details}",
            )
            return
        done = (f"Removed {removed} item(s) from output/." if removed
                else "The output/ folder was already empty.")
        self._manage_status.setText(done)
        QMessageBox.information(
            self, "Clear output completed",
            f"{done}\n\nYour source files in input/ and your settings are kept.\n\n"
            "To build the results again, import the assets under Workflows, Assets, "
            "and run Process.",
        )

    def _do_delete_all_data(self):
        """Empty both the source folders and output/, leaving a configured but
        empty project. config.ini and input/settings.xlsx are deliberately kept:
        they are settings, not data, and re-entering them by hand is the one
        thing an operator cannot recover from a fresh import."""
        input_dir = os.path.join(original_working_directory, "input")
        targets = [os.path.join(original_working_directory, "output")]
        targets += [os.path.join(input_dir, sub)
                    for sub in ("asset", "geocode", "lines", "images")]

        confirm = QMessageBox.question(
            self, "Confirm delete all data",
            "This will permanently delete both your source files and everything "
            "MESA has generated from them:\n\n"
            "  • input/asset, input/geocode, input/lines, input/images — emptied\n"
            "  • output/ — emptied\n\n"
            "Your configuration (config.ini) and input/settings.xlsx are kept.\n\n"
            "This cannot be undone. If you may need this project again, cancel and "
            "use “Store data” first.\n\n"
            "Do you want to continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        removed = 0
        kept: list[str] = []
        failed: list[str] = []
        for target in targets:
            # The readme.txt in each source folder says what belongs there; it is not data.
            r, k, f = self._purge_directory(
                target, keep=() if os.path.basename(target) == "output" else ("readme.txt",))
            removed += r
            kept.extend(k)
            failed.extend(f"{os.path.basename(target)}/{item}" for item in f)

        # The emptied folders survive (only their contents go), but output/ and
        # any missing input folder are re-created so the rest of MESA finds them.
        check_and_create_folders()

        log_to_logfile(f"Delete all data executed. removed={removed}, kept={len(kept)}, failed={len(failed)}")
        if failed:
            details = "\n".join(failed[:6])
            if len(failed) > 6:
                details += f"\n... and {len(failed) - 6} more"
            QMessageBox.warning(
                self, "Delete all data completed with issues",
                f"Removed {removed} item(s), but {len(failed)} could not be removed:\n\n{details}\n\n"
                "config.ini and input/settings.xlsx are kept.",
            )
        else:
            done = f"Removed {removed} item(s)." if removed else "The project was already empty."
            self._manage_status.setText(f"{done} config.ini and input/settings.xlsx are kept.")
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Information)
            box.setWindowTitle("Delete all data completed")
            box.setText(f"{done}\n\nKept: config.ini and input/settings.xlsx.")
            box.setInformativeText(
                "To start over, either restore a package with Restore data on this tab, "
                "or add your own files under Workflows, Assets.")
            restore_btn = box.addButton("Restore a package…", QMessageBox.ActionRole)
            assets_btn = box.addButton("Go to Assets", QMessageBox.ActionRole)
            close_btn = box.addButton("Close", QMessageBox.AcceptRole)
            box.setDefaultButton(close_btn)
            box.exec()
            next_step = box.clickedButton()
            choice = "restore" if next_step is restore_btn else ("assets" if next_step is assets_btn else "")
            if choice:
                # after this handler has returned and the status tab is refreshed
                QTimer.singleShot(0, lambda: self._after_delete_all(choice))
        try:
            self._refresh_status_tab()
        except Exception:
            pass

    def _after_delete_all(self, choice: str) -> None:
        """Take the user to the place the 'Delete all data' message pointed at."""
        if choice == "restore":
            self._do_restore()
        elif choice == "assets":
            for i in range(self._tabs.count()):
                if self._tabs.tabText(i).strip().lower() == "workflows":
                    self._tabs.setCurrentIndex(i)
                    break

    def _open_geonode_publisher(self):
        """Show the standalone GeoNode publish window (lazily constructed)."""
        win = getattr(self, "_geonode_window", None)
        if win is None:
            self._geonode_window = GeoNodePublishWindow(self)
            self._geonode_window.setAttribute(Qt.WA_DeleteOnClose, False)
            win = self._geonode_window
        win.show()
        win.raise_()
        win.activateWindow()

    # ---- Tab 7: About ----
    def _build_about_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        # Left column
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        # --- About MESA ---
        about_group = QGroupBox("About MESA")
        about_layout = QVBoxLayout(about_group)

        version_parts = [mesa_version_display or "MESA"]
        if packaged_build_timestamp:
            version_parts.append(f"Built: {packaged_build_timestamp}")
        about_text = QLabel("\n".join(version_parts))
        about_text.setProperty("role", "heading")
        about_text.setWordWrap(True)
        about_layout.addWidget(about_text)

        about_desc = QLabel(
            "MESA (Mapping Environmentally Sensitive Assets) is a desktop application "
            "for environmental sensitivity assessment. It guides analysts through a "
            "complete workflow: importing spatial data, configuring analysis parameters, "
            "running automated processing, and reviewing results through interactive "
            "maps and reports.\n\n"
            "The system works with GeoParquet data and produces maps, atlases, and "
            "PDF/DOCX reports. All processing is done locally on your machine \u2014 "
            "no data is uploaded to external services.\n\n"
            "MESA is built for Windows and macOS. We are sorry that there is no Linux "
            "edition."
        )
        about_desc.setWordWrap(True)
        about_layout.addWidget(about_desc)

        _ensure_code_dir_on_syspath()
        import mesa_constants as mc
        license_text = QLabel(f"{mc.COPYRIGHT_LINE}\n{mc.LICENSE_SHORT}")
        license_text.setWordWrap(True)
        about_layout.addSpacing(8)
        about_layout.addWidget(license_text)
        license_row = QHBoxLayout()
        license_btn = QPushButton("License…")
        license_btn.clicked.connect(self._open_license_dialog)
        license_row.addWidget(license_btn)
        license_row.addStretch()
        about_layout.addLayout(license_row)

        about_layout.addStretch()
        left_col.addWidget(about_group, stretch=1)

        # --- Workflow overview ---
        workflow_group = QGroupBox("How it works")
        workflow_layout = QVBoxLayout(workflow_group)

        steps_text = QLabel(
            "\u2460  Prepare data \u2014 Import assets, geocodes, lines, and atlas polygons.\n\n"
            "\u2461  Configure \u2014 Set processing parameters and define analysis groups.\n\n"
            "\u2462  Process \u2014 Run area, line, and analysis processing to generate results.\n\n"
            "\u2463  Review \u2014 Explore results on interactive maps, compare study areas, "
            "and generate reports for distribution."
        )
        steps_text.setWordWrap(True)
        steps_text.setStyleSheet("color: #4d4029; font-size: 10px; line-height: 1.5;")
        workflow_layout.addWidget(steps_text)

        workflow_layout.addStretch()
        left_col.addWidget(workflow_group, stretch=1)

        layout.addLayout(left_col, stretch=4)

        # Middle column
        layout.addWidget(self._whats_new_group(), stretch=3)

        # Right column
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        # --- Links ---
        links_group = QGroupBox("Resources")
        links_layout = QVBoxLayout(links_group)

        wiki_row = QHBoxLayout()
        wiki_lbl = QLabel("Online documentation")
        wiki_row.addWidget(wiki_lbl)
        wiki_row.addWidget(_InfoCircleLabel("https://github.com/ragnvald/mesa/wiki"))
        wiki_row.addStretch()
        links_layout.addLayout(wiki_row)

        linkedin_row = QHBoxLayout()
        linkedin_lbl = QLabel("Lead developer (LinkedIn)")
        linkedin_row.addWidget(linkedin_lbl)
        linkedin_row.addWidget(_InfoCircleLabel("https://www.linkedin.com/in/ragnvald/"))
        linkedin_row.addStretch()
        links_layout.addLayout(linkedin_row)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source code"))
        source_row.addWidget(_InfoCircleLabel(mc.SOURCE_URL))
        source_row.addStretch()
        links_layout.addLayout(source_row)

        links_layout.addSpacing(8)
        credits_row = QHBoxLayout()
        credits_btn = QPushButton("Credits…")
        credits_btn.clicked.connect(self._open_credits_dialog)
        credits_row.addWidget(credits_btn)
        credits_row.addStretch()
        links_layout.addLayout(credits_row)

        links_layout.addStretch()
        right_col.addWidget(links_group)

        # --- System info ---
        system_group = QGroupBox("Your system")
        system_layout = QVBoxLayout(system_group)

        self._system_text = QPlainTextEdit()
        self._system_text.setReadOnly(True)
        system_layout.addWidget(self._system_text)
        right_col.addWidget(system_group, stretch=1)

        layout.addLayout(right_col, stretch=4)

        self._tabs.addTab(self._scrolling(tab), "About")

        # Populate system info. Always re-collect live so the displayed
        # values match the running build — the cached parquet is for audit
        # records and can lag behind code changes (e.g. an old GPU-RAM
        # format) until a new snapshot is written.
        try:
            row = _collect_system_capabilities()
            txt = _format_system_capabilities_for_about(row)
        except Exception:
            txt = "Unable to read system profile."
        self._system_text.setPlainText(txt)

    def _whats_new_group(self) -> QGroupBox:
        """What changed in each version, read from the file that comes with the program."""
        group = QGroupBox("What's new")
        layout = QVBoxLayout(group)
        view = QTextBrowser()
        view.setObjectName("WhatsNew")
        view.setOpenExternalLinks(True)
        view.document().setIndentWidth(14)  # Qt's 40 px per list level wastes a narrow column
        notes = _program_file("system_resources/whats_new.md")
        try:
            view.setMarkdown(notes.read_text(encoding="utf-8"))
        except (AttributeError, OSError):
            view.setMarkdown(
                "[Changes in each version]"
                "(https://github.com/ragnvald/mesa/wiki/Mesa-changelog-overview)")
        layout.addWidget(view)
        return group

    def _license_dialog(self) -> QDialog:
        """MESA's notice, the license text and the way to the texts of what it is built with."""
        _ensure_code_dir_on_syspath()
        import mesa_constants as mc
        dlg = QDialog(self)
        dlg.setWindowTitle("MESA license")
        dlg.setModal(True)
        dlg.resize(760, 580)

        v = QVBoxLayout(dlg)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(10)
        notice = QLabel(f"MESA. {mc.COPYRIGHT_LINE}\n\n{mc.LICENSE_NOTICE}")
        notice.setWordWrap(True)
        v.addWidget(notice)

        license_file = _program_file("LICENSE.txt", "LICENSE")
        body = QPlainTextEdit()
        body.setReadOnly(True)
        body.setLineWrapMode(QPlainTextEdit.NoWrap)
        try:
            body.setPlainText(license_file.read_text(encoding="utf-8"))
        except (AttributeError, OSError):
            body.setPlainText("The license text is at https://www.gnu.org/licenses/gpl-3.0.txt")
        v.addWidget(body, stretch=1)

        buttons = QHBoxLayout()
        third_party = _program_file("licenses")
        if third_party is not None:
            others = QPushButton("Licenses of included libraries")
            others.clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(third_party))))
            buttons.addWidget(others)
        buttons.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setDefault(True)
        close_btn.clicked.connect(dlg.accept)
        buttons.addWidget(close_btn)
        v.addLayout(buttons)
        return dlg

    def _open_license_dialog(self) -> None:
        self._license_dialog().exec()

    def _open_credits_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Credits — open-source components")
        dlg.setModal(True)
        dlg.resize(760, 580)

        v = QVBoxLayout(dlg)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(10)

        intro = QLabel(
            "MESA stands on the shoulders of a remarkable open-source ecosystem. "
            "The libraries below are the ones MESA leans on most directly — for "
            "spatial data handling, interactive maps, reports, and the desktop UI. "
            "Without the time, craft, and generosity of these projects' maintainers "
            "and contributors, MESA could not exist. Their work is gratefully "
            "acknowledged."
        )
        intro.setWordWrap(True)
        v.addWidget(intro)

        entries: list[tuple[str, str, str]] = [
            ("Python (CPython)", "Programming language and runtime", "PSF License"),
            ("PySide6 (Qt for Python)", "Desktop UI framework", "LGPL-3.0"),
            ("GDAL / OGR", "Geospatial vector and raster engine", "MIT"),
            ("GEOS (via Shapely)", "Geometry engine for unions, intersections, buffers", "LGPL-2.1"),
            ("PROJ (via pyproj)", "Coordinate-system transformations", "MIT"),
            ("geopandas", "Spatial dataframes", "BSD-3-Clause"),
            ("shapely", "Pythonic geometry operations", "BSD-3-Clause"),
            ("pyproj", "Projections and CRS transforms", "MIT"),
            ("pyogrio", "Vectorised OGR-based vector I/O", "MIT"),
            ("h3", "Uber H3 hexagonal grid", "Apache-2.0"),
            ("pandas", "Tabular data and analysis", "BSD-3-Clause"),
            ("numpy", "Arrays and numerical primitives", "BSD-3-Clause"),
            ("pyarrow", "Apache Arrow / Parquet I/O", "Apache-2.0"),
            ("matplotlib", "Plotting and figure rendering", "Matplotlib License (PSF-based)"),
            ("Pillow", "Image processing", "HPND"),
            ("pywebview", "Embedded WebView for map windows", "BSD-3-Clause"),
            ("Leaflet (bundled)", "Browser-side interactive maps", "BSD-2-Clause"),
            ("Leaflet.draw (bundled)", "Drawing controls for Leaflet", "MIT"),
            ("contextily", "Basemap tiles for matplotlib", "BSD-3-Clause"),
            ("python-docx", "Word (.docx) report generation", "MIT"),
            ("psutil", "System and process monitoring", "BSD-3-Clause"),
            ("requests", "HTTP client", "Apache-2.0"),
            ("OpenStreetMap", "Map tiles & data © OpenStreetMap contributors", "ODbL 1.0"),
        ]

        table = QTableWidget(len(entries), 3, dlg)
        table.setHorizontalHeaderLabels(["Library", "Purpose in MESA", "License"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setWordWrap(True)
        for r, (lib, purpose, lic) in enumerate(entries):
            table.setItem(r, 0, QTableWidgetItem(lib))
            table.setItem(r, 1, QTableWidgetItem(purpose))
            table.setItem(r, 2, QTableWidgetItem(lic))
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        table.resizeRowsToContents()
        v.addWidget(table, stretch=1)

        footnote = QLabel(
            "License labels above are common short-form identifiers. The texts come with "
            "MESA: see License on the About tab."
        )
        footnote.setWordWrap(True)
        footnote.setStyleSheet("color: #6b5d44; font-size: 10px;")
        v.addWidget(footnote)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setDefault(True)
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        v.addLayout(btn_row)

        dlg.exec()

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------
# =====================================================================
# Entry point
# =====================================================================
if __name__ == "__main__":
    # mesa.py sits at the repo root, so code/ (where mesa_shared lives) is not on
    # sys.path yet when running from source — frozen builds bundle it either way.
    _ensure_code_dir_on_syspath()

    # Windows: claim an explicit taskbar identity before any window exists, so
    # the taskbar shows MESA's icon instead of a blank placeholder.
    try:
        from mesa_shared import set_windows_app_user_model_id
        set_windows_app_user_model_id()
    except Exception:
        pass

    app = QApplication.instance() or QApplication(sys.argv)

    # Generate checkmark / radio-dot indicator images for QSS
    _indicator_dir = os.path.join(tempfile.gettempdir(), "mesa_indicators")
    os.makedirs(_indicator_dir, exist_ok=True)
    _check_path = os.path.join(_indicator_dir, "check.png")
    _dot_path = os.path.join(_indicator_dir, "dot.png")

    from PySide6.QtGui import QPainter, QPen, QPixmap, QColor
    # Checkmark (white ✓ on transparent)
    _pm = QPixmap(16, 16)
    _pm.fill(QColor(0, 0, 0, 0))
    _p = QPainter(_pm)
    _p.setRenderHint(QPainter.Antialiasing)
    _pen = QPen(QColor("#ffffff"), 2.2)
    _pen.setCapStyle(Qt.RoundCap)
    _pen.setJoinStyle(Qt.RoundJoin)
    _p.setPen(_pen)
    _p.drawLine(3, 8, 6, 12)
    _p.drawLine(6, 12, 13, 4)
    _p.end()
    _pm.save(_check_path, "PNG")

    # Radio dot (white circle on transparent)
    _pm2 = QPixmap(16, 16)
    _pm2.fill(QColor(0, 0, 0, 0))
    _p2 = QPainter(_pm2)
    _p2.setRenderHint(QPainter.Antialiasing)
    _p2.setPen(Qt.NoPen)
    _p2.setBrush(QColor("#ffffff"))
    _p2.drawEllipse(4, 4, 8, 8)
    _p2.end()
    _pm2.save(_dot_path, "PNG")

    # Inject indicator image paths into stylesheet
    _check_url = _check_path.replace("\\", "/")
    _dot_url = _dot_path.replace("\\", "/")
    _indicator_css = f"""
QCheckBox::indicator:checked {{
    image: url("{_check_url}");
}}
QRadioButton::indicator:checked {{
    image: url("{_dot_url}");
}}
"""
    app.setStyleSheet(MESA_STYLESHEET + _indicator_css)

    # MESA_STYLESHEET sizes text in px like the shared helper stylesheet does,
    # so it inherits the same harmless Qt font warning. Same filter, one source.
    try:
        from ui_style import install_font_warning_filter
        install_font_warning_filter()
    except Exception:
        pass

    # Set application-wide icon
    icon_path = resolve_path(os.path.join("system_resources", "mesa.ico"))
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    main_window = MesaMainWindow()

    # Windows decides a taskbar button's icon when the button is created and
    # never re-reads the window icon, so the button came up blank. Hand the
    # shell an explicit icon resource BEFORE the first show(): the frozen exe
    # carries the icon itself, from source we point at the .ico.
    # Qt can recreate the native window between winId() and show(), which would
    # strand the property on a dead HWND, so apply it again if the handle moved.
    _icon_res = icon_path if os.path.exists(icon_path) else (
        f"{sys.executable},0" if getattr(sys, "frozen", False) else None)

    def _pin_taskbar_icon(tag):
        if not _icon_res:
            return None
        try:
            from mesa_shared import set_window_taskbar_icon
            hwnd = int(main_window.winId())
            ok = set_window_taskbar_icon(hwnd, _icon_res)
            log_to_logfile(f"[icon] {tag}: hwnd={hwnd} set={ok} res={_icon_res}")
            return hwnd
        except Exception as exc:
            log_to_logfile(f"[icon] {tag}: failed {exc}")
            return None

    _hwnd_before = _pin_taskbar_icon("before-show")

    main_window.show()

    if _hwnd_before is not None:
        try:
            if int(main_window.winId()) != _hwnd_before:
                _pin_taskbar_icon("after-show (handle changed)")
        except Exception:
            pass

    # Devtools hook: when MESA_DEVTOOLS_POPUP is set to a known popup key, open
    # that popup automatically once the main window has rendered. Used by
    # devtools/capture_ui_active_batch.py to capture popup-only screenshots
    # without having to drive the UI via click coordinates.
    _devtools_popup = os.environ.get("MESA_DEVTOOLS_POPUP", "").strip().lower()
    if _devtools_popup:
        def _devtools_geonode(tab: int = 0) -> None:
            # A screenshot must never show the real server: example values, no password.
            main_window._open_geonode_publisher()
            win = main_window._geonode_window
            win._geonode_url.setText("https://geonode.example.org/")
            win._geonode_username.setText("mesa_user")
            win._geonode_password.clear()
            win._geonode_tabs.setCurrentIndex(tab)

        _popup_dispatch = {
            "tune": main_window._open_tune_processing,
            "geonode": lambda: _devtools_geonode(0),
            "geonode_manage": lambda: _devtools_geonode(1),
        }
        _popup_call = _popup_dispatch.get(_devtools_popup)
        if _popup_call is not None:
            QTimer.singleShot(2000, _popup_call)

    sys.exit(app.exec())
