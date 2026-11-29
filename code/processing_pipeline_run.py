#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""processing_pipeline_run.py — Unified processing and deliverables runner.

Goal
- Provide a single UI for batch-processing:
    - Data processing (presentation processing)
    - Lines processing (segment processing)
    - Analysis processing (study area analysis)

Notes
- It tries to be safe for both dev (.py) runs and future frozen builds.

UI behavior
- Normal mode runs every available stage and deliverable.
- Advanced mode exposes one checkbox per stage, including MBTiles and QGIS.
- A checkbox is disabled (greyed out) when required input data is missing.
- Default: all available processes are checked.

CLI behavior
- `--list` prints availability and exits.
- `--dry-run` prints what would run and exits.
- `--headless` runs without UI.

"""

from __future__ import annotations

from mesa_shared import find_base_dir as resolve_base_dir, read_config, parquet_dir

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QPushButton, QPlainTextEdit, QCheckBox, QProgressBar,
    QSizePolicy, QRadioButton, QButtonGroup, QMessageBox,
)
from PySide6.QtGui import QIcon
from PySide6.QtCore import Qt, QTimer, Signal, QObject

from ui_style import apply_shared_stylesheet

import argparse
import atexit
import configparser
import datetime
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


# ---------------------------------------------------------------------------
# Time / logging
# ---------------------------------------------------------------------------
try:
    from zoneinfo import ZoneInfo

    _OSLO_TZ = ZoneInfo("Europe/Oslo")
except Exception:
    _OSLO_TZ = None


def _ts() -> str:
    try:
        if _OSLO_TZ is not None:
            return datetime.datetime.now(_OSLO_TZ).strftime("%Y.%m.%d %H:%M:%S")
    except Exception:
        pass
    return datetime.datetime.now().strftime("%Y.%m.%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Paths / config
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Availability model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessAvailability:
    available: bool
    reasons: list[str]


@dataclass(frozen=True)
class ProcessPlan:
    # Data-processing sub-stages. Any True triggers run_data_process; the
    # internal pipeline honours each flag independently with soft validation.
    run_prep: bool
    run_intersect: bool
    run_flatten: bool
    run_segment: bool
    explode_flat_multipolygons: bool
    cleanup_slivers: bool
    run_tiles: bool
    run_qgis: bool
    run_lines: bool
    run_analysis: bool
    # Classification (segmv) runs segmentation_run between data and tiles, so a
    # single Process pass produces tbl_seg_mv before the Tiles stage rasterises
    # it. Defaulted so the three keyword call sites stay explicit. See
    # learning.md "Classification map: dissolve doesn't scale".
    run_classification: bool = False
    # Geocode categories to segment (empty -> stage default = basic_mosaic).
    segment_layers: tuple = ()
    # Segment mode override ("" -> config segment_mode) and cluster count
    # (0 -> config segment_n_clusters / stage auto).
    segment_mode: str = ""
    segment_n_clusters: int = 0

    @property
    def run_data(self) -> bool:
        """True if any data sub-stage (incl. the optional Segment stage) is selected."""
        return bool(self.run_prep or self.run_intersect
                    or self.run_flatten or self.run_segment)


def _exists_any(paths: Iterable[Path]) -> bool:
    for p in paths:
        if p.exists():
            return True
    return False


def detect_data_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    gpq = parquet_dir(base_dir, cfg)

    required: list[tuple[str, list[Path]]] = [
        ("tbl_asset_object.parquet", [gpq / "tbl_asset_object.parquet"]),
        ("tbl_geocode_object.parquet", [gpq / "tbl_geocode_object.parquet"]),
    ]

    missing: list[str] = []
    for label, paths in required:
        if not _exists_any(paths):
            missing.append(label)

    if missing:
        return ProcessAvailability(False, ["Missing: " + ", ".join(missing)])

    return ProcessAvailability(True, [])


def detect_lines_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    gpq = parquet_dir(base_dir, cfg)

    # lines_process can create default tbl_lines, but it needs geocode groups to derive extent.
    required = [
        ("tbl_geocode_group.parquet", [gpq / "tbl_geocode_group.parquet"]),
    ]

    missing: list[str] = []
    for label, paths in required:
        if not _exists_any(paths):
            missing.append(label)

    if missing:
        return ProcessAvailability(False, ["Missing: " + ", ".join(missing)])

    return ProcessAvailability(True, [])


def detect_analysis_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    gpq = parquet_dir(base_dir, cfg)

    required = [
        ("tbl_analysis_group.parquet", [gpq / "tbl_analysis_group.parquet"]),
        ("tbl_analysis_polygons.parquet", [gpq / "tbl_analysis_polygons.parquet"]),
    ]

    missing: list[str] = []
    for label, paths in required:
        if not _exists_any(paths):
            missing.append(label)

    if missing:
        return ProcessAvailability(False, ["Missing: " + ", ".join(missing)])

    return ProcessAvailability(True, [])


def validate_setup_parameters(
    base_dir: Path, cfg: configparser.ConfigParser,
) -> ProcessAvailability:
    # Pre-flight check before Stage 2 (Intersect). The internal pipeline guards
    # against missing importance/susceptibility deep inside process_tbl_stacked
    # — but by then Stage 1 has already run and the operator has watched the
    # window for 5–10s with no idea anything is wrong. Catching it on the
    # Process click means a clear "fix this first" dialog and zero wasted work.
    import pandas as pd
    import pyarrow.parquet as pq

    gpq = parquet_dir(base_dir, cfg)
    path = gpq / "tbl_asset_group.parquet"
    if not path.exists():
        return ProcessAvailability(
            False,
            ["tbl_asset_group.parquet is missing — import assets before processing."],
        )

    try:
        schema_cols = pq.ParquetFile(path).schema.names
    except Exception:
        schema_cols = []
    missing_cols = [c for c in ("importance", "susceptibility") if c not in schema_cols]
    if missing_cols:
        return ProcessAvailability(
            False,
            [
                "Asset table is missing column(s): " + ", ".join(missing_cols) + ".",
                "Open Parameters (Processing setup) and set Importance and "
                "Susceptibility (1–5) for each asset layer, then try again.",
            ],
        )

    try:
        df = pd.read_parquet(path, columns=["importance", "susceptibility"])
    except Exception as exc:
        return ProcessAvailability(False, [f"Cannot read tbl_asset_group: {exc}"])

    imp = pd.to_numeric(df.get("importance"), errors="coerce")
    sus = pd.to_numeric(df.get("susceptibility"), errors="coerce")
    valid = imp.between(1, 5) & sus.between(1, 5)
    try:
        valid_count = int(valid.sum())
    except Exception:
        valid_count = 0
    if valid_count == 0:
        return ProcessAvailability(
            False,
            [
                "No asset layer has both Importance and Susceptibility set "
                "to a valid value (1–5).",
                "Open Parameters (Processing setup) to fill them in for each "
                "layer, then try again.",
            ],
        )
    return ProcessAvailability(True, [])


def detect_tiles_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    if not _helper_argv(base_dir, "tiles_create_raster"):
        return ProcessAvailability(False, ["Missing: tiles_create_raster helper"])

    gpq = parquet_dir(base_dir, cfg)
    flat_exists = _exists_any([gpq / "tbl_flat.parquet"])
    if not flat_exists:
        return ProcessAvailability(True, ["tbl_flat.parquet missing (run data first)"])

    return ProcessAvailability(True, [])


def detect_qgis_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    """The generated QGIS project needs the shipped seed and tbl_flat.

    A missing tbl_flat is a soft reason because Flatten may be selected in the
    same run and produce it before this stage starts.
    """
    seed = base_dir / "qgis" / "mesa.qgz"
    if not seed.is_file():
        return ProcessAvailability(False, ["Missing: qgis/mesa.qgz project template"])

    gpq = parquet_dir(base_dir, cfg)
    if not (gpq / "tbl_flat.parquet").is_file():
        return ProcessAvailability(True, ["tbl_flat.parquet missing (run Flatten/data first)"])
    return ProcessAvailability(True, [])


def detect_classification_processing(base_dir: Path, cfg: configparser.ConfigParser) -> ProcessAvailability:
    """Classification (segmv) is available when the operator has opted in, the
    helper is present, AND a geocode layer is configured (Configure →
    Classification writes both). tbl_stacked is produced by Intersect, so a
    missing one is only a soft reason — a full Process pass builds it before
    this stage.

    The opt-in is checked here rather than at the checkbox because Normal mode
    builds its plan from availability and never reads checkbox state; gating in
    one place is what makes "off" mean off in both modes. Classification fits a
    Gaussian Mixture per k in the range and is the most expensive stage MESA has,
    so it must not join a run by default.
    """
    if not _helper_argv(base_dir, "segmentation_run"):
        return ProcessAvailability(False, ["Missing: segmentation_run helper"])

    enabled = str(cfg["DEFAULT"].get("segmv_enabled", "0")).split("#", 1)[0].strip().lower()
    if enabled not in ("1", "true", "yes", "on"):
        return ProcessAvailability(False, [
            "Classification is off — tick 'Run Classification as part of Process' "
            "in Configure → Classification. It is the slowest stage, so it is opt-in."
        ])

    layer = str(cfg["DEFAULT"].get("segmv_geocode_layer", "")).strip()
    if not layer:
        return ProcessAvailability(False, ["Classification not configured (Configure → Classification)"])

    gpq = parquet_dir(base_dir, cfg)
    stacked_exists = _exists_any([gpq / "tbl_stacked", gpq / "tbl_stacked.parquet"])
    if not stacked_exists:
        return ProcessAvailability(True, ["tbl_stacked missing (run Intersect/data first)"])

    return ProcessAvailability(True, [])


# ---------------------------------------------------------------------------
# Runner helpers
# ---------------------------------------------------------------------------


def _log_line(base_dir: Path, log_fn: Callable[[str], None], msg: str) -> None:
    line = f"{_ts()} - {msg}"
    log_fn(line)
    try:
        with open(base_dir / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _caffeinate_start(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
) -> subprocess.Popen | None:
    # macOS-only: hold sleep / App Nap / IO-throttle assertions for the duration
    # of the pipeline run. -w <pid> makes caffeinate self-terminate if mesa.py
    # dies before _caffeinate_stop() runs.
    if sys.platform != "darwin":
        return None
    try:
        if not cfg.getboolean("DEFAULT", "macos_caffeinate", fallback=True):
            return None
    except Exception:
        return None
    try:
        proc = subprocess.Popen(
            ["caffeinate", "-dimsu", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _log_line(base_dir, log_fn,
                  f"[caffeinate] holding -dimsu assertions (pid {proc.pid})")
        return proc
    except FileNotFoundError:
        _log_line(base_dir, log_fn, "[caffeinate] /usr/bin/caffeinate not found; skipping")
        return None
    except Exception as exc:
        _log_line(base_dir, log_fn, f"[caffeinate] failed to start: {exc}")
        return None


def _caffeinate_stop(
    base_dir: Path,
    proc: subprocess.Popen | None,
    log_fn: Callable[[str], None],
) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        _log_line(base_dir, log_fn, "[caffeinate] released")
    except Exception:
        pass


def _run_subprocess_streaming(
    base_dir: Path,
    log_fn: Callable[[str], None],
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    line_prefix: str = "[child]",
) -> int:
    prefix = line_prefix or "[child]"
    try:
        _log_line(base_dir, log_fn, "Running: " + " ".join(argv))
        proc = subprocess.Popen(
            argv,
            cwd=str(base_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        # Watchdog: poll the global cancel flag; terminate (then kill) the
        # child as soon as the operator requests cancel, so we don't have to
        # wait for it to finish on its own.
        watch_stop = threading.Event()
        was_cancelled = {"flag": False}

        def _cancel_watcher() -> None:
            while not watch_stop.wait(0.5):
                try:
                    import processing_internal as dpi
                    if dpi.is_cancelled():
                        was_cancelled["flag"] = True
                        try:
                            proc.terminate()
                            try:
                                proc.wait(timeout=2.0)
                            except subprocess.TimeoutExpired:
                                try:
                                    proc.kill()
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        return
                except Exception:
                    pass

        watcher = threading.Thread(target=_cancel_watcher, daemon=True)
        watcher.start()
        try:
            if proc.stdout:
                for line in proc.stdout:
                    if line:
                        _log_line(base_dir, log_fn, f"{prefix} {line.rstrip()}".rstrip())
                    else:
                        _log_line(base_dir, log_fn, prefix)
            proc.wait()
        finally:
            watch_stop.set()

        if was_cancelled["flag"]:
            _log_line(base_dir, log_fn,
                      f"{prefix} subprocess terminated due to cancel request")
            return 130
        if proc.returncode != 0:
            _log_line(base_dir, log_fn, f"ERROR: process failed (exit={proc.returncode})")
        return int(proc.returncode or 0)
    except FileNotFoundError as e:
        _log_line(base_dir, log_fn, f"ERROR: failed to start process: {e}")
        return 2
    except Exception as e:
        _log_line(base_dir, log_fn, f"ERROR: failed to run process: {e}")
        return 2


def _start_progress_pulse(
    progress_fn: Callable[[float], None],
    *,
    start: float,
    cap: float,
    step: float = 1.0,
    interval_s: float = 0.8,
) -> tuple[threading.Event, threading.Thread]:
    """Emit small monotone progress jumps while a long step is running."""
    stop_event = threading.Event()
    state = {"value": max(0.0, float(start))}
    progress_fn(state["value"])

    def _worker() -> None:
        while not stop_event.wait(max(0.2, float(interval_s))):
            nxt = min(float(cap), state["value"] + max(0.2, float(step)))
            if nxt <= state["value"]:
                continue
            state["value"] = nxt
            progress_fn(state["value"])

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return stop_event, t


def _find_helper_runner(base_dir: Path, stem: str) -> tuple[Path | None, bool]:
    """Locate a helper (`<stem>.exe` when frozen, else `<stem>.py`) across the
    known install/source layouts. Returns (path, is_executable)."""
    frozen = bool(getattr(sys, "frozen", False))

    def _dedup(paths: Iterable[Path | None]) -> list[Path]:
        out: list[Path] = []
        seen: set[Path] = set()
        for p in paths:
            if p is None:
                continue
            try:
                resolved = p.resolve()
            except Exception:
                resolved = p
            if resolved in seen:
                continue
            seen.add(resolved)
            out.append(resolved)
        return out

    # The base_dir/* entries only find helpers when the workspace and the install
    # share a folder. Since 5.6 the workspace is <Documents>/MESA while the
    # helpers stay beside the exe in tools/, so the install-relative candidates
    # below are the ones that actually hit. See learning.md "Workspace relocation
    # broke helper lookup and the Maps window".
    install_dir = Path(sys.executable).resolve().parent if frozen else None
    exe_candidates = _dedup(
        [
            base_dir / "tools" / f"{stem}.exe",
            base_dir / f"{stem}.exe",
            base_dir / "code" / f"{stem}.exe",
            base_dir / "system" / f"{stem}.exe",
            (install_dir / "tools" / f"{stem}.exe") if install_dir else None,
            (install_dir / "system" / f"{stem}.exe") if install_dir else None,
            (install_dir / f"{stem}.exe") if install_dir else None,
        ]
    )
    py_candidates = _dedup(
        [
            base_dir / f"{stem}.py",
            base_dir / "system" / f"{stem}.py",
            base_dir / "code" / f"{stem}.py",
            (Path(__file__).resolve().parent / f"{stem}.py") if "__file__" in globals() else None,
        ]
    )

    def _pick(candidates: list[Path]) -> Path | None:
        for c in candidates:
            try:
                if c.exists():
                    return c
            except Exception:
                continue
        return None

    if frozen:
        exe_path = _pick(exe_candidates)
        if exe_path:
            return exe_path, True
        script_path = _pick(py_candidates)
        if script_path:
            return script_path, False
        return None, False

    script_path = _pick(py_candidates)
    if script_path:
        return script_path, False

    exe_path = _pick(exe_candidates)
    if exe_path:
        return exe_path, True

    return None, False


def _helper_argv(base_dir: Path, stem: str) -> list[str] | None:
    """argv prefix that runs helper `stem`, or None when it cannot be found.

    The frozen macOS .app ships a single binary that re-execs itself as a
    helper, so there is no `<stem>.py`/`.exe` on disk for _find_helper_runner
    to hit — without this branch every helper-backed stage reports "missing".
    See learning.md "macOS helpers are re-execs, not files on disk"."""
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        return [sys.executable, "--run-helper", stem]
    runner_path, is_exe = _find_helper_runner(base_dir, stem)
    if not runner_path:
        return None
    return [str(runner_path)] if is_exe else [sys.executable, str(runner_path)]


def _tiles_procs_from_cfg(cfg: configparser.ConfigParser) -> int:
    """Worker count for tiles_create_raster, honouring the config.ini knobs.

    Mirrors processing_internal._tiles_procs_from_config(); duplicated rather
    than imported so the headless pipeline does not pull in the GUI module.
    Resolution order: tiles_max_workers > max_workers > auto (CPU and RAM).
    Without this the helper falls back to its own cpu//2 default and
    tiles_max_workers / tiles_approx_gb_per_worker are inert.
    """
    try:
        cpu = int(os.cpu_count() or 8)
    except Exception:
        cpu = 8

    def _int(key: str, default: int = 0) -> int:
        try:
            raw = (cfg["DEFAULT"].get(key, "") or "").strip()
            return int(raw) if raw else default
        except Exception:
            return default

    def _float(key: str, default: float) -> float:
        try:
            raw = (cfg["DEFAULT"].get(key, "") or "").strip()
            return float(raw) if raw else default
        except Exception:
            return default

    tiles_override = _int("tiles_max_workers", 0)
    max_workers    = _int("max_workers", 0)
    auto_max       = _int("auto_workers_max", 0)
    tiles_gb       = max(0.5, _float("tiles_approx_gb_per_worker", 3.0))
    mem_frac       = min(0.95, max(0.30, _float("mem_target_frac", 0.70)))

    if tiles_override > 0:
        workers = tiles_override
    elif max_workers > 0:
        workers = max_workers
    else:
        workers = max(1, cpu // 2)
        try:
            import psutil  # type: ignore
            avail_gb = float(psutil.virtual_memory().available) / (1024 ** 3)
            workers = min(workers, max(1, int((avail_gb * mem_frac) // tiles_gb)))
        except Exception:
            pass
        if auto_max > 0:
            workers = min(workers, auto_max)

    return max(1, min(workers, cpu))


def run_tiles_process(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    """Run the raster tiles (MBTiles) helper."""
    progress_fn(0.0)
    progress_fn(5.0)
    _log_line(base_dir, log_fn, "TILES PROCESS START")

    args = _helper_argv(base_dir, "tiles_create_raster")
    if not args:
        _log_line(base_dir, log_fn, "ERROR: tiles_create_raster helper not found")
        raise RuntimeError("Missing tiles_create_raster helper")

    try:
        minzoom = int(str(cfg["DEFAULT"].get("tiles_minzoom", "")).strip() or 0)
        maxzoom = int(str(cfg["DEFAULT"].get("tiles_maxzoom", "")).strip() or 0)
        if minzoom > 0:
            args += ["--minzoom", str(minzoom)]
        if maxzoom > 0:
            args += ["--maxzoom", str(maxzoom)]
    except Exception:
        pass

    procs = _tiles_procs_from_cfg(cfg)
    args += ["--procs", str(procs)]
    _log_line(base_dir, log_fn, f"[Tiles] Using {procs} worker process(es) for MBTiles rendering.")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MESA_BASE_DIR"] = str(base_dir)

    stop_pulse, pulse_thread = _start_progress_pulse(
        progress_fn,
        start=10.0,
        cap=92.0,
        step=1.8,
        interval_s=0.7,
    )
    try:
        code = _run_subprocess_streaming(base_dir, log_fn, args, env=env, line_prefix="[tiles]")
        if code != 0:
            raise RuntimeError(f"Raster tiles failed (exit={code})")
    finally:
        stop_pulse.set()
        try:
            pulse_thread.join(timeout=0.2)
        except Exception:
            pass

    progress_fn(97.0)
    progress_fn(100.0)
    _log_line(base_dir, log_fn, "TILES PROCESS COMPLETED")


def run_qgis_process(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    """Build the QGIS project, the ArcGIS export and the web map, without raster tiles."""
    del cfg  # Signature matches the other pipeline stages.
    progress_fn(0.0)
    _log_line(base_dir, log_fn, "QGIS PROJECT PROCESS START")
    progress_fn(10.0)

    from qgis_results_project import build_results_project

    result = build_results_project(
        base_dir,
        log=lambda message: _log_line(base_dir, log_fn, message),
    )
    if result is None:
        raise RuntimeError("QGIS results project could not be generated; see the preceding QGIS log message")

    # The ArcGIS files and the web map are by-products: a failure is logged, not fatal.
    progress_fn(40.0)
    try:
        from arcgis_export import build_arcgis_export
        build_arcgis_export(base_dir, log=lambda message: _log_line(base_dir, log_fn, message))
    except Exception as exc:
        _log_line(base_dir, log_fn, f"[ArcGIS] Not written: {exc}")

    progress_fn(80.0)
    try:
        from distributable_map import build_distributable_map
        build_distributable_map(base_dir, log=lambda message: _log_line(base_dir, log_fn, message))
    except Exception as exc:
        _log_line(base_dir, log_fn, f"[Web map] Not written: {exc}")

    progress_fn(100.0)
    _log_line(base_dir, log_fn, f"QGIS PROJECT PROCESS COMPLETED: {result}")


def run_classification_process(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    """Run the Classification (segmv) helper headlessly. Reads tbl_stacked,
    writes tbl_seg_mv*; must run after data and before Tiles (which rasterises
    tbl_seg_mv). Parameters come from config.ini segmv_* keys set in
    Configure → Classification — nothing is passed beyond the working dir."""
    progress_fn(0.0)
    progress_fn(5.0)
    _log_line(base_dir, log_fn, "CLASSIFICATION PROCESS START")

    args = _helper_argv(base_dir, "segmentation_run")
    if not args:
        _log_line(base_dir, log_fn, "ERROR: segmentation_run helper not found")
        raise RuntimeError("Missing segmentation_run helper")
    args += ["--original_working_directory", str(base_dir)]

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MESA_BASE_DIR"] = str(base_dir)

    stop_pulse, pulse_thread = _start_progress_pulse(
        progress_fn,
        start=10.0,
        cap=92.0,
        step=1.5,
        interval_s=0.8,
    )
    try:
        code = _run_subprocess_streaming(base_dir, log_fn, args, env=env, line_prefix="[segmv]")
        if code != 0:
            raise RuntimeError(f"Classification failed (exit={code})")
    finally:
        stop_pulse.set()
        try:
            pulse_thread.join(timeout=0.2)
        except Exception:
            pass

    progress_fn(97.0)
    progress_fn(100.0)
    _log_line(base_dir, log_fn, "CLASSIFICATION PROCESS COMPLETED")


# ---------------------------------------------------------------------------
# Individual processing implementations
# ---------------------------------------------------------------------------


def run_data_process(
    base_dir: Path,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
    *,
    explode_flat_multipolygons: bool = False,
    run_prep: bool = True,
    run_intersect: bool = True,
    run_flatten: bool = True,
    run_segment: bool = False,
    segment_layers: list | None = None,
    segment_mode: str = "",
    segment_n_clusters: int = 0,
    cleanup_slivers: bool = True,
) -> None:
    """Run the data-processing pipeline.

    Sub-stages (prep / intersect / flatten / segment) can be skipped
    independently via the run_* flags; the internal pipeline does soft
    validation and logs a clear skip line when an upstream artifact is
    missing. Segment is optional and OFF by default.

    Important: when frozen (PyInstaller), calling a .py via `sys.executable` does not work.
    We therefore run the pipeline in-process by importing the internal module.
    """

    progress_fn(0.0)
    progress_fn(5.0)
    _log_line(base_dir, log_fn, "DATA PROCESS START")

    try:
        progress_fn(12.0)
        # Import on-demand so the main UI stays light until the user actually
        # runs the Area step.
        import processing_internal as dpi
        progress_fn(18.0)

        stop_pulse, pulse_thread = _start_progress_pulse(
            progress_fn,
            start=22.0,
            cap=93.0,
            step=1.2,
            interval_s=0.8,
        )
        # The pulse must stop on every way out. Left running after a cancelled or
        # failed run it kept pushing its own percentage into the bar of the next run.
        try:
            dpi.run_headless(
                str(base_dir),
                explode_flat_multipolygons=bool(explode_flat_multipolygons),
                log_fn=log_fn,
                run_prep=bool(run_prep),
                run_intersect=bool(run_intersect),
                run_flatten=bool(run_flatten),
                run_segment=bool(run_segment),
                segment_layers=list(segment_layers) if segment_layers else None,
                segment_mode=str(segment_mode or ""),
                segment_n_clusters=int(segment_n_clusters or 0),
                cleanup_slivers=bool(cleanup_slivers),
            )
        finally:
            stop_pulse.set()
            try:
                pulse_thread.join(timeout=0.2)
            except Exception:
                pass
    except Exception as exc:
        _log_line(base_dir, log_fn, f"ERROR: data processing failed: {exc}")
        raise

    progress_fn(97.0)
    progress_fn(100.0)
    _log_line(base_dir, log_fn, "DATA PROCESS COMPLETED")


# ---- Lines processing: integrated from code/lines_process.py (Parquet-only)

def _repair_invalid_segments(segs, label: str):
    """Repair invalid line segments instead of discarding them.

    A dropped segment is a hole in that line's sensitivity profile which nothing
    downstream reports, so repair first and drop only what make_valid cannot
    save - and say so either way. Returns (segments, message_or_None).
    """
    from shapely.validation import make_valid
    if segs is None or len(segs) == 0 or "geometry" not in segs.columns:
        return segs, None
    try:
        bad = ~segs.is_valid
        n_bad = int(bad.sum())
        if not n_bad:
            return segs, None
        segs = segs.copy()
        segs.loc[bad, "geometry"] = segs.loc[bad, "geometry"].apply(
            lambda g: make_valid(g) if g is not None else None)
        # make_valid can return a Point/LineString for a collapsed segment. Those
        # are "valid" but carry no area, and a non-polygonal row in tbl_segments
        # would travel on into the segment intersect - drop them.
        still_bad = (segs.geometry.isna() | segs.geometry.is_empty | ~segs.is_valid
                     | ~segs.geometry.geom_type.isin(["Polygon", "MultiPolygon"]))
        n_lost = int(still_bad.sum())
        if n_lost:
            segs = segs[~still_bad]
        return segs, (f"Segments {label}: repaired {n_bad - n_lost} invalid segment(s)"
                      + (f"; dropped {n_lost} beyond repair" if n_lost else ""))
    except Exception as e:
        return segs, f"Segment validity pass failed {label}: {e}"


def run_lines_process(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    import math

    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pyproj
    from shapely import wkb as _shp_wkb
    from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
    from shapely.ops import polygonize, transform, unary_union

    gpq = parquet_dir(base_dir, cfg)

    def parquet_path(name: str) -> Path:
        return gpq / f"{name}.parquet"

    def _maybe_decode_wkb_geometry(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if "geometry" not in df.columns:
            return df

        s = df["geometry"]
        # Common cases:
        # - geopandas/pyarrow stores shapely objects directly -> OK
        # - pandas reads WKB bytes/memoryview -> decode
        sample = None
        try:
            sample = next((v for v in s.values[:50] if v is not None), None)
        except Exception:
            try:
                sample = s.dropna().iloc[0]
            except Exception:
                sample = None

        if isinstance(sample, (bytes, bytearray, memoryview)):
            def _loads(v):
                if v is None:
                    return None
                if isinstance(v, memoryview):
                    v = v.tobytes()
                if isinstance(v, bytearray):
                    v = bytes(v)
                if isinstance(v, bytes):
                    try:
                        return _shp_wkb.loads(v)
                    except Exception:
                        return None
                return v

            try:
                df = df.copy()
                df["geometry"] = df["geometry"].map(_loads)
            except Exception:
                pass
        return df

    def read_parquet_or_none(name: str, *, columns: list[str] | None = None, needs_geometry: bool = True):
        p = parquet_path(name)
        if not p.exists():
            return None
        try:
            if needs_geometry:
                return gpd.read_parquet(p, columns=columns)
            # Read as a plain table when geometry is not needed (avoids GeoParquet metadata requirements).
            return pd.read_parquet(p, columns=columns)
        except Exception as e:
            _log_line(base_dir, log_fn, f"Failed reading {p.name}: {e} (falling back to pandas)")
            try:
                df = pd.read_parquet(p, columns=columns)
                df = _maybe_decode_wkb_geometry(df)
                if needs_geometry and "geometry" in df.columns:
                    try:
                        gdf = gpd.GeoDataFrame(df, geometry="geometry")
                        try:
                            gdf = gdf.set_crs(workingprojection_epsg, allow_override=True)
                        except Exception:
                            pass
                        return gdf
                    except Exception as geo_exc:
                        _log_line(base_dir, log_fn, f"GeoDataFrame coercion failed for {p.name}: {geo_exc}")
                return df
            except Exception as e2:
                _log_line(base_dir, log_fn, f"Fallback read failed for {p.name}: {e2}")
                return None

    def write_parquet(name: str, gdf: gpd.GeoDataFrame) -> None:
        p = parquet_path(name)
        try:
            gdf.to_parquet(p, index=False)
            _log_line(base_dir, log_fn, f"Saved {p.name} (rows={len(gdf)})")
        except Exception as e:
            _log_line(base_dir, log_fn, f"Parquet write failed {p.name}: {e}")

    def read_config_classification(config_path: Path) -> dict:
        ccfg = configparser.ConfigParser()
        ccfg.read(config_path, encoding="utf-8")
        classification = {}
        for section in ccfg.sections():
            rng = ccfg[section].get("range", "").strip()
            if not rng:
                continue
            try:
                start, end = map(int, rng.split("-"))
            except Exception:
                continue
            classification[section] = {
                "range": range(start, end + 1),
                "description": ccfg[section].get("description", ""),
            }
        return classification

    def _coerce_int_or_none(v):
        try:
            if pd.isna(v):
                return None
            return int(round(float(v)))
        except Exception:
            return None

    def apply_classification_to_gdf(gdf, column_name, classes_dict, code_suffix=""):
        base_name, *suffix = column_name.rsplit("_", 1)
        suffix = suffix[0] if suffix else ""
        final_suffix = suffix if not code_suffix else code_suffix

        new_code_col = f"{base_name}_code_{final_suffix}" if final_suffix else f"{base_name}_code"
        new_desc_col = (
            f"{base_name}_description_{final_suffix}" if final_suffix else f"{base_name}_description"
        )

        if not classes_dict:
            gdf[new_code_col] = "Unknown"
            gdf[new_desc_col] = "No description available"
            return gdf, new_code_col, new_desc_col

        def classify_value(v):
            iv = _coerce_int_or_none(v)
            if iv is None:
                return "Unknown", "No description available"
            for label, info in classes_dict.items():
                rng = info.get("range", range(0))
                if iv in rng:
                    return label, info.get("description", "")
            return "Unknown", "No description available"

        codes, descs = zip(*gdf[column_name].apply(classify_value))
        gdf[new_code_col] = list(codes)
        gdf[new_desc_col] = list(descs)
        return gdf, new_code_col, new_desc_col

    def _cfg_int(*keys: str, default: int) -> int:
        if "DEFAULT" not in cfg:
            return int(default)
        for key in keys:
            try:
                raw = str(cfg["DEFAULT"].get(key, "")).strip()
                if raw:
                    return int(round(float(raw)))
            except Exception:
                continue
        return int(default)

    workingprojection_epsg = f"EPSG:{_cfg_int('working_projection_epsg', 'workingprojection_epsg', default=4326)}"
    default_segment_width = max(1, _cfg_int("segment_width", default=600))
    default_segment_length = max(1, _cfg_int("segment_length", default=1000))

    def _looks_like_legacy_auto_lines(gdf: gpd.GeoDataFrame) -> bool:
        required = {"name_gis", "description", "segment_width", "segment_length"}
        if gdf is None or getattr(gdf, "empty", True):
            return False
        if len(gdf) != 3 or not required.issubset(set(gdf.columns)):
            return False
        try:
            names = sorted(str(v).strip() for v in gdf["name_gis"].tolist())
            desc = {str(v).strip().lower() for v in gdf["description"].tolist()}
            widths = sorted(pd.to_numeric(gdf["segment_width"], errors="coerce").dropna().astype(int).tolist())
            lengths = sorted(pd.to_numeric(gdf["segment_length"], errors="coerce").dropna().astype(int).tolist())
            return (
                names == ["line_001", "line_002", "line_003"]
                and desc.issubset({"auto line", ""})
                and widths == [1000, 5000, 20000]
                and lengths == [10, 15, 30]
            )
        except Exception:
            return False

    def load_lines_table():
        gdf = read_parquet_or_none("tbl_lines")
        if gdf is not None and not getattr(gdf, "empty", True):
            if _looks_like_legacy_auto_lines(gdf):
                gdf = gdf.copy()
                gdf["segment_width"] = int(default_segment_width)
                gdf["segment_length"] = int(default_segment_length)
                _log_line(
                    base_dir,
                    log_fn,
                    (
                        "Detected legacy auto-line defaults "
                        f"(1000/5000/20000 m). Normalizing to config defaults: "
                        f"segment_width={default_segment_width} m, "
                        f"segment_length={default_segment_length} m."
                    ),
                )
                write_parquet("tbl_lines", gdf)
            return gdf
        return None

    def create_lines_table_and_lines():
        geocode_group = read_parquet_or_none("tbl_geocode_group")
        if geocode_group is None or geocode_group.empty:
            _log_line(base_dir, log_fn, "Cannot derive extent (no geocode groups in Parquet).")
            return
        _log_line(base_dir, log_fn, "Creating template lines (Parquet).")
        minx, miny, maxx, maxy = geocode_group.total_bounds
        lines = []
        for _ in range(3):
            sx = np.random.uniform(minx, maxx)
            sy = np.random.uniform(miny, maxy)
            ex = np.random.uniform(minx, maxx)
            ey = np.random.uniform(miny, maxy)
            lines.append(LineString([(sx, sy), (ex, ey)]))
        gdf_lines = gpd.GeoDataFrame(
            {
                "name_gis": [f"line_{i:03d}" for i in range(1, 4)],
                "name_user": [f"line_{i:03d}" for i in range(1, 4)],
                "segment_length": [int(default_segment_length)] * 3,
                "segment_width": [int(default_segment_width)] * 3,
                "description": ["auto line", "auto line", "auto line"],
                "geometry": lines,
            },
            geometry="geometry",
            crs=geocode_group.crs or workingprojection_epsg,
        )
        _log_line(
            base_dir,
            log_fn,
            (
                "Template lines use config defaults: "
                f"segment_width={default_segment_width} m, "
                f"segment_length={default_segment_length} m."
            ),
        )
        if str(gdf_lines.crs).upper() != str(workingprojection_epsg).upper():
            gdf_lines = gdf_lines.to_crs(workingprojection_epsg)
        write_parquet("tbl_lines", gdf_lines)

    def process_and_buffer_lines():
        target_crs = "EPSG:4087"
        lines_df = load_lines_table()

        if lines_df is None:
            _log_line(base_dir, log_fn, "No lines found; creating defaults.")
            create_lines_table_and_lines()
            lines_df = load_lines_table()
            if lines_df is None:
                _log_line(base_dir, log_fn, "Aborting: lines still missing.")
                return

        buffered_records = []
        for idx, row in lines_df.iterrows():
            try:
                geom = row.geometry
                seg_len = int(row["segment_length"])
                seg_w = int(row["segment_width"])
                name_gis = row["name_gis"]
                name_usr = row["name_user"]
                desc = row.get("description", "")

                _log_line(base_dir, log_fn, f"Buffering {name_gis}")
                projected_line = gpd.GeoDataFrame([{"geometry": geom}], geometry="geometry", crs=workingprojection_epsg).to_crs(target_crs)
                projected_line["geometry"] = projected_line.buffer(seg_w, cap_style=2)
                buffered_back = projected_line.to_crs(workingprojection_epsg)
                buffered_geom = buffered_back.iloc[0].geometry
                if not isinstance(buffered_geom, (Polygon, MultiPolygon)):
                    _log_line(base_dir, log_fn, f"Unexpected buffered geom type: {type(buffered_geom)}")
                buffered_records.append(
                    {
                        "fid": idx,
                        "name_gis": name_gis,
                        "name_user": name_usr,
                        "segment_length": seg_len,
                        "segment_width": seg_w,
                        "description": desc,
                        "geometry": buffered_geom,
                    }
                )
            except Exception as e:
                _log_line(base_dir, log_fn, f"Line {idx} failed: {e}")

        if not buffered_records:
            _log_line(base_dir, log_fn, "No buffered lines produced.")
            return

        buffered_gdf = gpd.GeoDataFrame(buffered_records, geometry="geometry", crs=workingprojection_epsg)
        write_parquet("tbl_lines_buffered", buffered_gdf)
        _log_line(base_dir, log_fn, "Buffered lines ready (Parquet).")

    def create_perpendicular_lines(line_input: LineString, segment_width, segment_length):
        segment_width = float(segment_width)
        segment_length = float(segment_length)

        transformer_to_4087 = pyproj.Transformer.from_crs(workingprojection_epsg, "EPSG:4087", always_xy=True)
        transformer_back = pyproj.Transformer.from_crs("EPSG:4087", workingprojection_epsg, always_xy=True)

        line_trans = transform(transformer_to_4087.transform, line_input)
        full_len = line_trans.length
        num_segments = math.ceil(full_len / segment_length)

        perpendicular_lines = []
        for i in range(num_segments + 1):
            d = min(i * segment_length, full_len)
            point = line_trans.interpolate(d)

            if d < segment_width:
                seg = LineString([line_trans.interpolate(0), line_trans.interpolate(segment_width)])
            elif d > full_len - segment_width:
                seg = LineString([line_trans.interpolate(full_len - segment_width), line_trans.interpolate(full_len)])
            else:
                seg = LineString([
                    line_trans.interpolate(d - segment_width / 2),
                    line_trans.interpolate(d + segment_width / 2),
                ])

            dx = seg.coords[1][0] - seg.coords[0][0]
            dy = seg.coords[1][1] - seg.coords[0][1]
            angle = math.atan2(-dx, dy) if dx != 0 else (math.pi / 2 if dy > 0 else -math.pi / 2)
            length = (segment_width / 2) * 3
            dxp = math.cos(angle) * length
            dyp = math.sin(angle) * length

            p1 = Point(point.x - dxp, point.y - dyp)
            p2 = Point(point.x + dxp, point.y + dyp)

            p1b = transform(transformer_back.transform, p1)
            p2b = transform(transformer_back.transform, p2)
            perpendicular_lines.append(LineString([p1b, p2b]))

        return MultiLineString(perpendicular_lines)

    def cut_into_segments(perpendicular_lines: MultiLineString, buffered_line_geometry: Polygon):
        line_list = [line for line in perpendicular_lines.geoms]
        combined_lines = unary_union([buffered_line_geometry.boundary] + line_list)
        result_polygons = list(polygonize(combined_lines))
        return gpd.GeoDataFrame(geometry=result_polygons)

    def create_segments_from_buffered_lines():
        lines_df = load_lines_table()
        if lines_df is None:
            _log_line(base_dir, log_fn, "No lines for segment creation.")
            return

        buffered = read_parquet_or_none("tbl_lines_buffered")
        if buffered is None or buffered.empty:
            _log_line(base_dir, log_fn, "No buffered lines found; run buffering first.")
            return

        all_segments = []
        counter: dict[str, int] = {}
        for _, row in lines_df.iterrows():
            name_gis = row["name_gis"]
            seg_w = row["segment_width"]
            seg_l = row["segment_length"]
            geom = row.geometry
            if name_gis not in counter:
                counter[name_gis] = 1

            try:
                seg_w_f = float(seg_w)
                seg_l_f = float(seg_l)
            except Exception:
                _log_line(base_dir, log_fn, f"Invalid segment parameters for {name_gis}: length={seg_l} width={seg_w}")
                continue
            if not (seg_l_f > 0 and seg_w_f > 0):
                _log_line(base_dir, log_fn, f"Non-positive segment parameters for {name_gis}: length={seg_l_f} width={seg_w_f}")
                continue

            try:
                perp = create_perpendicular_lines(geom, seg_w_f, seg_l_f)
            except Exception as e:
                _log_line(base_dir, log_fn, f"Perpendicular gen failed {name_gis}: {e}")
                continue
            blines = buffered[buffered["name_gis"] == name_gis]
            if blines.empty:
                continue
            t0 = datetime.datetime.now(_OSLO_TZ) if _OSLO_TZ else datetime.datetime.now()
            _log_line(base_dir, log_fn, f"Segmenting {name_gis}")
            for _, brow in blines.iterrows():
                bgeom = brow.geometry
                if not isinstance(bgeom, Polygon):
                    continue
                try:
                    segs = cut_into_segments(perp, bgeom)
                except Exception as e:
                    _log_line(base_dir, log_fn, f"Segmentation failed {name_gis}: {e}")
                    continue
                segs, seg_msg = _repair_invalid_segments(segs, name_gis)
                if seg_msg:
                    _log_line(base_dir, log_fn, seg_msg)
                if segs.empty:
                    continue
                segs["segment_id"] = [f"{name_gis}_{counter[name_gis] + i}" for i in range(len(segs))]
                counter[name_gis] += len(segs)
                segs["name_gis"] = name_gis
                segs["name_user"] = row["name_user"]
                segs["segment_length"] = seg_l_f
                all_segments.append(segs)

            try:
                dt_s = (datetime.datetime.now(_OSLO_TZ) if _OSLO_TZ else datetime.datetime.now()) - t0
                _log_line(base_dir, log_fn, f"Segmented {name_gis} in {dt_s.total_seconds():.2f}s")
            except Exception:
                pass

        if not all_segments:
            _log_line(base_dir, log_fn, "No segments produced.")
            return

        seg_all = gpd.GeoDataFrame(pd.concat(all_segments, ignore_index=True), geometry="geometry", crs=lines_df.crs)
        write_parquet("tbl_segments", seg_all)
        _log_line(base_dir, log_fn, "Segments saved (Parquet).")

    def intersection_with_geocode_data(asset_df, segment_df, geom_type):
        _log_line(base_dir, log_fn, f"Processing {geom_type} intersections")
        asset_filtered = asset_df[asset_df.geometry.geom_type == geom_type]
        if asset_filtered.empty:
            return gpd.GeoDataFrame()
        return gpd.sjoin(segment_df, asset_filtered, how="inner", predicate="intersects")

    def build_stacked_data():
        _log_line(base_dir, log_fn, "Building tbl_segment_stacked (Parquet)…")

        asset_data = read_parquet_or_none("tbl_asset_object", needs_geometry=True)
        # Asset group is a lookup table; geometry is not required for the merge.
        group_cols = [
            "id",
            "name_gis_assetgroup",
            "total_asset_objects",
            "importance",
            "susceptibility",
            "sensitivity",
            "sensitivity_code",
            "sensitivity_description",
        ]
        group_data = read_parquet_or_none("tbl_asset_group", columns=group_cols, needs_geometry=False)
        segments = read_parquet_or_none("tbl_segments", needs_geometry=True)

        if asset_data is None or asset_data.empty or segments is None or segments.empty:
            _log_line(base_dir, log_fn, "Missing assets or segments; cannot build segment stacked.")
            return

        if group_data is not None and not group_data.empty:
            merge_cols = [c for c in group_cols if c in group_data.columns]
            if "id" in merge_cols:
                asset_data = asset_data.merge(
                    group_data[merge_cols],
                    left_on="ref_asset_group",
                    right_on="id",
                    how="left",
                )
            else:
                _log_line(base_dir, log_fn, "WARNING: tbl_asset_group is missing 'id'; skipping group merge.")
        else:
            _log_line(base_dir, log_fn, "WARNING: tbl_asset_group missing/unreadable; skipping group merge.")

        segments = segments.set_crs(workingprojection_epsg, allow_override=True)
        asset_data = asset_data.set_crs(workingprojection_epsg, allow_override=True)

        parts = []
        for gt in asset_data.geometry.geom_type.unique():
            parts.append(intersection_with_geocode_data(asset_data, segments, gt))
        stacked = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if stacked.empty:
            _log_line(base_dir, log_fn, "No segment intersections.")
            return

        stacked = gpd.GeoDataFrame(stacked, geometry="geometry", crs=workingprojection_epsg)
        stacked.reset_index(drop=True, inplace=True)
        stacked["fid"] = stacked.index

        classes = read_config_classification(base_dir / "config.ini")
        if "sensitivity" in stacked.columns:
            stacked, codecol, desccol = apply_classification_to_gdf(stacked, "sensitivity", classes)
            if codecol != "sensitivity_code":
                stacked.rename(columns={codecol: "sensitivity_code"}, inplace=True)
            if desccol != "sensitivity_description":
                stacked.rename(columns={desccol: "sensitivity_description"}, inplace=True)

        write_parquet("tbl_segment_stacked", stacked)
        _log_line(base_dir, log_fn, f"tbl_segment_stacked rows: {len(stacked)}")

    def build_flat_data():
        _log_line(base_dir, log_fn, "Building tbl_segment_flat (Parquet)…")
        stacked = read_parquet_or_none("tbl_segment_stacked")
        if stacked is None or stacked.empty:
            _log_line(base_dir, log_fn, "No stacked segment data.")
            return

        # Only aggregate fields that exist (if group merge was skipped, these may be missing).
        agg: dict[str, object] = {
            "name_gis": "first",
            "segment_id": "first",
            "geometry": "first",
        }
        for col in ("importance", "sensitivity", "susceptibility"):
            if col in stacked.columns:
                agg[col] = ["min", "max"]
            else:
                _log_line(base_dir, log_fn, f"NOTE: '{col}' missing in tbl_segment_stacked; skipping in flat stats.")
        flat = stacked.groupby("segment_id").agg(agg)
        flat.columns = ["_".join(c).strip() for c in flat.columns]
        rename_map = {"name_gis_first": "name_gis", "geometry_first": "geometry"}
        flat.rename(columns=rename_map, inplace=True)
        flat.reset_index(inplace=True)
        if "segment_id_first" in flat.columns:
            flat.drop(columns=["segment_id_first"], inplace=True)

        flat = gpd.GeoDataFrame(flat, geometry="geometry", crs=stacked.crs)

        classes = read_config_classification(base_dir / "config.ini")
        if "sensitivity_min_min" in flat.columns:
            flat["sensitivity_min"] = flat.get("sensitivity_min", flat["sensitivity_min_min"])
            flat.drop(columns=["sensitivity_min_min"], inplace=True)
        if "sensitivity_max_max" in flat.columns:
            flat["sensitivity_max"] = flat.get("sensitivity_max", flat["sensitivity_max_max"])
            flat.drop(columns=["sensitivity_max_max"], inplace=True)

        if "sensitivity_min" in flat.columns:
            flat, cmin, dmin = apply_classification_to_gdf(flat, "sensitivity_min", classes, code_suffix="min")
            if cmin != "sensitivity_code_min":
                flat.rename(columns={cmin: "sensitivity_code_min"}, inplace=True)
            if dmin != "sensitivity_description_min":
                flat.rename(columns={dmin: "sensitivity_description_min"}, inplace=True)
        if "sensitivity_max" in flat.columns:
            flat, cmax, dmax = apply_classification_to_gdf(flat, "sensitivity_max", classes, code_suffix="max")
            if cmax != "sensitivity_code_max":
                flat.rename(columns={cmax: "sensitivity_code_max"}, inplace=True)
            if dmax != "sensitivity_description_max":
                flat.rename(columns={dmax: "sensitivity_description_max"}, inplace=True)

        write_parquet("tbl_segment_flat", flat)
        _log_line(base_dir, log_fn, f"tbl_segment_flat rows: {len(flat)}")

    _log_line(base_dir, log_fn, "LINES PROCESS START (Parquet)")
    progress_fn(1.0)
    progress_fn(8.0)
    process_and_buffer_lines()
    progress_fn(22.0)
    progress_fn(35.0)
    progress_fn(52.0)
    create_segments_from_buffered_lines()
    progress_fn(64.0)
    progress_fn(70.0)
    progress_fn(78.0)
    build_stacked_data()
    progress_fn(82.0)
    progress_fn(85.0)
    progress_fn(94.0)
    build_flat_data()
    progress_fn(98.0)
    progress_fn(100.0)
    _log_line(base_dir, log_fn, "LINES PROCESS COMPLETED")


def run_analysis_process(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    # Embedded (minimal) analysis processor so we can remove analysis_process.py.
    # This intentionally avoids importing heavy GIS modules at processing_pipeline_run import time.
    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from analysis_setup import (
        DEFAULT_ANALYSIS_GEOCODE,
        AnalysisStorage,
        analysis_flat_path,
        analysis_stacked_path,
        find_dataset_dir,
        find_parquet_file,
        _load_runtime_data_stack as _analysis_load_deps,
    )
    # analysis_setup keeps pd/gpd/np as lazy module-level globals (None until loaded).
    # Populate them now so AnalysisStorage and friends can call pd.DataFrame etc.
    _analysis_load_deps()

    class AssetAnalyzer:
        """Run the actual analysis processing (clipping tbl_flat/tbl_stacked to polygons)."""

        def __init__(self, base_dir: Path, cfg_local, storage_epsg: int = 4326) -> None:
            self.base_dir = base_dir
            self.cfg = cfg_local
            self.storage_epsg = storage_epsg or 4326
            try:
                self.area_epsg = int(str(cfg_local["DEFAULT"].get("area_projection_epsg", "3035")))
            except Exception:
                self.area_epsg = 3035

            self._DEFAULT_GEOCODE = DEFAULT_ANALYSIS_GEOCODE
            self._find_parquet_file = find_parquet_file
            self._find_dataset_dir = find_dataset_dir
            self.analysis_flat_path = analysis_flat_path(base_dir, cfg_local)
            self.analysis_stacked_path = analysis_stacked_path(base_dir, cfg_local)

            self._flat_dataset: gpd.GeoDataFrame | None = None
            self._stacked_src: str | None = None

        def _load_flat_dataset(self) -> gpd.GeoDataFrame:
            if self._flat_dataset is not None:
                return self._flat_dataset
            path = self._find_parquet_file(self.base_dir, self.cfg, "tbl_flat.parquet")
            if not path:
                raise FileNotFoundError("Presentation table missing (tbl_flat.parquet).")
            gdf = gpd.read_parquet(path)
            if gdf.crs is None:
                gdf.set_crs(epsg=4326, inplace=True, allow_override=True)
            self._flat_dataset = gdf
            return gdf

        def _stacked_source(self) -> str:
            """Path to the stacked dataset, as a pyarrow source. Never read whole."""
            if self._stacked_src is not None:
                return self._stacked_src
            path = self._find_dataset_dir(self.base_dir, self.cfg, "tbl_stacked")
            if not path:
                raise FileNotFoundError("Stacked table missing (tbl_stacked).")
            self._stacked_src = str(path)
            return self._stacked_src

        def _stacked_rows_for_codes(self, codes, geocode: str) -> "pd.DataFrame":
            """Stacked attribute rows for a bounded set of cell codes.

            Reads column-projected and filtered on (layer, code) rather than
            materialising the table. The previous implementation loaded every
            partition into the parent with one gpd.read_parquet and filtered
            afterwards; on a large project that is tens of GB in the orchestrator
            process. See learning.md "Parent-side memory in the pipeline".
            """
            import pyarrow.dataset as ds
            import pyarrow.compute as pc

            codes = [str(c) for c in codes]
            if not codes:
                return pd.DataFrame()

            dataset = ds.dataset(self._stacked_source(), format="parquet")
            present = set(dataset.schema.names)
            wanted = [c for c in present if c != "geometry"]

            flt = pc.field("code").isin(codes)
            if "name_gis_geocodegroup" in present and geocode:
                flt = flt & (pc.field("name_gis_geocodegroup") == geocode)
            df = dataset.to_table(columns=wanted, filter=flt).to_pandas()
            if not df.empty:
                df["code"] = df["code"].astype(str)
            return df

        @staticmethod
        def _subset_by_polygon(gdf: gpd.GeoDataFrame, polygon) -> gpd.GeoDataFrame:
            if gdf.empty:
                return gdf.iloc[0:0].copy()
            try:
                sindex = gdf.sindex
                candidates = list(sindex.intersection(polygon.bounds))
                subset = gdf.iloc[candidates].copy() if candidates else gdf.iloc[0:0].copy()
            except Exception:
                subset = gdf.copy()
            if subset.empty:
                return subset
            subset = subset[subset.geometry.intersects(polygon)]
            return subset.copy()

        def _clip_to_polygon(
            self,
            base_gdf: gpd.GeoDataFrame,
            polygon,
            group,
            record,
            geocode: str,
            run_id: str,
            run_ts: str,
        ) -> gpd.GeoDataFrame:
            subset = self._subset_by_polygon(base_gdf, polygon)
            if subset.empty:
                return subset.iloc[0:0].copy()

            clipped_geoms = []
            for geom in subset.geometry:
                try:
                    inter = geom.intersection(polygon)
                except Exception:
                    try:
                        inter = geom.buffer(0).intersection(polygon)
                    except Exception:
                        inter = None
                if inter is None or inter.is_empty:
                    clipped_geoms.append(None)
                else:
                    clipped_geoms.append(inter)

            subset = subset.assign(geometry=clipped_geoms)
            subset = subset[subset.geometry.notna()]
            subset = subset[~subset.geometry.is_empty]
            if subset.empty:
                return subset.iloc[0:0].copy()

            subset = gpd.GeoDataFrame(subset, geometry="geometry", crs=base_gdf.crs).copy()
            metric = subset.to_crs(self.area_epsg)
            subset["analysis_area_m2"] = metric.geometry.area.astype("float64")
            subset = subset[subset["analysis_area_m2"] > 0]
            if subset.empty:
                return subset.iloc[0:0].copy()

            base_area = pd.to_numeric(subset.get("area_m2"), errors="coerce")
            with np.errstate(divide="ignore", invalid="ignore"):
                subset["analysis_area_fraction"] = np.where(
                    base_area > 0,
                    subset["analysis_area_m2"] / base_area.astype("float64"),
                    np.nan,
                )

            subset["analysis_group_id"] = getattr(group, "identifier", "")
            subset["analysis_group_name"] = getattr(group, "name", "")
            subset["analysis_polygon_id"] = getattr(record, "identifier", "")
            subset["analysis_polygon_title"] = getattr(record, "title", "")
            subset["analysis_polygon_notes"] = getattr(record, "notes", "")
            subset["analysis_geocode"] = geocode
            subset["analysis_run_id"] = run_id
            subset["analysis_timestamp"] = run_ts
            return subset.reset_index(drop=True)

        def _stacked_for_clip(
            self,
            clipped_flat: gpd.GeoDataFrame,
            geocode: str,
            group,
            record,
            run_id: str,
            run_ts: str,
        ) -> gpd.GeoDataFrame:
            """Expand a clipped tbl_flat subset back to one row per (cell, asset).

            The clip itself is a per-CELL operation: tbl_stacked's geometry was
            always the cell's, so clipping it row by row re-did the same
            intersection once per asset. Clipping tbl_flat (one row per cell) and
            then attaching the stacked attribute rows gives identical geometry and
            identical analysis_area_m2, without a geometry column in tbl_stacked.

            One deliberate consequence: cells that flatten's sliver cleanup
            removed from tbl_flat (area below flatten_sliver_min_area_m2, 1 m² by
            default) no longer reach the stacked result either. The two analysis
            tables now agree on which cells exist.
            """
            if clipped_flat is None or clipped_flat.empty:
                return self._empty_stacked_result()

            keep = [c for c in ("code", "geometry", "analysis_area_m2", "area_m2")
                    if c in clipped_flat.columns]
            per_cell = gpd.GeoDataFrame(clipped_flat[keep].copy(), geometry="geometry",
                                        crs=clipped_flat.crs)
            per_cell["code"] = per_cell["code"].astype(str)
            if per_cell["code"].duplicated().any():
                # Only reachable when flatten exploded MultiPolygons into parts:
                # re-unite the parts so the join stays one row per (cell, asset).
                agg = per_cell.groupby("code", sort=False).agg(
                    analysis_area_m2=("analysis_area_m2", "sum"),
                    area_m2=("area_m2", "first"),
                )
                geoms = per_cell.groupby("code", sort=False)["geometry"].apply(
                    lambda s: s.union_all() if hasattr(s, "union_all") else s.unary_union
                )
                per_cell = gpd.GeoDataFrame(
                    agg.join(geoms).reset_index(), geometry="geometry", crs=clipped_flat.crs
                )

            attrs = self._stacked_rows_for_codes(per_cell["code"].tolist(), geocode)
            if attrs.empty:
                return self._empty_stacked_result()

            # tbl_flat is the authority on per-cell area (tbl_stacked no longer
            # carries it), so drop any stale copy before the join.
            attrs = attrs.drop(columns=[c for c in ("area_m2",) if c in attrs.columns])
            merged = attrs.merge(per_cell, on="code", how="inner")
            if merged.empty:
                return self._empty_stacked_result()

            subset = gpd.GeoDataFrame(merged, geometry="geometry", crs=clipped_flat.crs)
            base_area = pd.to_numeric(subset.get("area_m2"), errors="coerce")
            with np.errstate(divide="ignore", invalid="ignore"):
                subset["analysis_area_fraction"] = np.where(
                    base_area > 0,
                    subset["analysis_area_m2"].astype("float64") / base_area.astype("float64"),
                    np.nan,
                )
            subset["analysis_group_id"] = getattr(group, "identifier", "")
            subset["analysis_group_name"] = getattr(group, "name", "")
            subset["analysis_polygon_id"] = getattr(record, "identifier", "")
            subset["analysis_polygon_title"] = getattr(record, "title", "")
            subset["analysis_polygon_notes"] = getattr(record, "notes", "")
            subset["analysis_geocode"] = geocode
            subset["analysis_run_id"] = run_id
            subset["analysis_timestamp"] = run_ts
            return subset.reset_index(drop=True)

        def _empty_stacked_result(self) -> gpd.GeoDataFrame:
            """An empty frame with the stacked-analysis schema, taken from the
            dataset's own parquet schema so readers see the same columns whether
            or not any polygon matched."""
            import pyarrow.dataset as ds

            try:
                names = [n for n in ds.dataset(self._stacked_source(), format="parquet").schema.names
                         if n != "geometry"]
            except Exception:
                names = ["code"]
            cols = names + ["area_m2", "geometry", "analysis_area_m2", "analysis_area_fraction",
                            "analysis_group_id", "analysis_group_name", "analysis_polygon_id",
                            "analysis_polygon_title", "analysis_polygon_notes", "analysis_geocode",
                            "analysis_run_id", "analysis_timestamp"]
            cols = list(dict.fromkeys(cols))
            return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=f"EPSG:{self.storage_epsg}")

        def _write_analysis_output(self, path: Path, group_id: str, new_gdf: gpd.GeoDataFrame) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                try:
                    existing = gpd.read_parquet(path)
                except Exception:
                    existing = gpd.GeoDataFrame(columns=new_gdf.columns, geometry="geometry", crs=new_gdf.crs)
            else:
                existing = gpd.GeoDataFrame(columns=new_gdf.columns, geometry="geometry", crs=new_gdf.crs)

            if "analysis_group_id" in existing.columns:
                mask = existing["analysis_group_id"].astype(str).fillna("") != str(group_id)
                existing = existing.loc[mask].reset_index(drop=True)
            else:
                existing = existing.iloc[0:0].copy()

            # Skip empty frames before concat: a freshly-built `existing` has
            # all-NA columns (no rows), and pandas 3.x warns then changes dtype
            # behaviour for that case.
            parts = [df for df in (existing, new_gdf) if df is not None and not df.empty]
            if not parts:
                combined = existing
            elif len(parts) == 1:
                combined = parts[0].reset_index(drop=True).copy()
            else:
                combined = pd.concat(parts, ignore_index=True)
            if not isinstance(combined, gpd.GeoDataFrame):
                combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=new_gdf.crs)
            combined.to_parquet(path, index=False)

        def run_group_analysis(
            self,
            group,
            records,
            geocode: str | None = None,
            progress_callback: Callable[[int, int], None] | None = None,
        ) -> dict:
            if not records:
                raise ValueError("No analysis polygons selected.")

            category = self._DEFAULT_GEOCODE
            flat_base = self._load_flat_dataset()
            # tbl_stacked is not loaded here — it is read per polygon, scoped to the
            # cells that polygon actually touches (_stacked_rows_for_codes).
            self._stacked_source()

            if "name_gis_geocodegroup" in flat_base.columns:
                flat_base = flat_base[flat_base["name_gis_geocodegroup"].astype(str).str.strip() == category].copy()

            run_id = uuid.uuid4().hex
            run_ts = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat()

            total_records = len(records)
            if progress_callback is not None:
                try:
                    progress_callback(0, total_records)
                except Exception:
                    pass

            flat_results: list[gpd.GeoDataFrame] = []
            stacked_results: list[gpd.GeoDataFrame] = []

            for record_index, record in enumerate(records, start=1):
                poly_storage = gpd.GeoDataFrame(
                    [{"geometry": getattr(record, "geometry", None)}],
                    geometry="geometry",
                    crs=f"EPSG:{self.storage_epsg}",
                )
                polygon = poly_storage.to_crs(flat_base.crs).geometry.iloc[0]

                clipped_flat = self._clip_to_polygon(flat_base, polygon, group, record, category, run_id, run_ts)
                if not clipped_flat.empty:
                    flat_results.append(clipped_flat)

                clipped_stacked = self._stacked_for_clip(clipped_flat, category, group, record, run_id, run_ts)
                if not clipped_stacked.empty:
                    stacked_results.append(clipped_stacked)

                if progress_callback is not None:
                    try:
                        progress_callback(record_index, total_records)
                    except Exception:
                        pass

            extra_cols = [
                "analysis_group_id",
                "analysis_group_name",
                "analysis_polygon_id",
                "analysis_polygon_title",
                "analysis_polygon_notes",
                "analysis_geocode",
                "analysis_run_id",
                "analysis_timestamp",
                "analysis_area_m2",
                "analysis_area_fraction",
            ]

            if flat_results:
                flat_gdf = gpd.GeoDataFrame(
                    pd.concat(flat_results, ignore_index=True),
                    geometry="geometry",
                    crs=flat_results[0].crs,
                )
            else:
                flat_gdf = gpd.GeoDataFrame(
                    columns=list(flat_base.columns) + extra_cols,
                    geometry="geometry",
                    crs=flat_base.crs,
                )

            if stacked_results:
                stacked_gdf = gpd.GeoDataFrame(
                    pd.concat(stacked_results, ignore_index=True),
                    geometry="geometry",
                    crs=stacked_results[0].crs,
                )
            else:
                stacked_gdf = self._empty_stacked_result()

            flat_gdf = flat_gdf.reset_index(drop=True)
            stacked_gdf = stacked_gdf.reset_index(drop=True)

            self._write_analysis_output(self.analysis_flat_path, getattr(group, "identifier", ""), flat_gdf)
            self._write_analysis_output(self.analysis_stacked_path, getattr(group, "identifier", ""), stacked_gdf)

            return {
                "analysis_group_id": getattr(group, "identifier", ""),
                "analysis_group_name": getattr(group, "name", ""),
                "analysis_geocode": category,
                "flat_path": str(self.analysis_flat_path),
                "stacked_path": str(self.analysis_stacked_path),
                "flat_rows": int(len(flat_gdf)),
                "stacked_rows": int(len(stacked_gdf)),
                "run_id": run_id,
                "run_timestamp": run_ts,
            }

    def set_progress(v: float) -> None:
        try:
            v = float(v)
        except Exception:
            return
        progress_fn(max(0.0, min(100.0, v)))

    _log_line(base_dir, log_fn, "ANALYSIS PROCESS START")
    set_progress(1.0)

    storage = AnalysisStorage(base_dir, cfg)
    analyzer = AssetAnalyzer(base_dir, cfg)
    set_progress(5.0)

    groups = storage.list_groups()
    polygon_counts: dict[str, int] = {}
    total_polygons = 0
    for g in groups:
        try:
            count = len(storage.list_records(g.identifier))
        except Exception:
            count = 0
        polygon_counts[g.identifier] = count
        total_polygons += count

    _log_line(base_dir, log_fn, f"Found {len(groups)} analysis group(s) with {total_polygons} polygon(s) total.")

    work_groups = [g for g in groups if polygon_counts.get(g.identifier, 0) > 0]
    total_work = len(work_groups)
    if total_work == 0:
        _log_line(base_dir, log_fn, "No study area polygons found; nothing to do. Use the 'Set up analysis' tool first.")
        set_progress(0.0)
        return

    GROUP_PHASE_MAX = 90.0
    group_range = GROUP_PHASE_MAX / float(total_work)

    processed = 0
    skipped = len(groups) - total_work
    failed = 0

    for idx, group in enumerate(work_groups, start=1):
        count = polygon_counts.get(group.identifier, 0)
        group_start = (idx - 1) * group_range
        group_end = idx * group_range
        set_progress(group_start)
        _log_line(base_dir, log_fn, f"Processing group '{group.name}' ({group.identifier}) with {count} polygon(s)...")

        def _on_record_progress(done: int, total: int) -> None:
            if total <= 0:
                return
            within_group = done / float(total)
            set_progress(group_start + (within_group * group_range))

        try:
            result = analyzer.run_group_analysis(
                group,
                storage.list_records(group.identifier),
                geocode=getattr(group, "default_geocode", None),
                progress_callback=_on_record_progress,
            )
            _log_line(
                base_dir,
                log_fn,
                f"Completed group '{group.name}': flat_rows={result.get('flat_rows')} stacked_rows={result.get('stacked_rows')}",
            )
            processed += 1
        except Exception as exc:
            failed += 1
            _log_line(base_dir, log_fn, f"ERROR processing group '{group.name}' ({group.identifier}): {exc}")
        finally:
            set_progress(group_end)

    set_progress(GROUP_PHASE_MAX)
    _log_line(base_dir, log_fn, f"COMPLETED: processed_groups={processed} skipped_groups={skipped} failed_groups={failed}")
    set_progress(95.0)
    set_progress(100.0)
    _log_line(base_dir, log_fn, "ANALYSIS PROCESS COMPLETED")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


_STAGE_NAMES: tuple[str, ...] = ("data", "classification", "tiles", "qgis", "lines", "analysis")

# First-run fallback. Units are arbitrary but proportional to typical wall
# clock seconds, tuned from observed MESA runs (tiles is the dominant stage,
# not the lightest as the previous static table claimed). After the first
# real run, observed durations from tbl_stage_runtime replace these.
_DEFAULT_STAGE_WEIGHTS: dict[str, float] = {
    "data": 600.0,
    "classification": 240.0,
    "tiles": 1200.0,
    "qgis": 12.0,
    "lines": 180.0,
    "analysis": 300.0,
}


def _stage_runtime_path(base_dir: Path) -> Path:
    return base_dir / "output" / "geoparquet" / "tbl_stage_runtime.parquet"


def _read_recent_stage_durations(
    base_dir: Path, *, recent_n: int = 5
) -> dict[str, float]:
    """Return mean duration_seconds per stage from the most recent clean
    completions. Missing stages are absent from the result; the caller is
    expected to fall back to _DEFAULT_STAGE_WEIGHTS for those."""
    path = _stage_runtime_path(base_dir)
    if not path.exists():
        return {}
    try:
        import pandas as pd
        df = pd.read_parquet(path)
    except Exception:
        return {}
    if df.empty or "stage" not in df.columns or "duration_seconds" not in df.columns:
        return {}
    if "had_error" in df.columns:
        df = df[~df["had_error"].astype(bool)]
    if "was_cancelled" in df.columns:
        df = df[~df["was_cancelled"].astype(bool)]
    if df.empty:
        return {}
    out: dict[str, float] = {}
    for stage, sub in df.groupby("stage"):
        if "started_utc" in sub.columns:
            sub = sub.sort_values("started_utc").tail(recent_n)
        else:
            sub = sub.tail(recent_n)
        try:
            mean = float(sub["duration_seconds"].mean())
        except Exception:
            continue
        if mean > 0:
            out[str(stage)] = mean
    return out


def _append_stage_runtime(
    base_dir: Path,
    rows: list[dict],
    log_fn: Callable[[str], None],
) -> None:
    """Append measured per-stage durations to the per-project learning
    table. Tolerates a missing pandas import or a corrupt file by logging a
    one-line warning and giving up - this is purely a learning cache."""
    if not rows:
        return
    try:
        import pandas as pd
    except Exception:
        return
    path = _stage_runtime_path(base_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _log_line(base_dir, log_fn,
                  f"WARNING: cannot create {path.parent} for stage runtime: {e}")
        return
    new_df = pd.DataFrame(rows)
    try:
        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_parquet(path, index=False)
    except Exception as e:
        _log_line(base_dir, log_fn,
                  f"WARNING: could not write stage runtime history ({path.name}): {e}")


def run_selected(
    base_dir: Path,
    cfg: configparser.ConfigParser,
    plan: ProcessPlan,
    log_fn: Callable[[str], None],
    progress_fn: Callable[[float], None],
) -> None:
    selected = [
        ("data", plan.run_data),
        ("classification", plan.run_classification),
        ("tiles", plan.run_tiles),
        ("qgis", plan.run_qgis),
        ("lines", plan.run_lines),
        ("analysis", plan.run_analysis),
    ]
    active = [name for name, enabled in selected if enabled]
    if not active:
        _log_line(base_dir, log_fn, "Nothing selected; exiting.")
        progress_fn(0.0)
        return

    had_errors = False
    _log_line(base_dir, log_fn, "[Process] STARTED")
    caf = _caffeinate_start(base_dir, cfg, log_fn)

    # Inter-stage cancel gate. Without this, a cancel that fires inside e.g.
    # the Data stage gets absorbed by the per-stage `except Exception` below
    # and the next stage starts anyway. Call _bail_if_cancelled() between
    # stages so cancel actually stops the pipeline.
    def _is_cancelled() -> bool:
        try:
            import processing_internal as dpi
            return bool(dpi.is_cancelled())
        except Exception:
            return False

    def _bail_if_cancelled() -> None:
        if not _is_cancelled():
            return
        try:
            import processing_internal as dpi
            raise getattr(dpi, "ProcessingCancelled", RuntimeError)("Cancelled by operator")
        except ImportError:
            raise RuntimeError("Cancelled by operator")

    # Wipe existing tiles ONLY when a stage that FEEDS them (Data or Classification)
    # was reprocessed but Tiles was left unchecked — otherwise the old tiles would
    # silently misalign with the new results. A lines/analysis-only run does NOT
    # touch the tiled data, so its tiles are not stale; wiping them there left the
    # Maps Overview (geocode list comes from the mbtiles filenames) and the
    # Segmentation map empty. See learning.md "Lines/analysis-only run wiped Maps tiles".
    if (plan.run_data or plan.run_classification) and not plan.run_tiles:
        mbt_dir = base_dir / "output" / "mbtiles"
        try:
            stale = list(mbt_dir.glob("*.mbtiles")) if mbt_dir.is_dir() else []
        except OSError:
            stale = []
        if stale:
            try:
                shutil.rmtree(mbt_dir)
                _log_line(base_dir, log_fn,
                          f"[Process] Tiles unchecked: removed {len(stale)} stale "
                          f"mbtiles file(s) from {mbt_dir}")
            except OSError as exc:
                _log_line(base_dir, log_fn,
                          f"WARNING: could not remove stale tiles in {mbt_dir}: {exc}")

    # Weighted progress allocation, calibrated from this project's own
    # history. _read_recent_stage_durations returns mean seconds per stage
    # from the last few clean completions; _DEFAULT_STAGE_WEIGHTS fills in
    # any stage we haven't observed yet. After each successful run we append
    # measured durations to tbl_stage_runtime.parquet so subsequent runs get
    # progressively more accurate proportions.
    observed = _read_recent_stage_durations(base_dir)
    weights: dict[str, float] = {
        name: float(observed.get(name) or _DEFAULT_STAGE_WEIGHTS.get(name, 1.0))
        for name in _STAGE_NAMES
    }
    if observed:
        seen = ", ".join(f"{n}={observed[n]:.0f}s" for n in _STAGE_NAMES if n in observed)
        _log_line(base_dir, log_fn,
                  f"[Process] Progress weights from history: {seen}")

    # Per-stage runtime measurements. Appended to tbl_stage_runtime at the
    # end of the run so future runs can self-calibrate.
    run_id = uuid.uuid4().hex[:12]
    runtime_rows: list[dict] = []

    def _record_stage(stage: str, started_iso: str, t0: float,
                      had_error: bool) -> None:
        try:
            runtime_rows.append({
                "run_id": run_id,
                "stage": stage,
                "started_utc": started_iso,
                "duration_seconds": float(time.monotonic() - t0),
                "had_error": bool(had_error),
                "was_cancelled": _is_cancelled(),
            })
        except Exception:
            pass

    total_weight = sum(weights.get(name, 1.0) for name in active)
    if total_weight <= 0:
        total_weight = float(len(active))

    ranges: dict[str, tuple[float, float]] = {}
    cursor = 0.0
    for name in ["data", "classification", "tiles", "qgis", "lines", "analysis"]:
        if name not in active:
            continue
        w = max(0.0, float(weights.get(name, 1.0)))
        span = (w / total_weight) * 100.0
        start = cursor
        end = min(100.0, start + span)
        ranges[name] = (start, end)
        cursor = end

    def make_slice_progress(start: float, end: float) -> Callable[[float], None]:
        span = max(0.0, float(end) - float(start))

        def _slice(p: float) -> None:
            p = max(0.0, min(100.0, float(p)))
            progress_fn(min(100.0, float(start) + (p / 100.0) * span))

        return _slice

    def _now_iso() -> str:
        return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).replace(microsecond=0).isoformat() + "Z"

    try:
        _bail_if_cancelled()
        if plan.run_data:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("data", (0.0, 100.0))
                sub_summary = ", ".join([
                    name for name, on in [("prep", plan.run_prep),
                                           ("intersect", plan.run_intersect),
                                           ("flatten", plan.run_flatten),
                                           ("segment", plan.run_segment)]
                    if on
                ]) or "(none)"
                _log_line(base_dir, log_fn,
                          f"[Process] Progress range data: {s:.1f}% -> {e:.1f}% (sub-stages: {sub_summary})")
                run_data_process(
                    base_dir,
                    log_fn,
                    make_slice_progress(s, e),
                    explode_flat_multipolygons=bool(plan.explode_flat_multipolygons),
                    run_prep=bool(plan.run_prep),
                    run_intersect=bool(plan.run_intersect),
                    run_flatten=bool(plan.run_flatten),
                    run_segment=bool(plan.run_segment),
                    segment_layers=list(plan.segment_layers) if plan.segment_layers else None,
                    segment_mode=str(plan.segment_mode or ""),
                    segment_n_clusters=int(plan.segment_n_clusters or 0),
                    cleanup_slivers=bool(plan.cleanup_slivers),
                )
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: data processing failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("data", _started_iso, _t0, _err)

        _bail_if_cancelled()
        if plan.run_classification:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("classification", (0.0, 100.0))
                _log_line(base_dir, log_fn, f"[Process] Progress range classification: {s:.1f}% -> {e:.1f}%")
                gpq = parquet_dir(base_dir, cfg)
                if not _exists_any([gpq / "tbl_stacked", gpq / "tbl_stacked.parquet"]):
                    # Soft skip: classification needs tbl_stacked (from Intersect).
                    # Honour a partial rerun rather than failing the whole batch.
                    _log_line(base_dir, log_fn,
                              "Classification: skipped - tbl_stacked is missing. "
                              "Run Intersect (or Data processing end-to-end) first.")
                else:
                    run_classification_process(base_dir, cfg, log_fn, make_slice_progress(s, e))
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: classification failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("classification", _started_iso, _t0, _err)

        _bail_if_cancelled()
        if plan.run_tiles:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("tiles", (0.0, 100.0))
                _log_line(base_dir, log_fn, f"[Process] Progress range tiles: {s:.1f}% -> {e:.1f}%")
                gpq = parquet_dir(base_dir, cfg)
                if not _exists_any([gpq / "tbl_flat.parquet"]):
                    # Soft skip: user opted in to tiles but the upstream artifact
                    # is not on disk. Honour the rerun-parts intent rather than
                    # failing the whole batch.
                    _log_line(base_dir, log_fn,
                              "Tiles: skipped - tbl_flat.parquet is missing. "
                              "Run Flatten (or Data processing end-to-end) first.")
                else:
                    run_tiles_process(base_dir, cfg, log_fn, make_slice_progress(s, e))
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: raster tiles failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("tiles", _started_iso, _t0, _err)

        _bail_if_cancelled()
        if plan.run_qgis:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("qgis", (0.0, 100.0))
                _log_line(base_dir, log_fn, f"[Process] Progress range QGIS: {s:.1f}% -> {e:.1f}%")
                gpq = parquet_dir(base_dir, cfg)
                if not (gpq / "tbl_flat.parquet").is_file():
                    _log_line(base_dir, log_fn,
                              "QGIS project: skipped - tbl_flat.parquet is missing. "
                              "Run Flatten (or Data processing end-to-end) first.")
                else:
                    run_qgis_process(base_dir, cfg, log_fn, make_slice_progress(s, e))
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: QGIS project generation failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("qgis", _started_iso, _t0, _err)

        _bail_if_cancelled()
        if plan.run_lines:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("lines", (0.0, 100.0))
                _log_line(base_dir, log_fn, f"[Process] Progress range lines: {s:.1f}% -> {e:.1f}%")
                run_lines_process(base_dir, cfg, log_fn, make_slice_progress(s, e))
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: lines processing failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("lines", _started_iso, _t0, _err)

        _bail_if_cancelled()
        if plan.run_analysis:
            _t0 = time.monotonic()
            _started_iso = _now_iso()
            _err = False
            try:
                s, e = ranges.get("analysis", (0.0, 100.0))
                _log_line(base_dir, log_fn, f"[Process] Progress range analysis: {s:.1f}% -> {e:.1f}%")
                run_analysis_process(base_dir, cfg, log_fn, make_slice_progress(s, e))
            except Exception as exc:
                if not _is_cancelled():
                    _err = True
                    _log_line(base_dir, log_fn, f"ERROR: analysis processing failed: {exc}")
                    had_errors = True
            finally:
                _record_stage("analysis", _started_iso, _t0, _err)

        _bail_if_cancelled()
        progress_fn(100.0)
        _log_line(base_dir, log_fn, "[Process] FAILED" if had_errors else "[Process] COMPLETED")
    finally:
        # Always persist what we measured and release caffeinate, even if a
        # cancel raised mid-pipeline. The learning table filters out cancelled
        # / errored rows when computing future weights.
        _append_stage_runtime(base_dir, runtime_rows, log_fn)
        _caffeinate_stop(base_dir, caf, log_fn)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Qt signal bridge for thread-safe UI updates
# ---------------------------------------------------------------------------


class _RunnerSignals(QObject):
    log_message = Signal(str)
    progress_update = Signal(float)
    task_finished = Signal()
    # Emitted from the worker thread (via the pause observer) when the
    # worker actually transitions in/out of the paused state. Used to swap
    # the Pause button caption between "Pause" and "Continue".
    pause_state_changed = Signal(bool)


def _shared_window_icon(base_dir: Path) -> QIcon:
    for candidate in (
        base_dir / "system_resources" / "icon.png",
        base_dir / "system_resources" / "mesa.ico",
    ):
        try:
            if candidate.exists():
                icon = QIcon(str(candidate))
                if not icon.isNull():
                    return icon
        except Exception:
            pass
    return QIcon()


# ---------------------------------------------------------------------------
# ProcessRunnerWindow (PySide6)
# ---------------------------------------------------------------------------


class ProcessRunnerWindow(QMainWindow):
    def __init__(self, base_dir: Path, cfg: configparser.ConfigParser, parent=None):
        super().__init__(parent)
        self._base_dir = base_dir
        self._cfg = cfg
        self._signals = _RunnerSignals()
        self._tail_state: dict[str, int] = {}
        # Flips True when the current run ended via operator cancel, so
        # _on_task_finished can show a distinct terminal state.
        self._was_cancelled: bool = False

        self.setWindowTitle("MESA \u2013 Process all")
        self.resize(1100, 600)
        self.setMinimumSize(900, 480)

        try:
            icon = _shared_window_icon(base_dir)
            if not icon.isNull():
                self.setWindowIcon(icon)
        except Exception:
            pass

        # Central widget
        central = QWidget(objectName="CentralHost")
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # Exit sits top-right, above the log.
        exit_row = QHBoxLayout()
        exit_row.addStretch()
        exit_btn = QPushButton("Exit")
        exit_btn.setProperty("role", "exit")
        exit_btn.clicked.connect(self.close)
        exit_row.addWidget(exit_btn)
        layout.addLayout(exit_row)

        # Log area
        log_group = QGroupBox("Log output")
        log_lay = QVBoxLayout(log_group)
        self._log_widget = QPlainTextEdit()
        self._log_widget.setReadOnly(True)
        # Cap log height so the per-stage checkbox grid below stays visible.
        self._log_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._log_widget.setMinimumHeight(90)
        self._log_widget.setMaximumHeight(180)
        log_lay.addWidget(self._log_widget)
        layout.addWidget(log_group)

        # Progress bar row
        prog_row = QHBoxLayout()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%p%")
        self._progress_bar.setAlignment(Qt.AlignCenter)
        self._progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        prog_row.addWidget(self._progress_bar, stretch=1)
        layout.addLayout(prog_row)

        # Availability
        avail_data = detect_data_processing(base_dir, cfg)
        avail_classification = detect_classification_processing(base_dir, cfg)
        avail_tiles = detect_tiles_processing(base_dir, cfg)
        avail_qgis = detect_qgis_processing(base_dir, cfg)
        avail_lines = detect_lines_processing(base_dir, cfg)
        avail_analysis = detect_analysis_processing(base_dir, cfg)

        gpq = parquet_dir(base_dir, cfg)
        tiles_flat_exists = _exists_any([gpq / "tbl_flat.parquet"])
        tiles_default = bool(avail_tiles.available and (tiles_flat_exists or avail_data.available))
        qgis_default = bool(avail_qgis.available and (tiles_flat_exists or avail_data.available))
        stacked_exists = _exists_any([gpq / "tbl_stacked", gpq / "tbl_stacked.parquet"])
        classification_default = bool(avail_classification.available and (stacked_exists or avail_data.available))

        # Stash availability for the Normal-mode worker, which builds a plan
        # straight from these instead of reading checkbox state.
        self._avail_data = avail_data
        self._avail_classification = avail_classification
        self._avail_tiles = avail_tiles
        self._avail_qgis = avail_qgis
        self._avail_lines = avail_lines
        self._avail_analysis = avail_analysis
        self._tiles_flat_exists = tiles_flat_exists
        self._stacked_exists = stacked_exists

        # Mode selector: Normal hides the checkbox grid and runs everything
        # available in one click. Advanced shows the per-stage checkboxes.
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self._rb_normal   = QRadioButton("Normal")
        self._rb_advanced = QRadioButton("Advanced")
        self._rb_normal.setChecked(True)
        # Devtools hook for the screenshot tool: MESA_DEVTOOLS_PROCESS=advanced.
        if os.environ.get("MESA_DEVTOOLS_PROCESS", "").strip().lower() == "advanced":
            QTimer.singleShot(300, lambda: self._rb_advanced.setChecked(True))
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self._rb_normal)
        self._mode_group.addButton(self._rb_advanced)
        mode_row.addWidget(self._rb_normal)
        mode_row.addWidget(self._rb_advanced)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # Info label adapts to the active mode.
        self._info_label = QLabel()
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        # Checkbox grid (only visible in Advanced mode).
        grid_widget = QWidget()
        self._advanced_panel = grid_widget
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(10, 0, 10, 0)

        # Four-column layout (compact — no per-stage hint column, so the dialog
        # stays short on small laptop screens):
        #   col 0: all stages 1-9 (Prep → Analysis) in one column
        #   col 1: visual gap
        #   col 2: Options A (explode/sliver, segment geocodes)
        #   col 3: Options B (segment mode + zones k)
        # A blocked stage shows its reason as a checkbox tooltip; the one message
        # worth shouting — "existing tiles will be DELETED" — lives in a
        # full-width label below the grid (self._lbl_tiles). Stage labels keep
        # their numeric prefixes so the run order stays legible.
        grid.setColumnMinimumWidth(1, 24)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)

        # Row 0: master "Process" checkbox (cascades to data sub-stages + tiles).
        # Status cells stay empty when a stage is ready (the enabled checkbox
        # is signal enough); when something blocks the stage we show the
        # reason instead, so the column only fills up with words worth reading.
        self._cb_data_master = QCheckBox("Process (1. Prep → 7. QGIS project)")
        self._cb_data_master.setTristate(True)
        self._cb_data_master.setEnabled(avail_data.available)
        self._cb_data_master.setChecked(avail_data.available)
        grid.addWidget(self._cb_data_master, 0, 0)
        master_status = "" if avail_data.available else (
            "; ".join(avail_data.reasons) if avail_data.reasons else "Missing inputs")
        if master_status:
            self._cb_data_master.setToolTip(master_status)

        # Options split across two columns to the right of the stages.
        #   A: flatten flags (explode / slivers) + segment geocodes
        #   B: segment mode + zones (k)
        opts_col_a = QVBoxLayout()
        opts_col_a.setContentsMargins(0, 0, 0, 0)
        opts_col_a.setSpacing(2)
        opts_col_b = QVBoxLayout()
        opts_col_b.setContentsMargins(0, 0, 0, 0)
        opts_col_b.setSpacing(2)
        self._cb_data_explode = QCheckBox("Split MultiPolygons in tbl_flat")
        self._cb_data_explode.setChecked(False)
        opts_col_a.addWidget(self._cb_data_explode)
        self._cb_cleanup_slivers = QCheckBox("Drop sliver cells (<1 m²)")
        self._cb_cleanup_slivers.setChecked(True)
        opts_col_a.addWidget(self._cb_cleanup_slivers)

        # Segment (stage 5): which geocode categories to build tbl_segmentation for.
        # Enumerated from tbl_geocode_group; basic_mosaic checked by default,
        # the rest opt-in. Empty selection -> stage default (basic_mosaic).
        self._chk_seg_geocats: dict[str, QCheckBox] = {}
        try:
            import pandas as _pd
            _ggp = self._base_dir / "output" / "geoparquet" / "tbl_geocode_group.parquet"
            _cats = (sorted(_pd.read_parquet(_ggp, columns=["name_gis_geocodegroup"])
                            ["name_gis_geocodegroup"].dropna().astype(str).unique().tolist())
                     if _ggp.exists() else [])
        except Exception:
            _cats = []
        if _cats:
            _seglbl = QLabel("Segment geocodes:")
            _seglbl.setStyleSheet("color: #6a5533; font-size: 10px; padding-top: 4px;")
            opts_col_a.addWidget(_seglbl)
            # basic_mosaic first
            _cats = sorted(_cats, key=lambda c: (c != "basic_mosaic", c))
            # Keep column A at most 8 widgets tall (explode + slivers + label
            # already use 3); spill any further geocode checkboxes into column B
            # so a long geocode list doesn't run the middle column off the dialog.
            _MAX_COL_A = 8
            _col_a_count = 3
            for _c in _cats:
                _scb = QCheckBox(_c)
                _scb.setChecked(_c == "basic_mosaic")
                if _col_a_count < _MAX_COL_A:
                    opts_col_a.addWidget(_scb)
                    _col_a_count += 1
                else:
                    opts_col_b.addWidget(_scb)
                self._chk_seg_geocats[_c] = _scb

        # Segment is signatures-only: a deterministic overlap-signature typology.
        # The former algorithmic clustering ("Clustering"/"Both") was retired and
        # replaced by the Classification tool (Configure -> Classification). No mode
        # to choose here anymore. See code/segmentation.py and learning.md.
        _segnote = QLabel(
            "Segment mode: Signatures (overlap typology).\n"
            "Algorithmic clustering moved to the Classification tool.")
        _segnote.setWordWrap(True)
        _segnote.setToolTip(
            "Segment groups cells by the set of A–E sensitivity codes that co-occur in "
            "them — deterministic and tuning-free. For pattern-based types of place use "
            "Configure → Classification (the Classifications tab in Maps).")
        _segnote.setStyleSheet("color: #6a5533; font-size: 10px; padding-top: 4px;")
        opts_col_b.addWidget(_segnote)

        opts_col_a.addStretch(1)
        opts_col_b.addStretch(1)
        opts_a_host = QWidget(); opts_a_host.setLayout(opts_col_a)
        opts_b_host = QWidget(); opts_b_host.setLayout(opts_col_b)

        # Stage checkboxes — no status column. A blocked stage carries its
        # reason as a tooltip; ready stages need no hint (keeps the dialog short).
        # Each stage column is its own top-packed VBox so a tall Options column
        # never spreads the checkboxes apart vertically.
        def _mk_sub(parent_layout, text, default_checked, avail=None):
            av = avail if avail is not None else avail_data
            cb = QCheckBox("    " + text)  # indent for visual hierarchy
            cb.setEnabled(av.available)
            cb.setChecked(default_checked and av.available)
            if not av.available:
                cb.setToolTip("; ".join(av.reasons) if getattr(av, "reasons", None)
                              else "Missing inputs")
            parent_layout.addWidget(cb)
            return cb

        def _stage_col():
            c = QVBoxLayout()
            c.setContentsMargins(0, 0, 0, 0)
            c.setSpacing(2)
            return c

        # col 0: all stages 1-9 stacked in a single column.
        stage_col = _stage_col()
        self._cb_prep      = _mk_sub(stage_col, "1. Prep (workspace, status)", avail_data.available)
        self._cb_intersect = _mk_sub(stage_col, "2. Intersect (build tbl_stacked)", avail_data.available)
        self._cb_flatten   = _mk_sub(stage_col, "3. Flatten (build tbl_flat)", avail_data.available)
        # Numbering is contiguous: the old "4. Backfill" stage is gone, so
        # everything after it moved up rather than leaving a hole in the list.
        self._cb_segment   = _mk_sub(stage_col, "4. Segment (build tbl_segmentation)", avail_data.available)
        self._cb_classification = _mk_sub(stage_col, "5. Classification (segmv → tbl_seg_mv)",
                                          classification_default, avail=avail_classification)
        self._cb_tiles     = _mk_sub(stage_col, "6. Tiles processing (MBTiles)", tiles_default, avail=avail_tiles)
        if not tiles_flat_exists:
            self._cb_tiles.setToolTip("Run Flatten (or full data) first")
        self._cb_qgis      = _mk_sub(stage_col, "7. QGIS, ArcGIS and web map",
                                     qgis_default, avail=avail_qgis)
        if not tiles_flat_exists:
            self._cb_qgis.setToolTip("Run Flatten (or full data) first")
        self._cb_lines     = _mk_sub(stage_col, "8. Lines processing (segments)",
                                     avail_lines.available, avail=avail_lines)
        self._cb_analysis  = _mk_sub(stage_col, "9. Analysis processing (study areas)",
                                     avail_analysis.available, avail=avail_analysis)
        stage_col.addStretch(1)
        stage_host = QWidget(); stage_host.setLayout(stage_col)

        grid.addWidget(stage_host, 1, 0, Qt.AlignTop)

        # Options: two content columns to the right of the stages.
        opts_label = QLabel("Options")
        opts_label.setStyleSheet("color: #6a5533; font-size: 10px;")
        grid.addWidget(opts_label, 0, 2)
        grid.addWidget(opts_a_host, 1, 2, Qt.AlignTop)
        grid.addWidget(opts_b_host, 1, 3, Qt.AlignTop)
        layout.addWidget(grid_widget)

        # The one dynamic status line kept from the old hint column: a full-width
        # warning shown when leaving Tiles unchecked would delete existing tiles
        # (driven by _sync_tiles_warning). Empty/blank otherwise.
        self._lbl_tiles = QLabel("")
        self._lbl_tiles.setWordWrap(True)
        self._lbl_tiles.setProperty("normal_text", "")
        layout.addWidget(self._lbl_tiles)

        # ----- Master <-> sub cascade -----
        # Use `clicked` (fires only on user interaction, not setCheckState) so
        # programmatic updates don't recurse - no guard flag needed.
        sub_cbs = [self._cb_prep, self._cb_intersect, self._cb_flatten,
                   self._cb_segment, self._cb_classification,
                   self._cb_tiles, self._cb_qgis]

        def _on_master_clicked():
            state = self._cb_data_master.checkState()
            # Tristate cycles user clicks through Unchecked → PartiallyChecked → Checked;
            # treat Partial as "user wants all on".
            if state == Qt.PartiallyChecked:
                state = Qt.Checked
                self._cb_data_master.setCheckState(Qt.Checked)
            new_checked = (state == Qt.Checked)
            for cb in sub_cbs:
                if cb.isEnabled():
                    cb.setChecked(new_checked)
            _sync_data_option()
            _sync_tiles()
            _sync_qgis()

        def _refresh_master_state():
            enabled_subs = [cb for cb in sub_cbs if cb.isEnabled()]
            if not enabled_subs:
                self._cb_data_master.setCheckState(Qt.Unchecked)
                return
            states = [cb.isChecked() for cb in enabled_subs]
            if all(states):
                self._cb_data_master.setCheckState(Qt.Checked)
            elif any(states):
                self._cb_data_master.setCheckState(Qt.PartiallyChecked)
            else:
                self._cb_data_master.setCheckState(Qt.Unchecked)

        def _sync_data_option():
            # Explode option requires Flatten; it's the stage that writes tbl_flat.
            enabled = self._cb_flatten.isChecked() and avail_data.available
            self._cb_data_explode.setEnabled(enabled)
            if not enabled:
                self._cb_data_explode.setChecked(False)

        def _sync_tiles():
            helper_ok = avail_tiles.available
            flatten_ok = self._cb_flatten.isChecked() and avail_data.available
            flat_ok = tiles_flat_exists
            enabled = helper_ok and (flatten_ok or flat_ok)
            self._cb_tiles.setEnabled(enabled)
            if not enabled:
                self._cb_tiles.setChecked(False)

        def _sync_qgis():
            flatten_ok = self._cb_flatten.isChecked() and avail_data.available
            enabled = avail_qgis.available and (flatten_ok or tiles_flat_exists)
            self._cb_qgis.setEnabled(enabled)
            if not enabled:
                self._cb_qgis.setChecked(False)

        def _sync_tiles_warning():
            # Red warning next to Tiles when leaving it unchecked would delete
            # existing tiles at run start. That only happens when a tile-feeding
            # stage (Data or Classification) is also selected; a lines/analysis-only
            # run leaves tiles untouched, so no warning (and no deletion) then.
            mbt_dir = base_dir / "output" / "mbtiles"
            try:
                has_existing = mbt_dir.is_dir() and any(mbt_dir.glob("*.mbtiles"))
            except OSError:
                has_existing = False
            feeds_tiles = any(cb.isChecked() for cb in (
                self._cb_prep, self._cb_intersect, self._cb_flatten,
                self._cb_segment, self._cb_classification))
            if feeds_tiles and (not self._cb_tiles.isChecked()) and has_existing:
                self._lbl_tiles.setText(
                    "Existing tiles in output/mbtiles will be DELETED at run start "
                    "to keep them aligned with new processing results."
                )
                self._lbl_tiles.setStyleSheet("color: #b34a00; font-weight: bold;")
            else:
                self._lbl_tiles.setText(self._lbl_tiles.property("normal_text") or "")
                self._lbl_tiles.setStyleSheet("")

        self._cb_data_master.clicked.connect(_on_master_clicked)
        self._cb_data_master.clicked.connect(_sync_tiles_warning)
        for cb in sub_cbs:
            cb.clicked.connect(_refresh_master_state)
            cb.clicked.connect(_sync_tiles_warning)  # warning depends on data/classification too
        # Flatten controls availability of the explode option and (along with
        # an on-disk tbl_flat) controls Tiles availability.
        self._cb_flatten.clicked.connect(_sync_data_option)
        self._cb_flatten.clicked.connect(_sync_tiles)
        self._cb_flatten.clicked.connect(_sync_qgis)
        # Tiles toggle drives the stale-tiles warning text.
        self._cb_tiles.clicked.connect(_sync_tiles_warning)

        _sync_data_option()
        _sync_tiles()
        _sync_qgis()
        _sync_tiles_warning()
        _refresh_master_state()

        # Button row
        btn_row = QHBoxLayout()
        self._process_btn = QPushButton("Process")
        self._pause_btn = QPushButton("Pause")
        self._cancel_btn = QPushButton("Cancel")
        self._process_btn.setProperty("role", "primary")
        self._cancel_btn.setProperty("role", "danger")
        self._map_btn = QPushButton("Progress map")

        # Pause and Cancel are disabled until a run is in progress.
        self._pause_btn.setEnabled(False)
        self._cancel_btn.setEnabled(False)

        btn_row.addWidget(self._process_btn)
        btn_row.addWidget(self._pause_btn)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._map_btn)
        btn_row.addStretch()
        # Absorb leftover vertical space above the button row so the form
        # sits compactly at the top once the log is capped at 180px.
        layout.addStretch(1)
        layout.addLayout(btn_row)

        # Connect buttons
        self._process_btn.clicked.connect(self._on_process_click)
        self._pause_btn.clicked.connect(self._on_pause_click)
        self._cancel_btn.clicked.connect(self._on_cancel_click)
        self._map_btn.clicked.connect(self._open_progress_map)

        # Mode toggle: hide the per-stage grid + rename the button in Normal.
        def _apply_mode():
            advanced = self._rb_advanced.isChecked()
            self._advanced_panel.setVisible(advanced)
            self._process_btn.setText("Process all selected" if advanced else "Process")
            self._info_label.setText(
                "Advanced mode: pick exactly which stages to run. Unavailable "
                "stages stay disabled. Useful for reruns of a single sub-step."
                if advanced else
                "Normal mode: one click runs every stage that has its inputs "
                "ready. Switch to Advanced to pick individual sub-stages."
            )
            if advanced:
                # The stage grid is taller than the window opens; grow instead of squeezing it.
                QTimer.singleShot(0, lambda: self.resize(
                    self.width(), max(self.height(), self.centralWidget().sizeHint().height() + 24)))

        self._rb_normal.toggled.connect(_apply_mode)
        self._rb_advanced.toggled.connect(_apply_mode)
        _apply_mode()

        # Connect signals
        self._signals.log_message.connect(self._append_log)
        self._signals.progress_update.connect(self._set_progress)
        self._signals.task_finished.connect(self._on_task_finished)
        self._signals.pause_state_changed.connect(self._on_pause_state_changed)

        # Log tail timer
        self._tail_timer = QTimer(self)
        self._tail_timer.setInterval(750)
        self._tail_timer.timeout.connect(self._tail_once)

        # Start at current EOF to avoid dumping old logs
        log_path = base_dir / "log.txt"
        try:
            if log_path.exists():
                self._tail_state[str(log_path)] = log_path.stat().st_size
        except Exception:
            pass
        self._tail_timer.start()

        # Initial log
        self._append_log(f"{_ts()} - Base dir: {base_dir}")

        # Apply stylesheet
        # (applied on the window; app-level stylesheet set in run_ui)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _append_log(self, line: str) -> None:
        self._log_widget.appendPlainText(line)

    def _set_progress(self, p: float) -> None:
        p = max(0.0, min(100.0, float(p)))
        self._progress_bar.setValue(int(p))

    def _on_task_finished(self) -> None:
        # Run finalisation exactly once per run. A force-stop finalises the UI
        # directly (the worker thread may be hung on a killed Pool and never
        # emit), so a later stale task_finished from that daemon thread must be
        # a no-op — otherwise it would reset the UI mid-way through the NEXT run.
        if not getattr(self, "_run_active", True):
            return
        self._run_active = False
        # Release the single-instance lock so the next run on this project can
        # start. The GUI process lives across runs, so we release per-run here
        # rather than relying on atexit (which only fires when MESA closes).
        rel = getattr(self, "_pipeline_lock_release", None)
        if rel is not None:
            try:
                rel()
            except Exception:
                pass
            self._pipeline_lock_release = None
        self._process_btn.setEnabled(True)
        self._process_btn.setText(
            "Process all selected" if self._rb_advanced.isChecked() else "Process"
        )
        self._pause_btn.setText("Pause")
        self._pause_btn.setEnabled(False)
        self._cancel_btn.setText("Cancel")
        self._cancel_btn.setEnabled(False)
        if self._was_cancelled:
            # Mark a clean terminal state in the UI so the operator sees that
            # the cancel actually took effect, instead of the label sitting on
            # "Cancelling…" forever. Reset the progress bar so it doesn't look
            # like the run was almost done.
            self._progress_bar.setValue(0)
            self._append_log(f"{_ts()} - ————— RUN CANCELLED. READY FOR A NEW RUN. —————")
        # Resume log-file tailing; skip to current EOF so we don't replay
        # lines already shown via the worker's direct signal path.
        log_path = self._base_dir / "log.txt"
        try:
            if log_path.exists():
                self._tail_state[str(log_path)] = log_path.stat().st_size
        except Exception:
            pass
        self._tail_timer.start()

    def _on_pause_click(self) -> None:
        # Pause and Continue share one button. Caption tells us which action
        # is intended next.
        try:
            import processing_internal as dpi
        except Exception as exc:
            self._append_log(f"{_ts()} - Pause unavailable: {exc}")
            return
        if self._pause_btn.text() == "Continue":
            dpi.request_continue()
            # The pause-state observer will flip the caption back to "Pause"
            # once the worker actually resumes, but flip immediately for
            # responsive feedback.
            self._pause_btn.setText("Pause")
            self._pause_btn.setEnabled(True)
            self._append_log(f"{_ts()} - Continue requested.")
        else:
            dpi.request_pause()
            # Stage code only honours the request at the next chunk boundary.
            self._pause_btn.setText("Pausing…")
            self._pause_btn.setEnabled(False)
            self._append_log(f"{_ts()} - Pause requested. Will pause after the current chunk completes.")

    def _on_cancel_click(self) -> None:
        if QMessageBox.question(
                self, "Cancel processing",
                "Stop the run now?\n\n"
                "Workers are force-stopped and this run's output is discarded; "
                "the next Process starts the selected stages over.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            import processing_internal as dpi
        except Exception as exc:
            self._append_log(f"{_ts()} - Cancel unavailable: {exc}")
            return
        dpi.request_cancel()
        self._was_cancelled = True
        self._cancel_btn.setText("Stopping…")
        self._cancel_btn.setEnabled(False)
        # Cancel takes priority over a pending pause.
        self._pause_btn.setEnabled(False)
        self._append_log(f"{_ts()} - Cancel requested — force-stopping workers (this run's output is discarded).")
        # Force stop: kill the processing worker tree now instead of waiting for
        # the current chunk to finish cooperatively (a long GEOS union or a huge
        # flatten partition can be many minutes). Safe: the cancelled run's
        # partial output is reclaimed by cleanup_outputs() on the next Prep.
        try:
            n = self._force_stop_workers()
            if n:
                self._append_log(f"{_ts()} - Force-stopped {n} worker process(es).")
        except Exception as exc:
            self._append_log(f"{_ts()} - Force-stop note: {exc}")
        # The worker thread may be blocked inside a multiprocessing.Pool.imap
        # whose workers we just killed — Pool does not reliably unblock when its
        # workers are terminated externally, so run_selected can hang and never
        # emit task_finished (the Process button would stay greyed out). Don't
        # wait for it: finalise the UI now so the operator can start a new run.
        # The _run_active guard in _on_task_finished makes a later (stale) signal
        # from the daemon worker a harmless no-op.
        self._signals.task_finished.emit()

    def _force_stop_workers(self) -> int:
        """Hard-kill the data-process pool workers + the tiles/segmv subprocess
        tree. Targets only processing compute (multiprocessing workers and the
        known helper scripts), so open viewer windows (Maps etc.) are left alone.
        Returns the number of processes signalled."""
        try:
            import os as _os
            import psutil
        except Exception:
            return 0
        try:
            me = psutil.Process(_os.getpid())
            kids = me.children(recursive=True)
        except Exception:
            return 0
        victims = []
        for ch in kids:
            try:
                cl = " ".join(ch.cmdline()).lower()
            except Exception:
                cl = ""
            if ("multiprocessing" in cl
                    or "tiles_create_raster" in cl
                    or "segmentation_run" in cl):
                victims.append(ch)
        for p in victims:
            try:
                p.terminate()
            except Exception:
                pass
        try:
            _gone, alive = psutil.wait_procs(victims, timeout=1.5)
        except Exception:
            alive = victims
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
        return len(victims)

    def _on_pause_state_changed(self, paused: bool) -> None:
        # Driven from the worker thread (via the pause observer in
        # processing_internal). The signal marshals the call back to the
        # GUI thread so we can safely touch widgets here.
        if paused:
            self._pause_btn.setText("Continue")
            self._pause_btn.setEnabled(True)
        else:
            self._pause_btn.setText("Pause")
            self._pause_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # Log tailer
    # ------------------------------------------------------------------

    def _tail_once(self) -> None:
        candidates = [self._base_dir / "log.txt"]
        for p in candidates:
            try:
                if not p.exists():
                    continue
                key = str(p)
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    pos = self._tail_state.get(key, 0)
                    try:
                        f.seek(pos)
                    except Exception:
                        pos = 0
                        f.seek(0)
                    data = f.read()
                    self._tail_state[key] = f.tell()
                if data:
                    for line in data.splitlines():
                        if line.strip():
                            self._append_log(line)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Progress map
    # ------------------------------------------------------------------

    def _open_progress_map(self) -> None:
        try:
            import processing_internal as dpi
            try:
                import importlib.util as _importlib_util
                if _importlib_util.find_spec("webview") is None:
                    self._append_log(f"{_ts()} - Progress map requires pywebview (Edge WebView2). It is not available in this build.")
                    return
            except Exception:
                pass
            try:
                os.environ["MESA_BASE_DIR"] = str(self._base_dir)
            except Exception:
                pass
            try:
                dpi.original_working_directory = str(self._base_dir)
            except Exception:
                pass
            try:
                dpi.MINIMAP_STATUS_PATH = dpi.gpq_dir() / "__chunk_status.json"
                dpi._init_idle_status()
            except Exception:
                pass
            dpi.open_minimap_window()
        except Exception as exc:
            self._append_log(f"{_ts()} - Progress map unavailable: {exc}")

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    def _on_process_click(self) -> None:
        # Pre-flight: Stage 2 needs Importance and Susceptibility on at least
        # one asset layer to compute sensitivity. Without this, the pipeline
        # used to spend Stage 1 (Prep) seconds on data extent before failing
        # — the operator now gets a clear fix-this-first dialog up front.
        will_run_intersect = (
            self._cb_intersect.isChecked() if self._rb_advanced.isChecked()
            else self._avail_data.available
        )
        if will_run_intersect:
            readiness = validate_setup_parameters(self._base_dir, self._cfg)
            if not readiness.available:
                QMessageBox.warning(
                    self,
                    "Cannot start processing",
                    "\n\n".join(readiness.reasons),
                )
                return  # button stays enabled so the operator can retry
        # Single-instance guard: refuse a second concurrent run on this project.
        # Overlapping runs share log.txt + parquet outputs (and the minimap status
        # file) and corrupt all three. The GUI used to bypass this lock entirely —
        # only the CLI path held it — which is how two "Process all" runs could
        # interleave. See learning.md "Single-instance lock must cover the GUI path".
        acquired, holder, release = _acquire_pipeline_lock(self._base_dir)
        if not acquired:
            QMessageBox.warning(
                self, "Already running",
                "A processing run is already in progress on this project.\n\n"
                f"Existing run: {holder or '(unknown)'}\n\n"
                "Wait for it to finish, or cancel it from the other window, "
                "before starting another.",
            )
            return  # button stays enabled
        self._pipeline_lock_release = release
        self._run_active = True
        self._process_btn.setEnabled(False)
        self._process_btn.setText("Processing…")
        # Reset pause/cancel state for the new run and enable the controls.
        try:
            import processing_internal as dpi
            dpi.reset_run_state()
        except Exception:
            pass
        self._was_cancelled = False
        self._pause_btn.setText("Pause")
        self._pause_btn.setEnabled(True)
        self._cancel_btn.setText("Cancel")
        self._cancel_btn.setEnabled(True)
        # Pause log-file tailing while the worker is running — the worker
        # sends lines directly via signals, and _log_line also writes to
        # log.txt, so tailing would duplicate every line.
        self._tail_timer.stop()
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()

    def _worker(self) -> None:
        try:
            if self._rb_advanced.isChecked():
                plan = ProcessPlan(
                    run_prep=self._cb_prep.isChecked(),
                    run_intersect=self._cb_intersect.isChecked(),
                    run_flatten=self._cb_flatten.isChecked(),
                    run_segment=self._cb_segment.isChecked(),
                    segment_layers=tuple(c for c, cb in self._chk_seg_geocats.items() if cb.isChecked()),
                    segment_mode="signatures",   # Segment is signatures-only (clusters retired)
                    segment_n_clusters=0,
                    explode_flat_multipolygons=self._cb_data_explode.isChecked(),
                    cleanup_slivers=self._cb_cleanup_slivers.isChecked(),
                    run_classification=self._cb_classification.isChecked(),
                    run_tiles=self._cb_tiles.isChecked(),
                    run_qgis=self._cb_qgis.isChecked(),
                    run_lines=self._cb_lines.isChecked(),
                    run_analysis=self._cb_analysis.isChecked(),
                )
            else:
                # Normal mode: run everything available, no advanced toggles.
                data_on = self._avail_data.available
                plan = ProcessPlan(
                    run_prep=data_on,
                    run_intersect=data_on,
                    run_flatten=data_on,
                    run_segment=data_on,
                    segment_layers=tuple(c for c, cb in self._chk_seg_geocats.items() if cb.isChecked()),
                    segment_mode="signatures",   # Segment is signatures-only (clusters retired)
                    segment_n_clusters=0,
                    explode_flat_multipolygons=False,
                    cleanup_slivers=True,
                    run_classification=self._avail_classification.available and (data_on or self._stacked_exists),
                    run_tiles=self._avail_tiles.available and (data_on or self._tiles_flat_exists),
                    run_qgis=self._avail_qgis.available and (data_on or self._tiles_flat_exists),
                    run_lines=self._avail_lines.available,
                    run_analysis=self._avail_analysis.available,
                )

            def log_from_worker(msg: str) -> None:
                self._signals.log_message.emit(msg)

            # Progress from this run only. A force-stopped run can leave a worker
            # thread alive that still reports; its closure holds the old token.
            run_token = object()
            self._progress_token = run_token

            def progress_from_worker(v: float) -> None:
                if self._progress_token is run_token:
                    self._signals.progress_update.emit(v)

            # Bridge the pause-state changes (raised from inside the worker
            # thread by processing_internal._check_pause_or_cancel) to the
            # GUI thread via a Qt signal so the Pause button caption can be
            # updated safely.
            try:
                import processing_internal as dpi
                pause_observer = lambda paused: self._signals.pause_state_changed.emit(bool(paused))
                dpi.register_pause_observer(pause_observer)
            except Exception:
                dpi = None
                pause_observer = None

            try:
                run_selected(self._base_dir, self._cfg, plan, log_from_worker, progress_from_worker)
                self._signals.log_message.emit(f"{_ts()} - ALL SELECTED PROCESSING COMPLETED")
            finally:
                if dpi is not None and pause_observer is not None:
                    try: dpi.unregister_pause_observer(pause_observer)
                    except Exception: pass
        except Exception as e:
            # ProcessingCancelled is the operator-driven path; surface it as
            # a clean cancellation message rather than an error. A force-stop
            # kills the pool workers, so the stage raises BrokenProcessPool (not
            # ProcessingCancelled) — treat any exception as a cancel when the
            # cancel flag is set (or the operator already pressed Cancel).
            try:
                import processing_internal as dpi
                cancelled_cls = getattr(dpi, "ProcessingCancelled", None)
                cancel_flag = bool(dpi.is_cancelled())
            except Exception:
                cancelled_cls = None
                cancel_flag = False
            is_cancel = (
                (cancelled_cls is not None and isinstance(e, cancelled_cls))
                or cancel_flag
                or self._was_cancelled
            )
            if is_cancel:
                self._was_cancelled = True
                self._signals.log_message.emit(f"{_ts()} - PROCESSING CANCELLED BY OPERATOR")
            else:
                self._signals.log_message.emit(f"{_ts()} - ERROR: {e}")
        finally:
            self._signals.task_finished.emit()


def run_ui(base_dir: Path, cfg: configparser.ConfigParser, master=None) -> None:
    """Create and show the ProcessRunnerWindow."""
    app = QApplication.instance()
    own_app = False
    if app is None:
        app = QApplication(sys.argv)
        own_app = True

    apply_shared_stylesheet(app)
    try:
        icon = _shared_window_icon(base_dir)
        if not icon.isNull():
            app.setWindowIcon(icon)
    except Exception:
        pass

    win = ProcessRunnerWindow(base_dir, cfg, parent=None)
    win.show()

    if own_app:
        app.exec()
    return win


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MESA \u2013 Unified processing runner (data/lines/analysis)")
    p.add_argument("--original_working_directory", default=None, help="Mesa base directory")
    p.add_argument("--headless", action="store_true", help="Run without GUI")
    p.add_argument("--list", action="store_true", help="Print availability and exit")
    p.add_argument("--dry-run", action="store_true", help="Print planned actions and exit")

    p.add_argument("--no-data", action="store_true", help="Do not run any data sub-stage")
    # Per-sub-stage skips (data processing). Default is to run all three when
    # --no-data is not set; pass --no-prep / --no-intersect / --no-flatten to
    # rerun a subset.
    p.add_argument("--no-prep", action="store_true", help="Skip Prep sub-stage of data processing")
    p.add_argument("--no-intersect", action="store_true", help="Skip Intersect sub-stage of data processing")
    p.add_argument("--no-flatten", action="store_true", help="Skip Flatten sub-stage of data processing")
    p.add_argument("--segment", action="store_true", help="(Deprecated/no-op) Segment now runs by default; kept for back-compat.")
    p.add_argument("--no-segment", action="store_true", help="Skip the Segment sub-stage (build tbl_segmentation). Segment runs by default.")
    p.add_argument(
        "--explode-flat-multipolygons",
        action="store_true",
        help="When running data processing, split MultiPolygon geometries in tbl_flat into individual Polygon rows",
    )
    p.add_argument(
        "--no-cleanup-slivers",
        action="store_true",
        help="Keep zero-area / sub-1-m^2 sliver rows in tbl_flat (default: drop them)",
    )
    p.add_argument("--no-classification", action="store_true", help="Skip Classification (segmv -> tbl_seg_mv). Runs by default when configured.")
    p.add_argument("--no-tiles", action="store_true", help="Do not run raster tiles (MBTiles) after data processing")
    p.add_argument("--no-qgis", action="store_true", help="Do not generate qgis/mesa_results.qgz, output/arcgis or the web map")
    p.add_argument("--no-lines", action="store_true", help="Do not run lines processing")
    p.add_argument("--no-analysis", action="store_true", help="Do not run analysis processing")

    return p.parse_args()


def run(base_dir: str, master=None) -> None:
    """In-process entry point called by mesa.py via lazy import. Launches the GUI."""
    resolved = resolve_base_dir(base_dir)
    cfg = read_config(resolved)
    return run_ui(resolved, cfg, master=master)


def _pid_alive(pid: int) -> bool:
    """Cross-platform process-liveness check.

    NEVER use os.kill(pid, 0) for this on Windows: there os.kill with a signal
    other than CTRL_C/CTRL_BREAK calls TerminateProcess(handle, sig) — it KILLS
    the process. psutil is the safe, portable check; fall back conservatively.
    """
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:
        if os.name == "nt":
            return True  # can't verify safely -> assume alive (don't reclaim a live lock)
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return True


def _acquire_pipeline_lock(base_dir: Path) -> tuple[bool, str | None, "callable | None"]:
    """Single-instance lockfile for the processing pipeline.

    Two pipeline runs writing to the same project share one log.txt and one set
    of geoparquet outputs; the log becomes unreadable and the outputs race each
    other. Refuse a second concurrent run.

    Acquisition is atomic (O_CREAT|O_EXCL) so two processes can't both pass a
    check-then-write window. Stale locks (process crashed without cleanup) are
    detected via PID liveness (psutil, never os.kill on Windows) and reclaimed.

    Returns (acquired, holder, release). The caller must call release() when its
    run finishes (the GUI stays alive across runs, so atexit alone is not enough);
    atexit is also registered as a crash backstop.
    """
    lock_path = base_dir / "output" / ".pipeline.lock"
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return False, f"cannot create {lock_path.parent}: {e}", None

    my_pid = os.getpid()
    my_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = f"{my_pid}\n{my_time}\n".encode("utf-8")

    acquired = False
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            existing_pid = None
            holder = None
            try:
                content = lock_path.read_text(encoding="utf-8").strip()
                existing_pid = int(content.split("\n", 1)[0])
                rest = content.split("\n", 1)[1] if "\n" in content else ""
                holder = f"PID {existing_pid}" + (f" (started {rest})" if rest else "")
            except Exception:
                holder = None  # garbage -> reclaim
            if existing_pid is not None and existing_pid != my_pid and _pid_alive(existing_pid):
                return False, holder, None
            try:
                lock_path.unlink()  # stale / garbage -> reclaim and retry the atomic create
            except Exception:
                pass
            continue
        except OSError as e:
            return False, f"cannot write {lock_path}: {e}", None
    if not acquired:
        return False, "(lock contended)", None

    def _release():
        try:
            if lock_path.exists():
                content = lock_path.read_text(encoding="utf-8").strip()
                if content.startswith(str(my_pid)):
                    lock_path.unlink()
        except Exception:
            pass

    atexit.register(_release)
    return True, None, _release


def _refuse_concurrent_run(base_dir: Path, holder: str, headless: bool) -> None:
    """Show the operator a clear "already running" message and exit non-zero."""
    msg_short = "A processing run is already in progress on this project."
    msg_detail = (
        f"Existing run: {holder}\n"
        f"Lockfile: {base_dir / 'output' / '.pipeline.lock'}\n\n"
        "Wait for it to finish, or cancel it from the other window, before "
        "starting another."
    )
    if headless:
        print(f"ERROR: {msg_short}\n{msg_detail}", file=sys.stderr)
    else:
        try:
            app = QApplication.instance() or QApplication(sys.argv)
            QMessageBox.warning(None, "MESA — Processing already running",
                                f"{msg_short}\n\n{msg_detail}")
        except Exception:
            print(f"ERROR: {msg_short}\n{msg_detail}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    args = parse_args()
    base_dir = resolve_base_dir(args.original_working_directory)
    cfg = read_config(base_dir)

    avail_data = detect_data_processing(base_dir, cfg)
    avail_classification = detect_classification_processing(base_dir, cfg)
    avail_qgis = detect_qgis_processing(base_dir, cfg)
    avail_lines = detect_lines_processing(base_dir, cfg)
    avail_analysis = detect_analysis_processing(base_dir, cfg)

    data_on = avail_data.available and not bool(args.no_data)
    flat_exists = (parquet_dir(base_dir, cfg) / "tbl_flat.parquet").is_file()
    default_plan = ProcessPlan(
        run_prep=data_on and not bool(args.no_prep),
        run_intersect=data_on and not bool(args.no_intersect),
        run_flatten=data_on and not bool(args.no_flatten),
        run_segment=data_on and not bool(args.no_segment),
        explode_flat_multipolygons=bool(args.explode_flat_multipolygons),
        cleanup_slivers=not bool(args.no_cleanup_slivers),
        run_classification=avail_classification.available and not bool(args.no_classification),
        run_tiles=data_on and not bool(args.no_tiles),
        run_qgis=avail_qgis.available and (data_on or flat_exists) and not bool(args.no_qgis),
        run_lines=avail_lines.available and not bool(args.no_lines),
        run_analysis=avail_analysis.available and not bool(args.no_analysis),
    )

    if args.list:
        print("Base dir:", base_dir)
        print("Data:", "OK" if avail_data.available else "NO", "; ".join(avail_data.reasons))
        print("Classification:", "OK" if avail_classification.available else "NO", "; ".join(avail_classification.reasons))
        print("QGIS project:", "OK" if avail_qgis.available else "NO", "; ".join(avail_qgis.reasons))
        print("Lines:", "OK" if avail_lines.available else "NO", "; ".join(avail_lines.reasons))
        print("Analysis:", "OK" if avail_analysis.available else "NO", "; ".join(avail_analysis.reasons))
        return

    if args.dry_run:
        selected = []
        if default_plan.run_prep:
            selected.append("data:prep")
        if default_plan.run_intersect:
            selected.append("data:intersect")
        if default_plan.run_flatten:
            selected.append("data:flatten")
        if default_plan.run_segment:
            selected.append("data:segment")
        if default_plan.run_classification:
            selected.append("classification")
        if default_plan.run_tiles:
            selected.append("tiles")
        if default_plan.run_qgis:
            selected.append("qgis")
        if default_plan.run_lines:
            selected.append("lines")
        if default_plan.run_analysis:
            selected.append("analysis")
        print("Base dir:", base_dir)
        print("Would run:", ", ".join(selected) if selected else "(nothing)")
        return

    # Single-instance guard: refuse a second concurrent pipeline run for this
    # project (overlapping runs share one log.txt and one set of parquet
    # outputs and produce unreadable mixed logs + raced files).
    acquired, holder, _lock_release = _acquire_pipeline_lock(base_dir)
    if not acquired:
        _refuse_concurrent_run(base_dir, holder or "(unknown)", bool(args.headless))
        return  # _refuse_concurrent_run already called sys.exit; defensive.

    if args.headless:
        def log_print(line: str) -> None:
            print(line)

        def progress_print(p: float) -> None:
            # keep it simple; caller can watch log.txt for details
            print(f"progress={int(max(0, min(100, float(p))))}%")

        run_selected(base_dir, cfg, default_plan, log_print, progress_print)
        return

    run_ui(base_dir, cfg)


if __name__ == "__main__":
    try:
        import multiprocessing as _mp
        _mp.freeze_support()
    except Exception:
        pass
    main()
