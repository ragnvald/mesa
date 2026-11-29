# Learning log: UI capture and tooling operations (MESA)

Purpose: keep practical, reusable knowledge from UI screenshot work, build/package operations, and launcher behavior.
Historical notes are kept only when they still explain why a later decision exists; superseded constraints should be marked clearly so old guidance does not override current practice.

## Quick start

Use these first:

- Single active window capture:
  - `python devtools/screenshot_active_window.py --out output/screenshots --name mesa_active`
- Full wiki refresh batch:
  - `python devtools/capture_ui_active_batch.py`

Expected output target for batch runs:

- `../mesa.wiki/images/ui_*.png`

## Scope

This log currently covers:

- Desktop UI capture for `mesa.py` (`Workflows`, `Status`, `Config`, `Tune processing`, `Manage MESA data`, `About`)
- Helper UI capture for tools under `code/`
- Capture tooling placement and path conventions under `devtools/`

## Current canonical script locations

These moved from `code/` to `devtools/` and should be referenced by new docs/scripts:

- `devtools/build_all.py`
- `devtools/compile_win_11.bat`
- `devtools/capture_ui_active_batch.py`
- `devtools/screenshot_active_window.py`

Current launcher entrypoint:

- `mesa.py`

If you see old paths like `code/compile_win_11.bat` or `code/capture_ui_active_batch.py`, update them.
If you see old launcher references like `mesa_qt.py`, treat them as stale historical names and update them to `mesa.py`.

## Stable capture defaults

- Window detection timeout: `300s`
- Render wait:
  - Desktop tabs: `40-45s`
  - Map/webview-heavy helpers: `45-50s`
  - Other helpers: `30-35s`
- Wrapper command timeout: `0` (no forced timeout)

## Recommended workflow (repeatable)

1. Close existing GUI windows or run pre-flight cleanup.
2. Capture desktop tabs first, then helpers.
3. Validate framing and loaded content visually.
4. Re-run only failed/incorrect captures.
5. Update wiki narrative text after images are final.

Desktop tab file mapping:

- `Workflows` -> `ui_mesa_desktop.png`
- `Status` -> `ui_mesa_desktop_tab2.png`
- `Config` -> `ui_mesa_desktop_tab3.png`
- `Tune processing` -> `ui_mesa_desktop_tab4.png`
- `Manage MESA data` -> `ui_mesa_desktop_tab5.png`
- `About` -> `ui_mesa_desktop_tab6.png`

## Known pitfalls and fixes

- Problem: request/tool timeout (408 or long-running call failure)
  - Fix: run in smaller batches, increase wait times, avoid giant one-shot runs

- Problem: editor/background captured instead of app window
  - Fix: use active-window or process-tree-based window targeting

- Problem: right/bottom clipping or offset on Windows
  - Fix: enforce DPI-aware bounds + ensure window is fully inside the usable desktop work area, not just inside the full monitor bounds

- Problem: some `pywebview` helpers capture with the Windows taskbar or oversized empty margins
  - Fix: compare `DwmGetWindowAttribute(...EXTENDED_FRAME_BOUNDS...)` against `GetWindowRect()` and fall back to `GetWindowRect()` when the DWM rectangle is implausibly larger than the real window

- Problem: desktop tab screenshots end up identical
  - Fix: explicitly switch tab and wait before each capture

- Problem: new capture launch blocked by already running helper window or locked packaged executable
  - Fix: pre-flight cleanup of stale `mesa.py`, `mesa.exe`, and helper processes before starting captures or rebuilds

## Geocode UI lessons (recent)

- Consolidating geocode workflows into `code/geocode_manage.py` simplifies user pathing and screenshot automation.
- Edit flow with `Previous/Next/Save/Save & Next` is easier to document and test than wide row-based edit grids.
- When helper UI is restructured, keep screenshot output file names stable where wiki references depend on them.

## Build tooling lessons (recent)

- `devtools/compile_win_11.bat` is now the canonical full-build entrypoint.
- `devtools/build_all.py` must resolve `code/` relative to project root, not relative to script folder assumptions from old layout.
- Keep compile verification lightweight (`py_compile`, `--help`) unless explicit user approval is given for full builds.
- Do not start larger runs (full compile builds, long processing jobs, broad capture batches, or similar multi-minute operations) without checking with the user first, even if they are technically possible and even if a previous turn included a similar request.
- Stop any running `dist\mesa\mesa.exe` before rebuilding, or the flatten/copy stage can fail on a locked output file.

## Screenshot references used in docs

Desktop tabs:

![Workflows](../mesa.wiki/images/ui_mesa_desktop.png)

![Status](../mesa.wiki/images/ui_mesa_desktop_tab2.png)

![Config](../mesa.wiki/images/ui_mesa_desktop_tab3.png)

![Tune processing](../mesa.wiki/images/ui_mesa_desktop_tab4.png)

![Manage MESA data](../mesa.wiki/images/ui_mesa_desktop_tab5.png)

![About](../mesa.wiki/images/ui_mesa_desktop_tab6.png)

Selected helper examples:

![Processing runner](../mesa.wiki/images/ui_processing_pipeline_run.png)

![Maps overview](../mesa.wiki/images/ui_map_overview.png)

![Asset map view](../mesa.wiki/images/ui_asset_map_view.png)

![Report generator](../mesa.wiki/images/ui_report_generate.png)

## Maintenance rule

When a problem is solved, add a short entry here with:

- What failed
- Root cause
- Practical fix
- Any changed canonical path/command

## Mosaic log rendering lesson (2026-02-15)

- What failed:
  - Basic mosaic log pane in `geocode_manage.py` stayed visually empty even while `log.txt` showed correct live progress.
- Root cause:
  - GUI-side rendering/dispatch proved unreliable on some Windows/theme/thread combinations, while file logging stayed reliable.
- Practical fix:
  - Use a dedicated UI-thread tail loop that reads only new bytes from `log.txt` after pressing **Build mosaic**.
  - Track file offset at run start and append only current-run lines until `Step [Mosaic] COMPLETED|FAILED`.
- Why this helps:
  - Decouples user-visible progress from worker-thread widget updates and avoids stale full-log noise.

## Mosaic tab rendering result (final, 2026-02-15)

- What was observed:
  - `log.txt` and a popup log window both showed live Mosaic output, while the Mosaic tab log area stayed blank.
- Confirmed diagnosis:
  - Logging pipeline was healthy; issue was specific to tab-embedded text widget rendering in this layout/theme combination.
- Final stable solution:
  - Keep Mosaic log source as `log.txt` tail from run-start offset.
  - Render Mosaic tab log lines in a `ttk.Treeview` list (not Text/ScrolledText/Listbox in this pane).
  - Keep normal text log panes for `H3 codes` and `Import geocodes`.
  - Remove log pane from `Edit geocodes` to reduce UI complexity/noise.
- Practical rule for future UI work:
  - If logs write correctly to file but tab text area appears empty, verify with a temporary popup; if popup works and tab fails, switch the tab log renderer to a simpler non-text widget (`Treeview`) rather than changing backend logging again.

## Processing auto-tune tab lesson (2026-02-15)

- What was added:
  - New `Tune processing` tab in `mesa.py` with a one-click button that tunes selected processing keys in `config.ini` based on detected CPU and RAM.
- Implementation choice:
  - Keep user comments/order in `config.ini` by updating only key lines under `[DEFAULT]` (line-level replacement), instead of rewriting the full INI with `ConfigParser.write()`.
- User-facing behavior:
  - After tuning, show a plain-text explanation listing detected hardware, rationale, and old->new values for each updated key.

- Rollback extension:
  - Save a lightweight backup JSON at `output/processing_tuning_backup.json` containing only tuned keys and their pre-tune values.
  - `Restore previous tuning` applies those values back to `config.ini` using the same comment-preserving key update logic.

## Processing tune UX lesson (2026-02-15)

- What changed:
  - The `Tune processing` tab now uses a two-step flow: `Evaluate` first, then `Commit changes`.
- Why:
  - Users can review current vs advised values before writing anything to `config.ini`.
- Practical UI pattern:
  - Show side-by-side comparison columns (`Current` on the left, `Advised` on the right).
  - Highlight rows where values differ and mark them as suggested changes.
  - Keep `Commit changes` disabled until an evaluation has completed and at least one change is suggested.
- Safety behavior:
  - Only `Commit changes` writes to `config.ini` and updates backup JSON, preserving config comments/order via line-level updates.

## Desktop capture mapping update (2026-02-15)

- What changed:
  - `devtools/capture_ui_active_batch.py` desktop tab cycle now captures six desktop files:
    - `ui_mesa_desktop.png` (Workflows)
    - `ui_mesa_desktop_tab2.png` (Status)
    - `ui_mesa_desktop_tab3.png` (Config)
    - `ui_mesa_desktop_tab4.png` (Tune processing)
    - `ui_mesa_desktop_tab5.png` (Manage MESA data)
    - `ui_mesa_desktop_tab6.png` (About)
- Why:
  - Prevents tab-name drift in docs after the Tune processing and Manage tab additions.

## Venv association for Windows dev vs compile (2026-03-08)

- What changed:
  - Build entrypoint `devtools/compile_win_11.bat` now prefers `.venv_compile` first, then `.venv`, then `python` from PATH.
  - Added `devtools/setup_venvs_win311.bat` to create/update both venvs with the intended requirements files.
  - Added purpose headers in `requirements_all_win311.txt` and `requirements_compile_win311.txt`.
- Root cause:
  - Multiple requirements files caused ambiguity about which venv should be used for daily work vs packaging.
- Practical fix / decision:
  - Standardize `.venv` for development (`requirements_all_win311.txt`).
  - Use `.venv_compile` for packaging when it exists, but keep `.venv` as a supported fallback so builds still run in environments where the compile-specific venv has not been created yet.

## Webview helper packaging lesson (2026-03-23)

- What changed:
  - `devtools/build_all.py` now force-includes the webview collection step for known pywebview-based helpers such as `line_manage`, `analysis_setup`, `asset_map_view`, and `map_overview`.
- Root cause:
  - Generic import-pattern detection usually works, but packaging a UI helper should not depend only on source scanning for `import webview`.
- Practical fix / decision:
  - Keep `pywebview` in compile requirements and also maintain an explicit helper allowlist for webview collection in the build script.

## Launcher build stamp visibility (2026-03-23)

- What changed:
  - `mesa.py` now reads packaged `build_info.json` in frozen builds and shows the build timestamp in the header banner.
  - `devtools/build_all.py` now writes that metadata file into `dist\mesa` using `Europe/Oslo` local time.
- Root cause:
  - The visible launcher version string comes from `config.ini` as a manual release label, so a fresh build can still look stale if that label is not bumped.
- Practical fix / decision:
  - Keep `config.ini` as the release/version label, but also stamp each packaged build with an explicit build timestamp to reduce confusion.

## Historical note (superseded, 2026-03-23): Processing setup briefly stayed out-of-process

- What was true at the time:
  - Before the PySide6 migration, `processing_setup.py` still behaved like a heavy Tk helper and was safer to keep out-of-process.
- Why this is superseded:
  - The current helper is PySide6-based, exposes `run(base_dir, master=None)`, and is now one of the embedded Qt helpers launched in-process from `mesa.py`.
- Current rule:
  - Do not rely on this older out-of-process restriction when documenting or changing current launcher behavior.

## PySide6 launcher and helper finalisation (2026-04-12)

- What changed:
  - `mesa.py` now launches the migrated Qt helpers (`geocode_manage`, `asset_manage`, `processing_setup`, `processing_pipeline_run`, `atlas_manage`, `report_generate`, `analysis_present`) in-process through their `run()` entry points when they are bundled inside `mesa.exe`.
  - `devtools/build_all.py` now collects `PySide6` instead of `ttkbootstrap` for the main app and helper packaging profiles.
  - Shared styling is now applied through `asset_manage.apply_shared_stylesheet()` so the desktop and helper windows use the same generated checkbox/radio indicator assets and corner-button styling.
  - Legacy Tk-only bootstrap artifacts (`mesa_tk_old.py` and `code/locale_bootstrap.py`) were removed from the active code path.

- Root cause:
  - The packaged launcher still tried to start helpers like `asset_manage.exe` as standalone subprocesses even after the build started embedding those helpers as hidden imports inside `mesa.exe`.

- Practical fix / decision:
  - Standardise on PySide6 as the canonical desktop UI runtime.
  - Use explicit in-process helper launching for embedded Qt modules, while keeping subprocess launching only for tools that still need to stay standalone.
  - Remove obsolete `ttkbootstrap` configuration fields from active runtime settings where they no longer affect behaviour.

- UI refinements included in the same pass:
  - Embedded `Exit` buttons in the tab bar corner across the main desktop and helper windows.

## macOS development venv split from Windows bundle (2026-04-17)

- What changed:
  - Added `requirements_macos_dev.txt` for source-based development on macOS.
  - Bootstrapped `.venv` with Python 3.11 and installed the macOS-focused dependency set there.
- Root cause:
  - The canonical `requirements_all_win311.txt` is intentionally Windows-oriented and failed on macOS at `psycopg2==2.9.9` because `pg_config` was unavailable.
  - That Windows bundle also includes packaging-only and Windows-specific tools that are not needed for routine source runs on macOS.
- Practical fix / decision:
  - Keep the Windows requirements files unchanged as the packaging/runtime baseline.
  - Use `requirements_macos_dev.txt` on macOS for launcher/helper development and lightweight verification.
  - Smaller default window footprints for better fit on common laptop displays.
  - Consistent progress-bar and log-panel behaviour in the processing runner and internal processing UI.

## Processing runner log routing and minimap stability (2026-04-12)

- What changed:
  - `processing_pipeline_run.py` now forwards headless processing logs directly into the runner UI instead of relying on file tailing during the active run.
  - `processing_internal.py` now accepts an external log callback in `run_headless()` and resets it safely when the run completes.
  - The minimap helper now routes OpenStreetMap requests through the local MESA tile proxy and shuts that proxy down when the window closes.

- Root cause:
  - Direct UI logging and background file tailing could duplicate every processing line in the runner.
  - Direct OpenStreetMap tile access is less reliable in packaged helper windows and can be blocked or rate-limited.

- Practical fix / decision:
  - During active processing, prefer signal/callback-based log delivery to the parent window and resume file tailing only after the worker finishes.
  - Use the same local tile-proxy approach in the minimap that other MESA viewers already use.

## Root README scope split (2026-03-23)

- What changed:
  - Added a root `README.md` that explains the system for developers: workflow, architecture, helper responsibilities, shared data model, and build model.
- Root cause:
  - The repo had packaging-oriented documentation, but not a single developer-facing entry document explaining what MESA actually is as a system.
- Practical fix / decision:
  - Keep the root `README.md` developer-facing and keep `code/README.md` focused on the packaged distribution.

## UI helpers should lazy-load heavy GIS/chart stacks (2026-03-23)

- What changed:
  - `processing_setup.py`, `analysis_setup.py`, and `analysis_present.py` now defer `numpy`/`pandas`/`geopandas`/`shapely` or `matplotlib` imports until after a lightweight UI shell or API bridge is already up.
- Root cause:
  - Importing the full GIS/data stack at module import time made frozen helpers look hung before any visible window or status message appeared.
- Practical fix / decision:
  - For desktop helpers, defer heavy runtime imports until after the lightweight UI shell is ready.
  - For pywebview helpers, keep the bridge object cheap and initialise GIS/storage backends on first API use.

## Launcher source runs should self-correct to `.venv` (2026-03-24)

- What changed:
  - `mesa.py` now checks its interpreter at process start during source runs on Windows and relaunches itself with `.\.venv\Scripts\python.exe` (or `pythonw.exe` when appropriate) if it was started from the wrong Python.
- Root cause:
  - The repo already standardized `.venv` for daily development, but launching `mesa.py` from an IDE, shell, or file association could still pick a different interpreter and then fail on imports or mismatch helper behavior.
- Practical fix / decision:
  - Keep packaged `.exe` runs untouched.
  - Correct the interpreter before importing heavy GUI/runtime dependencies.
  - When relaunching, also set `VIRTUAL_ENV` and prepend the venv `Scripts` folder to `PATH` so descendant processes inherit the expected development environment.

## Embedded helper launch model (current, 2026-04-12)

- What changed:
  - `mesa.py` now lazy-imports selected helper modules and launches the embedded Qt helpers in-process through their `run(base_dir, master=None)` entry points.
  - This applies to both source runs and packaged `mesa.exe` runs for helpers that are bundled as hidden imports.
- Root cause:
  - Launching every helper as a separate process duplicated heavy imports and made the embedded-helper packaging strategy inconsistent with the runtime launcher logic.
- Practical fix / decision:
  - Use in-process launch for the embedded PySide6 helpers.
  - Keep subprocess launch only for tools that are intentionally standalone, such as the pywebview helpers and the raster-tiles helper.
  - Do not rely on old Tk-specific rules such as `tk.Toplevel(...)` or `root.after(...)` when describing the current launcher model.

## PySide6 as canonical Qt binding (2026-04-11)

- What changed:
  - The desktop launcher moved to `mesa.py`, using PySide6 (6.11.0) as the canonical Qt binding.
  - Color palette reworked from cool blue/slate to warm green/oker earth-tone palette, inspired by GRASP Desktop.
- Key API differences:
  - `app.exec_()` -> `app.exec()` (PySide6 uses the non-underscore form).
  - Enum paths like `QFont.Bold` still work in PySide6 6.x as compat aliases (resolves to `QFont.Weight.Bold`).
  - Import paths change from `PyQt5.QtWidgets` to `PySide6.QtWidgets` etc., but class/function names are identical.
- Practical fix / decision:
  - PySide6 chosen over PyQt5 for: LGPL licensing, active maintenance by Qt Company, better long-term support.
  - `mesa_qt.py` is no longer the canonical launcher name; update docs and comments to `mesa.py`.
  - Keep PyQt5 in `requirements_all_win311.txt` only where other repos/projects still depend on it; MESA itself should be documented as PySide6-based.
  - Color palette uses GRASP-inspired earth tones: background `#f3ecdf`, text `#3f3528`, accents `#715a36`/`#9b7c3d`, success `#4d7c0f`, warning `#b45309`, danger `#b02a37`.

## GitHub release posts from Zenodo (2026-04-16)

- What changed:
  - Added `devtools/github_release_from_zenodo.py` to generate a GitHub release title, tag, and markdown body directly from a Zenodo record, then optionally publish it with `gh release create`.
  - Used it to publish the GitHub prerelease for Zenodo record `19615520` as tag `5.0-beta-2026.04.16`.
- Root cause:
  - Release posts had previously been written manually on GitHub even though the canonical release metadata already existed in Zenodo.
- Practical fix / decision:
  - Use the Zenodo API (`https://zenodo.org/api/records/<id>`) as the source of truth for title, DOI, publication date, description, and bundled filename.
  - Use `gh` for the actual GitHub release creation so authentication stays with the local CLI session.
  - Generate a release preview first, then publish with `python devtools\github_release_from_zenodo.py <record-id> --publish`.

## Apple Silicon awareness for processing tuning (2026-04-23)

- What changed:
  - `_recommended_processing_tuning` in `mesa.py` now branches on `os_name == "darwin"` + `machine.startswith("arm")`. When both hold, it:
    - Reads the performance-core count via `sysctl hw.perflevel0.physicalcpu` and sizes the worker cap as `max(2, min(P-2, P))` (capped at 16), so efficiency cores do not inflate the cap.
    - Subtracts 2 GB from the RAM-tier `approx_gb_per_worker` with a floor of 2.5 GB, reflecting the more memory-efficient macOS runtime for this workload.
    - Uses `mem_target_frac = 0.70` instead of `0.85` because Apple Silicon uses unified memory shared with the GPU/WindowServer.
  - Baseline `config.ini` was also updated to match the M4 Max case: `auto_workers_max=10`, `approx_gb_per_worker=4.0`, `mem_target_frac=0.70`, `mosaic_auto_worker_max=10`, `mosaic_auto_worker_fraction=0.65`.
- Root cause:
  - The original ladder used only logical CPU count and a fixed `0.85` memory fraction. That ladder was calibrated for Windows x86_64 with discrete GPUs; on an Apple M4 Max (16c = 12 P + 4 E, 64 GB unified) it under-used P-cores and left too little headroom for the GPU/WindowServer.
- Non-regression guarantee:
  - The non-Apple-Silicon path is byte-identical to the prior behaviour (Windows ladder, `mem_target_frac=0.85`, same chunking constants). Intel Macs (`darwin` + `x86_64`) correctly fall through to that same path because the gate requires both `darwin` AND `arm*`.
  - Verified by unit-executing the function with simulated hosts: Windows 16c/64 GB, Windows 8c/16 GB, Apple M4 Max 16c/64 GB, Apple M2 base 8c/16 GB, and Intel Mac 8c/16 GB.
- Practical rule for future tuning changes:
  - Keep platform-specific adjustments additive behind a narrow gate so the Windows packaging baseline never shifts by accident.
  - If more Apple-specific tuning is needed (E-core behaviour, thermal-throttling hints), store the probe result in `cap_row` at capture time rather than re-probing inside the tuning function.

## Per-stage worker caps for skewed workloads (2026-04-24)

- Rule:
  - Stages with highly skewed per-item memory footprints need **per-stage worker caps**, not one global `max_workers`. `processing_internal.py` now exposes four independent caps in `config.ini` (all `0 = auto`):
    - `flatten_max_workers` - large-partition flatten phase (pandas groupby/merge can balloon whole partitions; keep conservative, e.g. 2 on 64 GB).
    - `flatten_small_max_workers` - small-partition flatten phase (no ballooning; can saturate CPU).
    - `backfill_max_workers` - post-flatten area_m2 backfill (I/O-bound; can run with broad parallelism).
    - `tiles_max_workers` - mbtiles raster generation (each worker holds a pickled geometry list; RAM scales with workers × group size).
- Why:
  - Original code used `max_workers` / CPU count for every stage. On an M4 Max (64 GB unified memory) a single tbl_stacked run produced 1363 partitions with median 202 KB, p95 19 MB, max 687 MB. With `max_workers=10` the flatten stage tried to allocate ~139 GB and choked. Halving to 2 workers fixed the crash but left CPU at ~15% utilisation through the other phases because the same conservative cap applied everywhere.
- How to apply:
  - On memory-constrained or unified-memory hosts (Apple Silicon), keep `flatten_max_workers` low (2-3) and let the other three caps auto-size via RAM budget.
  - On Windows/Linux workstations with ample RAM and many cores, set all four to `0` - the auto path multiplies by `mem_target_frac / flatten_approx_gb_per_worker` (or the stage-specific per-worker estimate) and clamps to CPU count, which scales up naturally.
  - Heavy-first partitioning: `flatten_tbl_stacked` splits files at `flatten_large_partition_mb` (default 50 MB) and runs the large tail first with the tight cap, then the long small tail with a wider pool. The small phase's per-worker RAM estimate is ~1/4 of the large phase's to match its actual footprint.
  - Large auxiliary DataFrames (e.g. `area_map`) are persisted to a scratch parquet (`__area_map.parquet`) before the pool spawns, so workers read it lazily instead of inheriting a pickled copy across every spawn boundary. This cuts driver-process RSS by several GB per run.
- Non-regression guarantee:
  - All four caps default to `0 = auto`. With no config changes and no psutil, the code paths fall back to the same CPU-based heuristic used previously. Existing Windows baselines are only affected if the user explicitly opts in by setting the new keys or by adopting the updated `config.ini` defaults.

## Parent-side memory in the pipeline (2026-04-26)

- Rule:
  - In `code/processing_internal.py`, the parent process must never materialise a known-large dataset (`tbl_stacked`, `tbl_flat`, similar partitioned outputs) into a single in-process `(Geo)DataFrame`. This applies most strictly to the windows *between* worker pools (e.g. between intersect and flatten), where no panic watchdog is alive.
  - For row counts: use `pyarrow.dataset.dataset(<path>).count_rows()` or reuse the count already logged by `intersect_assets_geocodes` ("tbl_stacked dataset written as folder with N parts and ~M rows").
  - For presence checks: glob the partition directory.
  - For actual data work on these tables: read inside a worker process.
- Why:
  - Three previous memory fixes on this branch (`99e5956` → `8b878c5` → `ba24a32`) all bolted guards onto worker pools - per-pool watchdog, per-stage worker caps, three-phase huge/large/small flatten split, flatten pre-flight RAM/swap check. All correct, all scoped to *inside* `Pool(...)` blocks.
  - The April-26 incident was caused by a 4-line "post-intersect cleanup" debug log added in the unguarded gap between intersect's pool and flatten's pool: `sample = read_parquet_or_empty("tbl_stacked"); log_to_gui(... f"tbl_stacked rows (sample read): {len(sample):,}")`. `read_parquet_or_empty()` resolves a partitioned directory to `gpd.read_parquet(<dir>)`, which materialises the entire dataset (1363 parts, 92,430,523 rows, geometries included) into the parent's RSS - tens of GB on top of the ~10 GB of intersect residue. None of the existing watchdogs fired because none were running in that window. The host swap-stalled; the process eventually died with no flatten log lines and no `tbl_flat`.
  - The variable was named `sample`. It was not a sample. The row count it printed was already in the log 11 seconds earlier.
- How to apply:
  - Before adding any read in `process_tbl_stacked`, `flatten_tbl_stacked`, `intersect_assets_geocodes`, or any code that runs in the parent between stages, check: "is this materialising a known-large dataset?" If yes, replace with a glob (presence), `count_rows()` (count), or move it inside a worker.
  - The new `_start_lifetime_panic_watchdog()` (started by `run_processing_pipeline`, default 90% RAM for 5s → `os._exit(137)`) is a backstop that frees the host but kills the run's progress. Treat it as a smoke alarm, not a fire suppression system - it is not a substitute for not making the allocation in the first place.
  - The docstring on `read_parquet_or_empty()` carries the same warning. Read it before calling.
- Non-regression guarantee:
  - The fix replaces the offending block with `len(list(ds_dir.glob("*.parquet")))` and adds the lifetime watchdog with conservative defaults (90%/5s) wired through `mem_lifetime_panic_percent` / `mem_lifetime_panic_grace_secs`. Existing per-pool watchdogs, per-stage caps, three-phase split, and pre-flight checks are unchanged. Windows baseline behaviour is unaffected unless `psutil` is available and pressure crosses the new lifetime threshold (which it should not under normal operation).

## QTimer.singleShot from worker threads is a no-op (2026-04-27)

- Rule:
  - Never call `QTimer.singleShot(ms, slot)` from a non-GUI thread. The static `QTimer.singleShot` binds to the calling thread's event loop; a Python `threading.Thread` worker has no Qt event loop, so the slot never fires. Route GUI updates from worker threads through a `Signal` defined on a `QObject` that lives on the GUI thread; Qt's auto-connection will queue the call onto the GUI thread.
- Why:
  - In `code/geocode_manage.py`, `_run_mosaic` started `run_mosaic` in a daemon thread via `_run_in_thread`. The mosaic step's `_after(success)` callback runs at the tail end of `run_mosaic` *inside that same worker thread*. The previous code used `QTimer.singleShot(200, self._update_mosaic_status)` to refresh the status label from "Running…" to "OK"/"REQUIRED". The log line and progress bar updated correctly (those went through `self._signals.mosaic_line.emit(...)` and `progress_update.emit(...)`, both `Signal`s, which are queued cross-thread), but the status label stayed pinned at "Running…" forever because the QTimer slot never executed.
- How to apply:
  - When you see a worker thread that needs to refresh the GUI on completion, add a dedicated `Signal()` to the window's `_Signals` `QObject`, connect it to the slot in `__init__`, and `emit()` from the worker. The fix here added `mosaic_finished = Signal()` and replaced the `QTimer.singleShot` call with `self._signals.mosaic_finished.emit()`.
  - This pattern already existed in the same file for `mosaic_line` and `task_finished`. The bug was a one-off shortcut that bypassed it.
- Non-regression guarantee:
  - The fix is a three-line change confined to mosaic completion routing: a new `Signal`, one `connect` call, and one `emit` swap. The worker function (`run_mosaic`), the thread runner (`_run_in_thread`), and `_update_mosaic_status` itself are unchanged. No new dependencies; no behaviour change on other threads or other helpers.

## Evaluate must cover every host-sensitive config family (2026-04-27)

- Rule:
  - When a config family scales with host capability (CPU count, RAM tier, unified-vs-discrete memory), `_recommended_processing_tuning` in `mesa.py` must emit values for *all* keys in that family. A key the function doesn't touch keeps whatever's in the repo default `config.ini`, which is calibrated to whoever last committed it.
- Why:
  - The mosaic boundary-extraction stage has its own worker-sizing knobs (`mosaic_auto_worker_fraction`, `mosaic_auto_worker_max`, `mosaic_extract_chunk_size`) that are independent of `max_workers` / `auto_workers_max`. The Apple Silicon tuning pass (commits `99e5956` and `ba24a32`) set those keys to M4-tight values in the committed `config.ini` (fraction=0.65, max=10, chunk_size=1000) but did not extend `_recommended_processing_tuning` to write them. Result on a 16-core / 127 GB Windows host running Evaluate → Commit: Stage 2 / flatten / backfill / tiles all moved to Windows-appropriate values, but mosaic kept the M4-tight settings silently. Mosaic ran with 10 workers (16 × 0.65 capped at 10) and coarse 1000-asset chunks, leaving 6 cores idle through the long tail.
  - The user noticed because the mosaic step felt incredibly slow and asked "did I forget to turn some knobs?". Yes — knobs Evaluate did not know about.
- How to apply:
  - When adding a new platform-sensitive config family, audit `_recommended_processing_tuning` and add the keys to its `recommendations` dict and rationale text. Test by simulating at least three hosts (e.g. Windows 16C/127GB, Apple M4 16C/64GB, Apple M2 8C/16GB) and confirm each row produces sensible values.
  - For mosaic specifically: Apple Silicon gets `fraction=0.65, max=10` (max=12 above 96 GB) because unified memory limits how much extraction parallelism is safe. Non-Apple gets `fraction=0.75, max=0` (unbounded; per-worker 1.5 GB RAM budget naturally caps it). `mosaic_extract_chunk_size` ladders 1000/500/250 by core count to improve load balance as worker count grows.
- Non-regression guarantee:
  - The change is additive: existing keys keep their values, three new keys appear in the Evaluate table. Users who never click Commit see no change. The repo-default `config.ini` is unchanged in this commit; first-run users on either platform should run Evaluate → Commit to get host-appropriate values. Future tuning passes for new config families should follow this pattern.

## Mosaic union reduction is the silent long-tail (2026-04-27)

- Rule:
  - "Reducing coverage" / "Reducing edges(final)" log lines that stretch for hours indicate `mosaic_coverage_union_batch` and `mosaic_line_union_max_partials` are too low for the host. GEOS `unary_union` is single-threaded and memory-bandwidth sensitive; many small batches produce many small unions, which then require many pairwise reduction rounds — each of which is another serial `unary_union` call. Bigger batches and a higher partials ceiling collapse the total work into fewer-but-bigger unions, which on hosts with ample RAM is dramatically faster end-to-end.
  - When the heartbeat goes silent for tens of minutes during reduction, the process is *not* hung — it is inside a single very-large `unary_union([a, b])` call that won't emit progress until it returns. Confirm liveness via `Get-Process` (CPU climbing) before considering a kill.
- Why:
  - On a Windows 16-core / 127 GB host with the M4-tight repo defaults (`mosaic_coverage_union_batch=500`, `mosaic_line_union_max_partials=16`), a single basic_mosaic run on a moderate dataset spent ~7 hours in the streaming "Reducing coverage" intermediate-reduction loop alone, then another 2+ hours in `edges(final)` round 1 with one merge stuck inside `unary_union` for 2 hours without a heartbeat. The bottleneck is per-merge cost in GEOS, which on Windows runs noticeably slower than on Apple Silicon at equivalent core counts because Apple's high single-core throughput plus shared-memory bandwidth fits the workload well.
  - `_recommended_processing_tuning` was extended in this same commit chain to emit two new keys per host:
    - Apple Silicon RAM tiers: 500/16, 1000/16, 1500/24, 2000/32 (≤16 / ≤32 / ≤64 / >64 GB).
    - Non-Apple RAM tiers: 500/16, 1000/24, 2000/32, 4000/64.
  - Apple Silicon stays a touch tighter because unified memory peaks during a single big `unary_union` call must not crowd the GPU/WindowServer.
- How to apply:
  - When a user reports slow mosaic on Windows or large-RAM Linux: check `config.ini` for `mosaic_coverage_union_batch` and `mosaic_line_union_max_partials` at low values (500/16). Run Evaluate → Commit to apply host-appropriate values.
  - Last-resort escape hatch for an extreme dataset: `mosaic_coverage_union = false` skips the whole coverage-reduction stage and falls back to STRtree for face filtering. Trade-off: slower per-face filtering, but no hours-long single-threaded merge tail.
- Non-regression guarantee:
  - Keys default to existing repo values when missing; small RAM tiers (≤16 GB) keep the prior 500/16 defaults so memory-constrained hosts see no change. Larger hosts opt in via Evaluate → Commit.
- Follow-up planned:
  - Per `cooperation.md` exchange (2026-04-28), the mosaic batching keys are placed in Evaluate as a temporary measure to unblock the 7-hour stall. Apple Silicon Claude takes a follow-up commit to migrate them into `auto_tune.py` with a `geocode_manage` call site, so all runtime worker auto-sizing lives in one place. When that lands, this section should be updated to reference `auto_tune` as the source of truth and the Evaluate emissions become a fallback or get removed.

## Dissolve must not synthesise a constant key when no uniform column exists (2026-04-28)

- Rule:
  - In `code/asset_manage.py` `_dissolve_by_attributes`, when partitioning attribute columns into uniform vs diverging produces an *empty* uniform set, **skip the dissolve and return the original gdf**. Do not fall back to a synthetic constant key. Constant-key dissolve groups every polygon in the layer together, and after `explode()` the result is one polygon per connected geometric component — i.e. the layer reduced to its natural extent. That destroys the boundary information `basic_mosaic` needs to subdivide its faces, and where multiple such layers overlap continuously, the mosaic produces one mega-face spanning huge fractions of the project area.
- Why:
  - April-28 incident: re-imported assets with smart-key dissolve. At import time, `tbl_asset_object` rows have no per-group classifying attributes — importance / susceptibility live in `tbl_asset_group`, set by `processing_setup` *after* import. So the smart-key partition saw every column as diverging (cell IDs / FIDs / per-pixel measurements) → `uniform_cols` empty → fell back to synthetic constant for layers like Wetlands_AGEMP (2.6 M cells), CRENVU_X (~321 k), Land Condition_X (~550 k). Each of those layers collapsed to a few big connected-region polygons covering the layer's natural geographic extent.
  - Measured damage in `tbl_flat`:

    | Metric | Pre-incident run | Post-incident run |
    |---|---:|---:|
    | basic_mosaic cells | 9,671,688 | 3,900,125 (-60 %) |
    | Median cell area | 223 m² | 1,000 m² (4.5×) |
    | Max cell area | 1,993 km² (one outlier) | 43,021 km² (21×) |
    | Cells > 1,000 km² | 0 | 4 cells = 47.7 % of project |
    | Code A (sens=25) share | 25.4 % | 72.0 % |

  - The 43,021 km² mega-face had 22 distinct asset groups overlapping it geometrically; `tbl_stacked` confirmed 1,123 individual asset polygons attributing to it. Surface_water (imp=5, sus=5) and CRENVU_21-31 (imp=5, sus=5) both correctly contributed sens=25 → `sensitivity_max = 25` was mechanically correct given the inputs. The bug was upstream: the layer dissolves stripped boundary detail that `basic_mosaic` needed to subdivide that 43 k km² region into smaller faces.
- How to apply:
  - The new behaviour: if `uniform_cols` is empty, skip dissolve, log `no uniform attribute column to key on; skipping dissolve, keeping N original polygons`, append `(label, n_in, n_in, "no_uniform_key")` to the per-import stats so the final import summary reflects how many layers were skipped vs really merged.
  - Layers with at least one column that has the same value on every row (e.g. one-class-per-file land-cover datasets where the file's `class_name` column is uniform) still dissolve cleanly.
  - Tradeoff acknowledged: pure raster grids without a classifier keep their per-cell granularity and produce the visual moire the smart-key dissolve was originally added to fix. Moire is *local visual noise*; the mega-face was a *quantitative* error propagating max-sensitivity across 35 % of the project area. Moire is the better failure mode.
- Non-regression guarantee:
  - The skip path fires only when *every* attribute column has cardinality > 1 (i.e. nothing to honestly key by). Layers with at least one uniform column behave exactly as in the smart-key implementation.
  - The "Dissolve adjacent polygons (recommended)" import checkbox stays default-on; it just becomes a no-op for layers without a classifying attribute, which is the safe default.

## Wiki note: data preparation guidance (folded into wiki Data page on 2026-04-28)

This guidance was folded into the wiki **Data** page (`mesa.wiki/Data.md`) on 2026-04-28 as the "Preparing your data" section, with the dissolve incident summarised in "Gridded / raster-derived asset layers are the failure mode". The original operator-facing language is preserved here so future maintainers can reconcile the two if either drifts:

- **Ecological / organic asset polygons work best.** Wetland outlines, settlement footprints, river polygons, protected-area boundaries, atlas pages — anything where the polygon shape carries real geographic information. `basic_mosaic` subdivides on those boundaries, so each mosaic face represents a meaningful "what overlaps here" region.
- **Gridded / raster-derived asset layers are the failure mode.** Every-pixel-is-a-polygon datasets — typically the result of someone running `raster_to_polygon` on a classification raster — cause two distinct problems in MESA:
  1. **Per-cell visual moire**: `sensitivity_max` paints each individual cell, and the source grid pattern shows up in the mosaic visualisation. Local cosmetic problem.
  2. **Mosaic-face collapse if the cells form large continuous coverage AND the layer has no honest classifier column**: the import-time dissolve has no way to distinguish "real per-cell variation" from "noise per-cell IDs". Either you get moire (no dissolve) or mega-faces that propagate max-sensitivity across huge regions (constant-key dissolve — the April-28 regression). After this commit, the mega-face path is closed; the moire one is the deliberate fallback.
- **Operator recommendations:**
  - **Vectorise-and-classify before import.** Group adjacent same-value raster cells into polygons at the data-prep stage (in QGIS: `r.to.vect`, then `Dissolve` keyed on the value). The result is a layer with N polygons (one per class region) and a meaningful classifying column the dissolve can honestly key on.
  - **One file per sensitivity bin** is the simpler workaround when full vectorisation is impractical. MESA already supports this (e.g. `SpeciesRichness2010_0-5.shp` / `_6-10.shp` / `_11-15.shp` etc.) — each file's importance/susceptibility is set per asset group in `processing_setup`, so within a file the attributes are uniform and the dissolve has something to key on.
  - **Any layer with millions of polygons at sub-100 m resolution** should be considered a data-prep candidate. If the user can't reduce the polygon count, expect moire visual cost, but at least no quantitative bleed.
- **Dissolve checkbox semantics** (for the UI doc): "Dissolve adjacent polygons (recommended)" means *merge polygons that share an honest classifying attribute*. Layers with no such attribute are skipped (kept as-is), with a log line stating that. This is correct conservative behaviour, not a missing feature.

## auto_tune mutations must reach flatten / backfill (2026-04-29)

- Rule:
  - `flatten_tbl_stacked` must use the *same* `cfg` object that `auto_tune_in_place` mutated, not re-read `config.ini` from disk. Pass `cfg=cfg` from `run_processing_pipeline`. The disk re-read path is kept only as a fallback for direct callers that don't have the in-memory cfg.
- Why:
  - `auto_tune_in_place` writes its derived values into `cfg["DEFAULT"]` *in memory only* — it does not persist to disk. `process_tbl_stacked` was always called with the auto-tuned cfg object, so intersect saw the mutations. But `flatten_tbl_stacked` was called only with `config_file` (a Path) and re-read cfg from disk inside, which gave it the un-tuned (= zero / missing) values. `_resolve_phase_workers` then fell into the auto-derive-from-RAM path, which by the time flatten / backfill runs (hours after pipeline start) sees parent-RSS bloat and tight available memory → derives 1 worker.
  - April-29 incident: pipeline started at 23:12 with `[auto-tune] backfill_max_workers = 16  (avail 34.9 GB / 1.5 GB per-backfill-worker = 16)`. ~13 hours later when backfill actually ran, `cfg_local = read_config(config_file)` re-read disk values, saw `backfill_max_workers = 0`, the resolver auto-derived against `avail ≈ 5 GB / 2.0 GB per-worker = 1`, logged `Backfill: 1363 partitions using 1 workers…`. At ~106 s/partition (12× slower than the normal 9 s/partition with parallel workers and lighter parent), the user was looking at a ~31-hour ETA on a single-threaded loop. Operator killed and chose Option C (skip backfill, keep tbl_flat already-written, run tiles, fix bug).
- How to apply:
  - Whenever a stage in `run_processing_pipeline` reads worker / partition / RAM-budget values that auto_tune manages (`max_workers`, `flatten_max_workers`, `flatten_small_max_workers`, `flatten_huge_partition_mb`, `tiles_max_workers`, `backfill_max_workers`), it must do so via the in-memory cfg object — either directly or by being passed it from the pipeline driver.
  - Same rule will apply to the planned `geocode_manage` mosaic call site for the eventual mosaic-batching auto_tune migration.
- Non-regression guarantee:
  - The `cfg` parameter on `flatten_tbl_stacked` defaults to `None`. When `None`, the old disk-read fallback runs, so direct callers (e.g. `run_flatten_only.py` if it ever returns) keep working. The fix only takes effect when the pipeline driver explicitly passes the auto-tuned cfg.

## Each materially-costly pipeline stage gets its own run flag + UI checkbox + standalone function (2026-04-29)

- Rule:
  - When a step inside the data-processing pipeline has wall-time on the order of minutes-to-hours (rather than seconds), it must be exposed as an *independent* stage:
    1. Standalone top-level function in `processing_internal.py` (e.g. `flatten_tbl_stacked`, `backfill_tbl_stacked`).
    2. Soft-validating: if a required input is missing on disk, log a clear skip line and return — do not raise.
    3. `run_X` boolean flag plumbed through `run_processing_pipeline` → `run_headless` → `run_data_process` → `ProcessPlan` → `run_selected`.
    4. Per-stage CLI flag `--no-X`.
    5. Sub-checkbox in the Advanced-mode `ProcessRunnerWindow` cascade so the user can rerun just that step.
  - Stage labels in the run log get split sub-numbers (`[Stage 3a] Flatten`, `[Stage 3b] Backfill`) so the operator sees them as distinct steps without breaking the existing "stages 1-4" mental model.
- Why:
  - April-29 incident: backfill (area_m2 enrichment of `tbl_stacked` from `tbl_flat`) was inlined inside `flatten_tbl_stacked` as "9. Parallel Backfill". Three real costs of inlining surfaced together:
    1. **Hidden wall-time.** Backfill ran ~31 h single-threaded on the user's project before the user even realised it was a separate logical phase from flatten. From the operator's perspective flatten just "took 31 hours" — the cost lived in code that didn't have its own log banner.
    2. **Hidden cfg propagation bug.** `flatten_tbl_stacked` re-read `config.ini` from disk, missing `auto_tune_in_place`'s in-memory mutations. The bug was discoverable only by digging into why backfill — *inside* flatten — was at 1 worker when auto-tune said 16. As a separate stage with its own log banner the disconnect would have been obvious immediately.
    3. **No independent rerun path.** Operator wanted to run only Tiles after killing the slow backfill (Tiles only needs `tbl_flat`, which was already on disk). Couldn't, because the only way to "skip backfill" was to skip flatten entirely, which would have skipped writing `tbl_flat`. Forced the choice between waiting 31 h or redoing 14+ h of intersect+flatten just to get to Tiles.
  - Splitting Backfill out into its own stage solved all three at once.
- How to apply:
  - When introducing a new heavy step (e.g. the planned `geocode_manage` mosaic auto-tune call site, or anything else that crosses the minutes-of-wall-time threshold), don't inline it inside an existing stage's function. Give it its own:
    - top-level function with `(config_file, *, cfg=None)` signature,
    - log banner `[Stage Nx] <stage name>: <one-line summary>`,
    - `run_X` flag with default `True`,
    - CLI `--no-X` flag,
    - Advanced-mode checkbox, with the master "Process" cascade including it.
  - Soft validation is mandatory: missing-input → log + return, never raise. The whole point of independent stages is independent rerunnability, which depends on stages being safe to start from cold.
  - The Advanced-mode UI grouping rule: data sub-stages (everything that touches `tbl_*` files) goes in the left grid column; post-data stages (Tiles / Lines / Analysis — things that consume the data tables) go in the right column. Prep / Intersect / Flatten / Backfill currently fill the left column; future data-side stages slot in there.
- Non-regression guarantee:
  - All `run_X` flags default to `True`, so a caller that doesn't know about the new flags still gets the full pipeline. The Backfill split is a pure refactor of behaviour the previous flatten function already had — same code, same outputs, just gated by its own checkbox.

## Flatten pre-flight should consider dataset size (2026-05-03)

- Rule: Flatten's pre-flight gate evaluates two independent signals and aborts only when *both* fail (system-wide `vm.percent` AND a dataset-aware headroom estimate). The swap-residue check stays a separate hard signal.
- Why: A user reported `[flatten] PRE-FLIGHT ABORT: vm.percent 63.4% > 60%` on a 31 GB Windows host with ~12 GB free running a tiny dataset (130 K rows, ~5 MB on disk). The old gate looked only at system-wide `vm.percent` against a fixed 60% limit, so any host that happened to have everyday desktop apps open before MESA started was blocked from flatten regardless of how small the actual workload was. Auto-tune already drops to `flatten_max_workers=1` in that situation, but the gate ignored that and also ignored on-disk dataset size. Estimated peak for that dataset is ~3.5 GB; available was 11.6 GB — passes the new headroom check by 3×, so flatten now proceeds.
- How to apply: Defaults are tuned to match auto-tune's per-worker model (10× parquet→geopandas amplification, 500 MB per-worker floor, 1.5 GB parent overhead, 1.25× safety on available RAM). When tweaking flatten memory behaviour, prefer `flatten_preflight_avail_safety_factor` (operator-facing) over the internal `flatten_preflight_amplification` / `_per_worker_floor_mb` / `_parent_overhead_gb` knobs. If the gate ever permits a real OOM, the *first* place to look is whether the amplification factor needs raising for that data shape — not whether the safety factor is too low.
- Non-regression guarantee: Big datasets on starved hosts still abort (both gates fail). Big datasets on idle, beefy hosts now go through (headroom passes). The old single-gate behaviour can be restored by setting `flatten_preflight_avail_safety_factor` to a number large enough that the headroom check never passes (e.g. `100`), reducing the dual gate to "vm.percent only" — but no operator should need that.

## basic_mosaic boundary-bleed in sensitivity_max (2026-05-04)

- Rule: After `gpd.sjoin(..., predicate='intersects')` between geocode cells and assets, drop result rows whose `(cell ∩ asset)` overlap is below `_BOUNDARY_ONLY_OVERLAP_MIN_M2` (currently 1 m²). Apply this regardless of geocode group; only the `predicate='contains'` (point-asset) branch can skip it.
- Why: A user spotted an H3_R10 hex coloured B (sensitivity 16) sitting inside a basic_mosaic face coloured A (sensitivity 25). Direct inspection of `tbl_flat` and `tbl_asset_object` for that location showed the basic_mosaic face was 100% covered by Coral/Algae (importance 5 × susceptibility 4 = 20 = B) and 0.0 % covered by Seagrass — yet `assets_overlap_total = 1222` and `sensitivity_max = 25` because 515 Seagrass features and 4 other groups *shared boundary edges* with the face. basic_mosaic faces are constructed by polygonising the union of all asset boundaries, so by construction every neighbouring asset's boundary is a face edge; `predicate='intersects'` is `True` for boundary-only contact, and the per-cell `max` aggregator in `_select_extreme_local` then picks up the highest neighbour's sensitivity even though it covers none of the face. Hex grids escape this by accident — H3 boundaries don't coincide with asset boundaries, so the same join produces interior overlaps. Empirical area distribution for the failing face: every Seagrass "intersection" had area below 3 µm² (max 2.87e-6 m²); the smallest real Coral/Algae overlap was the face itself. A 1 m² threshold cleanly separates precision noise from real overlap.
- How to apply: Any new sjoin that pairs polygonal geocode cells with polygonal assets must run results through `_drop_boundary_only_joins(res, asset_df)` before downstream aggregation. The helper (defined in `processing_internal.py`) reprojects to EPSG:3857 only for the area calc, then filters. `shapely.touches` and DE-9IM `'2********'` are *not* sufficient on their own — both still admit nano-area floating-point "overlaps" that pass the predicate but are noise. Use a metric area threshold. Reuse `_BOUNDARY_ONLY_OVERLAP_MIN_M2` rather than introducing a parallel knob; if a per-stage threshold is ever needed, lift it to config.ini alongside `flatten_sliver_min_area_m2`.
- Non-regression guarantee: H3 cells with real interior overlap are unaffected (smallest legitimate overlap on a tested R10 hex is the full hex area, ~17 000 m², orders of magnitude above the threshold). The filter is wrapped in `try/except` and falls back to the original join result on any failure rather than silently dropping rows. Point assets continue to use `predicate='contains'` and skip the filter.

## Parallelise the basic_mosaic reduction tree per round (2026-05-06)

- Rule: `_tree_reduce_unions` in `geocode_manage.py` now runs the independent pairwise unions of one round in a `multiprocessing.Pool` (default 4 workers, knob `mosaic_reduce_workers`). Late rounds with one or two merges automatically drop to (near-)serial because `round_workers = min(n_workers, merges_total)`. Output is bitwise-identical to the serial path; pairs within a round are independent and `unary_union` is associative+commutative, so processing order does not change the final geometry.
- Why: A user's basic_mosaic on Windows had stalled at 6+ hours into edges/coverage(final) reduction with 11+ idle cores. The function was documented as single-cored ("GEOS unary_union is typically single-threaded, so this stage can look like 'only one core' in Task Manager"). Empirical edges(final) timings on that run: per-merge cost grew ~3.8× per round (12 s → 40 s → 154 s → 617 s → 2,348 s), per-round time grew ~1.9× (335 s → 555 s → 1,077 s → 2,470 s → 4,696 s); coverage(final) round 1 alone took 4,645 s. Extrapolating coverage rounds to completion put basic_mosaic finishing 36–40 hours from the start of round 2. Round 1 with 28 independent merges was the worst single waste — running 4 in parallel turns wall-clock from 28×166 s into ⌈28/4⌉×166 s ≈ 1,162 s, a ~4× speedup.
- How to apply: For the GUI mosaic build, the value flows from `config.ini` → `_build_basic_mosaic` (`reduce_workers = _cfg_int(cfg, "mosaic_reduce_workers", 4)`) → all six `_tree_reduce_unions` callers in the builder (the early `flush_lines` / `flush_coverage` reductions, the periodic mid-build reductions, and the two `(final)` reductions). The retry path inside `_unary_union_safe` deliberately stays serial to avoid recursive Pool creation when a single union OOMs and is being chunked. `maxtasksperchild=1` keeps each worker's address space minimal — they each handle one pair, return the result via pickle, then exit and are replaced. Workers see the geometries through pickle, so they need to be importable at module level (`_reduce_pair_worker`). On a Pool failure the round falls back to the existing serial `_unary_union_safe` path so robust retry chunking is preserved.
- Non-regression guarantee: Setting `mosaic_reduce_workers = 1` restores the exact previous serial behaviour. Per-round results are deterministic regardless of worker count because pair completion order does not affect what pairs the next round sees (only that they're all `unary_union(a,b)` of the same input set). The retry path (chunked fallback inside `_unary_union_safe`) is unchanged.

## Diagnose small A–E buckets — sensitivity ↔ sensitivity_code consistency check (2026-05-04)

- Rule: When an A–E bucket (especially D or E) looks unexpectedly small, run `devtools/diag_sensitivity_consistency.py` *before* suspecting a calculation bug. The script bins each row's value into A–E and compares against the stored code; both `tbl_stacked` (per-asset `sensitivity` vs `sensitivity_code`) and `tbl_flat` (per-cell `sensitivity_max` vs `sensitivity_code_max`) must come back 0 mismatches. If they do, the small bucket is the max-shadowing dynamic of dense overlapping assets, not a code bug — look at the test setup before touching aggregation code.
- Why: `_select_extreme_local` in `processing_internal.py` picks the surviving row's `cat` field directly rather than re-deriving it from the surviving `sv`. Tie-breaking on equal `sv` is alphabetically-earliest `cat` (A wins over B…E), so a desync between per-asset `sensitivity` and `sensitivity_code` (e.g. hand-edited parquet, partial reprocess) would systematically bias upward and starve D/E. On 2026-05-04 a user reported D stuck at 0.2 % despite shifting test assets into D; the diagnostic came back 0 / 94,412 mismatches in `tbl_stacked` and 0 / 19,746 in `tbl_flat` across basic_mosaic + 5 H3 levels. The small-D was real shadowing — the D-target asset (rubble) was geographically embedded inside a higher-class geomorphic layer that always wins the per-cell max. The line/segment path (`tbl_segment_flat`) re-derives the code from the value via `apply_classification_to_gdf` and is immune to the desync risk.
- How to apply: Trigger `python devtools/diag_sensitivity_consistency.py` after any reprocess that changes asset importance/susceptibility values, or whenever a category bucket looks suspiciously thin. Bins are A:21-25, B:16-20, C:11-15, D:6-10, E:1-5. Runs in ~5 s on a 100 K-row stacked. Per-geocode-group breakdown helps localise drift if any partition is stale.
- Non-regression guarantee: n/a (diagnostic only, no code change).

## Optional Segment stage — name collision + parent-side memory (2026-06-05)

- Rule: The new optional "Segment" stage (`code/segmentation.py` + `segment_tbl_stacked` in `processing_internal.py`) writes `tbl_segmentation` / `tbl_segmentation_profiles` — NOT `tbl_segments`. `tbl_segments` already exists and belongs to the Lines pipeline (line splits: `tbl_segments` → `tbl_segment_stacked` → `tbl_segment_flat`). Do not reuse that name for geocode segmentation.
- Why: The first integration draft proposed `tbl_segments` for the geocode-segmentation output; the data model (`devtools/docs/data_model.graphml`) revealed the collision with the Lines stage's existing table. A shared name would have made the report engine and any `read_parquet_or_empty` lookups ambiguous. Renamed everything to `tbl_segmentation*` before wiring.
- How to apply: Segment runs after Backfill, default OFF (GUI checkbox "4b. Segment", CLI `--segment`, or `segment_enabled = 1`). It reads `tbl_stacked` per geocode layer with a `pyarrow.dataset` filter on `name_gis_geocodegroup` *inside a spawned Pool worker* (one layer per task) — the orchestrator never materialises a layer, honouring the parent-side memory rule. Output carries no geometry (join to `tbl_geocode_object` on `code` at render time). Worker cap is auto-tuned via `_derive_segment_max_workers` (config `segment_max_workers`, `segment_approx_gb_per_worker`). The stage uses the hard-panic watchdog only — a single geocode layer is not splittable, so the soft-throttle drain/restart loop (used by backfill/flatten) is deliberately not applied here.
- Non-regression guarantee: Stage is OFF by default everywhere (orchestrator param `run_segment=False`, GUI unchecked and kept out of the master cascade, CLI requires explicit `--segment`, config `segment_enabled=0`, report `include_segmentation=False`). With it off, no new files are written and no existing behaviour changes. Validated on the real store for layers H3_R5/H3_R6 (signatures + agglomerative-ward) through the actual `segment_tbl_stacked` spawn path; full GUI end-to-end run on basic_mosaic still to be done by the operator.

## Segmentation report: sort zones by area, default to basic_mosaic (2026-06-06)

- Rule: In the segmentation report tables, sort zones by **total area (km²) descending**, not by polygon count, and show a `total_area_km2` column. The Segment stage segments **basic_mosaic only by default** (config `segment_geocode_layer` blank → basic_mosaic; `all`/`*` → every level; or a comma-separated list); the report's "Segmentation (area types)" GUI group offers one checkbox per *already-segmented* level (basic_mosaic checked).
- Why: A tiny high-sensitivity cell would top a mean-sensitivity sort and read as noise to a report reader, while a conditional damping rule would be opaque. Area is the single intuitive ordering ("biggest zones first") and the row already carries n_polygons + sens_mean for context. Segmenting all 7 geocode levels by default produced redundant coarse-grained outputs nobody reads and cluttered the level pickers — basic_mosaic is the canonical analytical layer, so the rest are opt-in. Method (signatures vs a specific cluster method) moved from a repeated table column into the sub-heading, since each sub-table is one method.
- How to apply: Per-zone area comes from per-cell `area_m2` — primary source is the `area_m2` already in `tbl_stacked` (backfilled, constant per code → `groupby("code").max()`), falling back to `tbl_flat` filtered by layer, then to NaN → the table shows "–" and sorts by polygon count. `tbl_segmentation_profiles` gained `total_area_km2`. The report (`code/report_generate.py`) renders one sub-table per method under a method-named `heading(4)`, sorted by area desc; `generate_report` takes `segmentation_layers: list | None` (GUI multi-select) and falls back to basic_mosaic when `include_segmentation` is set with no explicit list.
- Non-regression guarantee: Feature is pre-release and still OFF by default. Validated on H3_R6 (area populated, monotonically area-sorted) and a bounded basic_mosaic area-presence check (area_m2 100% non-null in tbl_flat); the full 68M-row basic_mosaic segment run is left to the operator's GUI run to avoid loading 68M rows in a throwaway process.

## Segmentation spatial view belongs in the unified map, not a standalone window (2026-06-06)

- Rule: Do not give segmentation its own map window. Its spatial dimension is just another map layer and belongs in the planned unified Asset + Results map app (as a toggleable overlay with a level selector + signatures/clusters sub-toggle). Its analytical dimension (signature mosaic, area-sorted zone tables) lives in the Word report. Keep `segmentation.build_overview_geojson()` as the spatial renderer.
- Why: A standalone "Segmentations overview" pywebview window was built and parked the same day — it added a 4th map surface (Asset map, Results map, report, segmentation) exactly while the operator's direction is to *merge* Asset map + Results map into one map app. Fewer map surfaces, not more. The hard/valuable part (dissolve 9M cells → a few zones → cached coloured GeoJSON) is in `build_overview_geojson`, independent of any window, so parking the wrapper cost nothing.
- How to apply: When building the unified map app, add "Segmentation" as a layer fed by `build_overview_geojson(gpq_dir, layer, mode)` (cache under output/cache/segmentation_overview/). Reuse the level-selector / legend / area-sorted-zones-table UX from devtools/docs/SEGMENTATION_OVERVIEW_VIEWER_PLAN.md. Do not re-introduce a separate segmentation window.
- Non-regression guarantee: Removing `code/segmentation_overview.py` + its button left the Segment stage, the report section, and the renderer untouched; the renderer is unused until the unified map app calls it.

## Segmentation map must be MBTiles, not on-the-fly vector dissolve (2026-06-06)

- Rule: Render the segmentation map as pre-rendered raster MBTiles (like the index layers), not as a client-side vector dissolve. The vector path (`segmentation.build_overview_geojson`) is now hard-capped at `max_cells=2_000_000` and only used for small levels / legend+stats; above the cap it returns `{"too_large": True, ...}` and the viewer shows a message.
- Why: The unified map's Segmentation tab dissolved `tbl_geocode_object` filtered to the level in-process. For basic_mosaic (~9M cells, ~1 GB+ geometry) the dissolve OOM'd the pywebview subprocess and the window died **silently** — diagnosed as "is segmentation crashing the whole thing?" Yes. The Overview/Results tab was an empty stub at the time, so it was not the cause. The index layers already avoid this by using `tiles_create_raster.py` → `output/mbtiles/<group>_<kind>.mbtiles`; segmentation was the only layer doing client vector.
- How to apply: Add categorical layer modes to `tiles_create_raster.py` (`seg_signatures`, `seg_clusters`) that join `tbl_flat` (group, geometry, code) with `tbl_segmentation/<group>.parquet` (code → signature / cluster_id) and colour per `segmentation._signature_colour` (A–E) / cluster palette → `<group>_seg_signatures.mbtiles` / `<group>_seg_clusters.mbtiles`. Generate in the Tiles stage when segmentation outputs exist. Consume as raster tile layers in map_overview / combined_map; take the legend + zones table from the tiny `tbl_segmentation_profiles` (no vector needed). Then a re-run of the Tiles stage is required to produce the segmentation tiles.
- Non-regression guarantee: The size guard is the only behaviour change shipped so far; small levels still render as vector exactly as before. The MBTiles work is planned, not yet built.

## Segmentation MBTiles auto-generate in the Tiles stage (2026-06-06, Phase A)

- Rule: `tiles_create_raster.py` renders `<group>_seg_signatures.mbtiles` (always) and `<group>_seg_clusters.mbtiles` (when cluster_id present) for any group that has `tbl_segmentation/<group>.parquet`. No flag — auto-gated on the file's existence (operator asked for auto-generate). Re-run the Tiles stage to produce them after segmenting.
- Why: The segmentation map must be pre-rendered raster like every other index layer (see 2026-06-06 entry on the silent vector-dissolve crash). Categorical colours are precomputed per feature in `main()` (signature ramp via `segmentation._signature_colour`, cluster palette via `segmentation._overview_colour`) and shipped to tile workers through a new `colors_by_mode` arg → `_G_COLORS_BY_MODE`; `_render_one_tile` paints `mode.startswith("seg_")` from that per-feature RGBA. `code` was added to the optional read columns (guarded) to join tbl_flat geometry ↔ segmentation category.
- How to apply: The viewer consumes `output/mbtiles/<group>_seg_{signatures,clusters}.mbtiles` as raster tile layers (Phase B). Legend + zones come from `tbl_segmentation_profiles` (no vector). The vector `build_overview_geojson` stays only for small levels / fallback and is hard-capped at 2M cells.
- Non-regression guarantee: Seg layers only render when a segmentation partition exists; all existing index layers are unchanged. `code` is optional, so datasets without it still tile.

## combined_map tile-URL parsing + false-positive validation (2026-06-07)

- Rule: combined_map's tile route is `/tiles/<name>/<z>/<x>/<y>.png` → **5** path segments (map_overview's is `/tiles/<kind>/<cat>/<z>/<x>/<y>` → 6). Parse with `len(parts)==5` and z=parts[2], x=parts[3], y=parts[4]. And when validating a tile server, NEVER use the blank/placeholder PNG as the stored test tile — use distinct bytes, else a blank-on-miss path returns identical bytes and the test false-passes.
- Why: combined_map was copied from map_overview's handler with `len(parts)!=6` and z/x/y at parts[3..5]; every overlay tile fell through to blank, so the Overview map zoomed (basemap OK, bounds from metadata) but no layer ever drew. My synthetic test stored `BLANK_PNG` as the tile content, so "served == stored" was true even though it served the miss-blank — the bug shipped. Caught only when the operator reported "no map on any layer". Re-validated against a real mbtiles with the actual stored blob (890 bytes, matched).
- Also: read A–E `category_colour` (hex like `#bd0026`) with `inline_comment_prefixes=(';',)` only — including `'#'` strips the value to empty.
- How to apply: For any loopback tile server, assert a served tile equals the real SQLite blob (distinct, non-blank) at a known (z,x,y) with the TMS flip `tms_row=(1<<z)-1-y`. Keep combined_map's route shape in sync with the handler's segment count.
- Non-regression guarantee: n/a (bug fix). Index tiles now render; the A–E area chart (area_stats.json + config colours) is restored on the Overview tab.

## Segmentation robust to a corrupt tbl_stacked partition + combined_map Export PNG (2026-06-07)

- Rule: `segmentation._read_layer_stacked` tries the fast whole-dataset `pyarrow` read, and on failure falls back to a per-file read that **skips unreadable partitions with a named warning** (recommending re-Intersect) instead of aborting the whole Segment stage. One corrupt parquet must not kill segmentation.
- Why: The operator's Segment runs failed with "Parquet magic bytes not found in footer" — exactly 1 of 1363 `tbl_stacked` partitions (part_21506_…, 480 KB, truncated write on 2026-06-07 01:43) was corrupt, and `ds.dataset(dir).to_table()` opens all files so the bad one aborted the read → no `tbl_segmentation` → no seg tiles → blank Segmentation tab. After the fix, basic_mosaic reads 68,046,771 of 68,137,097 rows (the ~91k from the bad partition are dropped, logged). The corrupt partition is a latent landmine for any flatten/backfill re-read too — the real fix is to re-run Intersect (Stage 2); do NOT silently delete it.
- How to apply: After a corruption warning, re-run Intersect to rebuild `tbl_stacked`. combined_map also gained an Export PNG button (html2canvas of the active tab's map → `Api.save_png` Save dialog), matching map_overview / asset_map_view.
- Non-regression guarantee: Clean stores take the fast path unchanged; the per-file fallback only triggers when the whole-dataset read raises.

## Flatten pre-flight swap gate must consider dataset size (2026-06-07)

- Rule: The flatten pre-flight swap-residue gate aborts only when `swap_used > flatten_preflight_max_swap_gb` AND there is insufficient real RAM headroom (`avail < need`). A standalone absolute swap check must not block flatten on a host that has plenty of free RAM for the job.
- Why: After processing a huge dataset (EACOP, 9M cells), macOS left ~6.7 GB of stale swap. A subsequent tiny run (Zanzibar demo, tbl_stacked = 1.9 MB) then hit `[flatten] PRE-FLIGHT ABORT: swap_used 6.7 GB > 5.0 GB` even though avail was 45.9 GB and the job needed ~8.6 GB. Flatten never produced tbl_flat → Tiles skipped ("tbl_flat.parquet is missing") → both the Results map and the unified Overview/Segmentation map panes were empty, and analysis failed ("Presentation table missing"). The vm_pct/headroom gate had already been made dataset-aware earlier; the swap gate had not.
- How to apply: When a host shows high swap but maps/flatten fail on a small project, it's stale swap residue, not a real shortage. The gate now self-clears when avail RAM covers the need; otherwise raise `flatten_preflight_max_swap_gb` in config.ini or restart to drain swap. Re-run Flatten→Tiles (Advanced mode, Flatten onward — do NOT re-check Prep, which wipes tbl_stacked) to rebuild tbl_flat and the tiles.

## Lines/analysis-only run wiped Maps tiles (2026-06-28)

- Rule: Delete `output/mbtiles` at run start ONLY when a tile-feeding stage (Data or Classification) is reprocessed without re-running Tiles — gate the cleanup on `(plan.run_data or plan.run_classification) and not plan.run_tiles`, never on `not plan.run_tiles` alone.
- Why: The pre-run "stale tiles" cleanup in `processing_pipeline_run.py` wiped all mbtiles whenever Tiles was unchecked. Running only Lines (8) + Analysis (9) — which write tbl_segments*/tbl_analysis_* and never touch tbl_flat/tbl_seg_mv/tbl_segmentation — also triggered it, so an operator "catching up" on lines/areas destroyed every tile. The Maps **Overview** lists its selectable geocode layers from the mbtiles filenames (`combined_map.mbtiles_catalog`) and the **Segmentation** map needs the seg mbtiles, so both panes went empty with no default/selectable geocodes.
- How to apply: When editing the tile cleanup, keep it gated on a tile-feeding stage actually running. Keep the Tiles "will be deleted" UI warning (`_sync_tiles_warning`) gated the same way via `feeds_tiles`, and re-run it on the data/classification checkbox signals (not just the Tiles toggle).
- Non-regression guarantee: A Data/Classification run with Tiles left unchecked still wipes the now-stale tiles exactly as before.
- Non-regression guarantee: On genuinely constrained hosts (avail < need) with high swap, flatten still aborts exactly as before — the protection is unchanged for the case it was designed for.

## Unified Maps window: one helper exe replaces two viewers + lazy-tab zoom fix (2026-06-08)

- Rule: The "Maps" window (`combined_map.py`) is the single map app — Overview (results) + Segmentation + Assets tabs, Overview default. It replaces the two standalone viewers `map_overview.py` and `asset_map_view.py`, which are no longer built. In `devtools/build_all.py` the helper list ships `combined_map` (not the two old viewers), and `combined_map` is in `force_webview`; the two `.py` files stay on disk as reference only. When fitting bounds on a lazily-shown tab, call `map.invalidateSize()` immediately before `fitBounds`.
- Why: (1) Compiled-size: each helper is its own ~1–2 GB GIS-heavy PyInstaller onefile; two map exes → one is a real footprint cut (operator's stated goal). `combined_map` was also missing from the build list entirely, so a frozen build's Maps button would have launched nothing. `segmentation.py` keeps sklearn/libpysal/geopandas lazily imported, so following `import segmentation` does not drag clustering libs into the map exe. (2) Zoom: a hidden tab's Leaflet container reports a stale/zero size; the async data chain (`seg_levels→…→fitBounds`) can resolve before `showTab`'s 60 ms `invalidateSize()` timer fires, so `fitBounds` computes the wrong zoom and the map never frames the default level. Operator: "Segmentation map does not zoom to the default choice."
- How to apply: Add new map tabs/exes to the `helpers` list AND `force_webview` in build_all.py; never assume a webview helper is auto-detected. For any fit on a tab that starts hidden, `invalidateSize()` then `fitBounds` (done at the seg-raster, seg-vector, and asset fit points). Removed dead handlers `open_maps_overview`/`open_asset_layers_viewer` from mesa.py.
- Non-regression guarantee: Running from source is unaffected (helpers resolve to `.py`); the two old viewer modules are retained, just unbuilt. The `invalidateSize` add is defensive — it cannot mis-fit a correctly-sized map.

## PySide6 bundling in standalone helpers (2026-06-08)

- Rule: In `devtools/build_all.py`, `helper_collects_for()` now adds `COLLECT_PYSIDE6` only when the helper actually uses Qt (`uses_qt`: import scan for `PySide6`/`PyQt5`/`PyQt6` plus an explicit `force_qt` set), mirroring the existing `uses_gis`/`uses_webview` pattern. Previously PySide6 was collected unconditionally for every helper.
- Why: PySide6 (Qt) costs ~230 MB per frozen onefile, measured: a full build gave `analysis_setup.exe` 416.5 MB (GIS+webview+Qt) vs `combined_map.exe` 184.8 MB (GIS+webview, no Qt) — the ~231 MB delta is Qt. Of the 4 standalone onefile helpers, only `analysis_setup` renders a Qt UI (top-level `from PySide6.QtWidgets import ...`, analysis_setup.py:48). `combined_map` and `line_manage` are webview-based (pywebview → WebView2, no Qt) and `tiles_create_raster` is a pure geopandas/shapely/PIL/sqlite tile generator with no UI — all three were carrying a full unused Qt copy. Onefile exes cannot share DLLs, so each duplicate is paid in full; gating Qt cut ~690 MB total across the three. This is the low-risk slice of the larger GIS+Qt duplication across mesa.exe/combined_map.exe/tiles_create_raster.exe (the bigger lever — onedir DLL sharing — was deferred past the stabilization phase).
- How to apply: New Qt-based standalone helpers must either import PySide6 at top level (auto-detected) or be added to `force_qt`. If a webview/compute helper starts failing at frozen startup with a Qt import error, that means it gained a lazy Qt dependency — add it to `force_qt` rather than reverting the gate. Verify a build of `tiles_create_raster`/`combined_map`/`line_manage` still launches before shipping.
- Non-regression guarantee: `analysis_setup` (the only Qt helper) is in `force_qt`, so its bundle is unchanged; `MESA_HELPERS_FULL_DEPS=1` still forces PySide6 for all helpers via the `HELPERS_FULL_DEPS` branch.

## Build timing + persistent build history (2026-06-08)

- Rule: `devtools/build_all.py` now logs total wall-clock build time at the end of a run and appends one record per build to `D:/dist/build_history.log` (timestamp, scope flags, total, per-task durations). The history file lives at `DIST_FOLDER_ROOT` (D:/dist), one level above `FINAL_DIST` (D:/dist/mesa), specifically because that parent is wiped by neither a main build (`shutil.rmtree(FINAL_DIST)`) nor `MESA_BUILD_CLEAN` (`shutil.rmtree(BUILD_FOLDER_ROOT)`), so durations accumulate across runs.
- Why: There was no record of how long a build took, so "how long did the last build take?" was unanswerable. Baseline from the first full run: ~9m49s total (4 workers, 5 tasks: 4 helpers + main). Wall-clock exceeds the slowest single task because there are 5 tasks on 4 workers (main waits for a slot) plus the post-build onedir flatten + resource copy. `mesa.exe` itself is lean (~34 MB; GIS lazy-loaded from `_internal`).
- How to apply: To check past build times, read `D:/dist/build_history.log`. The history write is best-effort (wrapped in try/except) so a logging failure can never fail the build. Per-task timings are collected thread-safely via `record_timing()` since helpers build in parallel.

## MESA version is config-driven; build number is auto-stamped (2026-06-08)

- Rule: The user-facing main version is the single key `mesa_version` in `config.ini` (now 5.2), read by `mesa.py` (`config['DEFAULT'].get('mesa_version', 'MESA 5')`) and the helpers' `_mesa_version_label()`. There is no hardcoded version string anywhere else — bumping the version is a one-line config edit. The build number is NOT in config: `write_build_metadata()` auto-stamps an Oslo-time `YYYY-MM-DD HH:MM` into `build_info.json` at build time, shown to users appended after the version (`f"{version_text} Build {packaged_build_timestamp}"`, mesa.py).
- Why: Operator distinction — "build number can live in config, but the main version number is the one shown to users." In practice the main version is the only thing edited by hand; the build stamp follows automatically each compile.
- How to apply: To change the displayed version, edit `mesa_version` in `config.ini` only; do not hunt for hardcoded copies (there are none) and do not touch `build_info.json` (regenerated every build).

## Sensitivity generalisation: multivariate segmentation as a separate v2 feature (2026-06-10)

- Rule: The new multivariate "sensitivity generalisation" capability is **additive and lives in its own `tbl_seg_mv*` namespace** — it does not touch the shipped `tbl_segmentation*` feature (`code/segmentation.py`, the Segment pipeline stage, the Maps Segmentation tab, the report's "Segmentation" section). Two new standalone helpers: `code/segmentation_run.py` (heavy compute) and `code/segmentation_setup.py` (light Qt config UI). Both are subprocess-launched, NOT in `INPROCESS_HELPERS`, so the clustering stack (scikit-learn/scipy/libpysal/spopt/hdbscan) bundles into `segmentation_run.exe` only and never bloats `mesa.exe`.
- Why: A pasted greenfield spec asked to "add" segmentation and "productionise the prototype in code/devtools/test_segmentation.py" — but segmentation already shipped, the prototype was already promoted into `code/segmentation.py`, and the spec's proposed `tbl_segmentation` schema (one row per polygon×method×n_clusters×run_id) would have **broken** the Maps tab + report that read today's slim `tbl_segmentation/<layer>.parquet`. Operator chose a separate v2 rather than evolving the shipped one. Two spec assumptions were wrong about the repo and were corrected: (1) "Ollama already in the stack" — it isn't; only OpenAI is, so AI labels call Ollama first then fall back to the existing OpenAI key resolution, default OFF; (2) SKATER was a documented non-goal at scale (basic_mosaic ≈ 11k–9M polygons) — so `fit_spatial` guards on `segmv_skater_max_polys` (default 50k) and routes to KMeans + post-hoc Queen-contiguity merge above it, logging which path ran. Also discovered: sklearn/libpysal/spopt/hdbscan were entirely MISSING from `.venv`, which means the shipped `clusters` segmentation mode also silently degrades to a no-op here until they're installed.
- How to apply: When a brief says "add"/"productionise" something segmentation-shaped, first check `devtools/docs/SEGMENTATION_INTEGRATION_PLAN.md` §7 and `code/segmentation.py` — most of it exists. Memory discipline holds: `segmentation_run._read*` reads `tbl_stacked` partition-by-partition with a pyarrow `name_gis_geocodegroup` filter, never whole. New table names must avoid the `tbl_segmentation*` prefix. New config keys use the `segmv_` prefix (distinct from shipped `segment_*`). In `build_all.py`, `segmentation_run` auto-detects its lazy heavy imports but `segmentation_setup` reaches pandas/pyarrow/GIS only indirectly (via `import segmentation`), so its data stack is force-bundled while sklearn is deliberately kept out of it.
- Non-regression guarantee: Everything defaults OFF; with no `tbl_seg_mv*` tables present, `generate_report(include_segmentation_mv=...)` skips cleanly and the report is byte-identical. The shipped segmentation stage/tab/section and their tables are untouched. Reproducibility: a fixed `run_id` + fixed seeds reproduce identical cluster assignments (verified: same MD5 of `cluster_id` across re-runs on QDGC_L6).

## Stylesheet import dragged GIS into helpers (2026-06-11)

- Rule: Keep the shared Qt look-and-feel in the GIS-free `code/ui_style.py`; never import `apply_shared_stylesheet` from `asset_manage`. Supersedes the 2026-04-12 note ("Shared styling is now applied through `asset_manage.apply_shared_stylesheet()`") — the function moved; `asset_manage` now re-exports it from `ui_style`.
- Why: `asset_manage.py` imports `fiona`/`geopandas`/`shapely` at module top. Nine modules imported `apply_shared_stylesheet` *from* `asset_manage` just to set a QSS string, so every helper that wanted the look-and-feel transitively bundled the whole ~250 MB GIS stack. The Classification config UI (`segmentation_setup`) packaged at 425 MB for this reason — and excluding only its (lazy) clustering stack saved 0 MB, because GIS, not sklearn/scipy, was the bulk and GIS entered solely via the stylesheet import. Extracting `ASSET_STYLESHEET` + `_generate_indicator_stylesheet` + `apply_shared_stylesheet` into `ui_style.py` (PySide6 + stdlib only) removed every module-level path to GIS in `segmentation_setup`. Verified at runtime: everything its config UI calls (`segmentation.list_geocode_layers`, `segmentation_run.detect_pressure_columns`, `params_from_config`) reads parquet via pandas/pyarrow only, never geopandas — the GIS + clustering work runs solely in the spawned `segmentation_run.exe`. So `helper_exclude_modules["segmentation_setup"]` in `devtools/build_all.py` now drops geopandas/fiona/shapely/pyproj/pyogrio + sklearn/scipy/libpysal/spopt/hdbscan, and the GIS *force-collect* for `segmentation_setup` was removed (gated to `segmentation_run` only) so the collect+exclude no longer contradict. The exclude is still required: PyInstaller's static graph discovers the lazy imports nested inside `segmentation_run.py`'s functions and would bundle them otherwise.
- How to apply: When a light helper needs only the shared styling, import from `ui_style`. Before importing anything from `asset_manage` into a config-only helper, check whether it drags the GIS stack — prefer the lightweight shared module. After such a change, confirm with `import <helper>` that `sys.modules` has no GIS/compute libs AND that the helper's runtime-called functions don't lazy-import them, before adding those libs to `--exclude-module`. Never pair `--collect-*` and `--exclude-module` for the same lib on the same helper.
- Non-regression guarantee: `ui_style.apply_shared_stylesheet` is the same function moved verbatim (5844-char stylesheet, byte-identical QSS); `asset_manage` re-exports `ASSET_STYLESHEET`/`_generate_indicator_stylesheet`/`apply_shared_stylesheet` from `ui_style`, so any remaining `from asset_manage import apply_shared_stylesheet` still resolves. The other eight importers were redirected to `ui_style`. Only `segmentation_setup`'s exclude set changed in the build; other helpers' collect flags are untouched. The actual MB reduction is pending a rebuild+launch test of `segmentation_setup`.

## `--exclude-module scipy` + `--collect-all scipy` = half-broken scipy (2026-06-11)

- Rule: Never apply both `--exclude-module X` and `--collect-all X` to the same PyInstaller build. If a helper bundles the sklearn stack (`COLLECT_SKLEARN`, which `--collect-all scipy`), strip `scipy` from `HELPER_EXCLUDES` for that helper. `build_helper` in `devtools/build_all.py` now does this via `_helper_needs_scipy()` + `_strip_exclude_module()`.
- Why: `scipy` is in the default `HELPER_EXCLUDES` (dead weight in the GIS/UI helpers). `segmentation_run` also gets `COLLECT_SKLEARN` → `--collect-all scipy`. With both flags, `--collect-all` copies scipy's `.py` files (so `scipy/__init__.py` is physically in the bundle) but `--exclude-module scipy` prunes the package from the import graph, dropping its compiled C-extensions (`scipy/_lib/_ccallback_c.pyd`). Result: a scipy that imports far enough to run `scipy/__init__.py` then raises `ImportError: cannot import name '_ccallback_c'` → `The scipy install you are using seems to be broken`. Surfaced the first time `segmentation_run.exe` actually ran clustering (`fit_attribute` → `sklearn.cluster.KMeans` → `scipy.sparse`); it was latent before because sklearn/scipy were missing from `.venv` (see the 2026-06-10 entry) so the clustering path never executed.
- How to apply: When adding a helper that needs a compiled scientific lib already in `HELPER_EXCLUDES` (scipy, and watch for numpy/numba/etc.), add it to `_helper_needs_scipy` (or a sibling predicate) so the exclude is removed for that helper only. Verify with the per-helper flag dump (count `--exclude-module scipy` pairs = 0 and `--collect-all scipy` present for the helper that needs it; still excluded for the ones that don't). A bundled package whose `__init__.py` runs but whose `_*.pyd` extension is "cannot import name" almost always means collect+exclude fighting over the same module.
- Non-regression guarantee: The strip is gated to helpers matching `_helper_needs_scipy` (`segmentation_run`, or any whose source imports sklearn/libpysal/spopt/scipy). `segmentation_setup`, `combined_map`, and the GIS/UI helpers keep `scipy` excluded (verified). Only segmentation_run's flag set changes; it must be rebuilt to pick up a working scipy.

## Classification reworked to (importance, susceptibility) histogram clustering (2026-06-11)

- Rule: The Classification engine (`code/segmentation_run.py`) clusters cells by the *shape* of their joint (importance, susceptibility) histogram via a BIC-selected Gaussian Mixture, not by sensitivity codes. The Segment sub-stage (`segmentation.py`) is signatures-only (its `clusters` mode + libpysal/spopt/hdbscan/Ward/SKATER/KMeans code was removed). Signatures are kept as the deterministic reference the clustering is validated against (ARI/NMI).
- Why: the A–E sensitivity code is the product importance×susceptibility, so (imp 5, sus 1) and (imp 1, sus 5) are indistinguishable to any code-based clustering. Histogram clustering separates them (verified from source: two synthetic cells with identical products land in different clusters). Per-asset intersection area is NOT persisted in `tbl_stacked` (only the cell `area_m2`, constant per code; the intersect geometry is discarded — [processing_internal.py](code/processing_internal.py) sjoin), so the spec's per-asset area weighting + area-based coverage index are not buildable from existing data. Operator chose **count-based histograms + cell-area-weighted aggregation**: within a cell each overlap weighs equally; cross-cell comparability (QDGC vs basic_mosaic) is restored by area-weighting the per-type fingerprint/means; coverage index = stack depth (overlap count) as the intensity proxy. importance/susceptibility are materialised per `tbl_stacked` row (asset-group level), or backfill from `tbl_asset_group` via `ref_asset_group`.
- How to apply: bins come from `[VALID_VALUES] valid_input` (fallback 1–5). New config keys `segmv_k_range`/`segmv_transform`/`segmv_coverage_weight`; removed `segmv_n_clusters`/`segmv_method`/`segmv_features`/`segmv_skater_max_polys`. Outputs `tbl_seg_mv` (cluster_id, cluster_label, p_max, entropy, coverage_index, top_bins) + `tbl_seg_mv_profile` (25-bin fingerprint + area-weighted means). When the engine's output schema changes again, `_write_parquet_coexist` now REPLACES the file if column sets differ (prior runs from an older engine are obsolete) rather than producing a half-NaN union.
- Non-regression guarantee: a fixed `seed=42` + same `run_id` reproduce byte-identical assignments (verified: identical MD5 across two runs). GMM is deterministic with `n_init=5, random_state=42`. Signatures, the shipped `tbl_segmentation*` tables, and the report's signatures section are untouched.

## segmv_* config keys were written under [VALID_VALUES], invisible to cfg["DEFAULT"] (2026-06-11)

- Rule: `segmentation_setup._update_config` must insert NEW keys inside the `[DEFAULT]` section, not append at EOF. `params_from_config` reads `cfg["DEFAULT"].get(...)`, and configparser does NOT expose keys from other sections there.
- Why: the local `_update_config` appended unknown keys at end-of-file, which fell under the LAST section header (`[VALID_VALUES]`). So every saved `segmv_*` setting landed in `[VALID_VALUES]`, and `cfg["DEFAULT"].get("segmv_…")` returned `None` — the shipped Classification UI's saved settings were silently ignored and defaults always used (verified: `cfg['DEFAULT'].get('segmv_geocode_layer')` → None while `cfg['VALID_VALUES']` had it). The fix walks to the end of the `[DEFAULT]` block and inserts there; the repo `config.ini` keys were relocated from `[VALID_VALUES]` to `[DEFAULT]`.
- How to apply: any comment-preserving INI writer that "appends if not found" must target the intended section explicitly — appending at EOF is only correct when the target section is last. When a config value seems ignored, check which section the key physically sits in vs which section the reader queries.

## Mirror-ghost tiles: the XYZ "fallback" against a TMS mbtiles paints a vertical mirror (2026-06-11)

- Rule: When serving mbtiles to Leaflet (`tms:false`), pick the row by the file's declared `scheme` and do ONE lookup. Never "try TMS row, then fall back to the raw Y row" — for a TMS-stored db the raw-Y lookup hits the *vertical mirror* of a real row and renders a flipped ghost copy of the data on top of the correct rendering.
- Why: MESA's `tiles_create_raster.writer_process` always stores TMS (`tms_y = 2^z-1-y`, metadata `scheme=tms`). The `combined_map.py` `/tiles/` handler queried `tile_row = 2^z-1-y` (correct) and, on a miss, retried `tile_row = y`. A raw-Y query hits iff `y` ∈ stored TMS rows, i.e. iff there is data at XYZ row `2^z-1-y` — exactly the requested tile's vertical mirror. So real data drew via query A and an upside-down ghost drew via query B wherever the dataset's mirror overlapped empty rows. Reported as "speiling av data" in the Overview and Segmentation tabs (both raster-tile paths through this handler); Classification was unaffected because it renders vector GeoJSON, never `/tiles/`. The same retry-the-raw-row pattern lived in two sibling handlers — `map_overview.py` (the superseded standalone viewer) and `analysis_setup.py` (the Analysis window) — and all three were fixed in the same change so no revived window reintroduces the ghost.
- How to apply: any mbtiles→Leaflet shim must read `metadata.scheme` (default `tms`) and map XYZ→storage once: `tile_row = y if scheme=='xyz' else 2^z-1-y`. If you genuinely need to support both schemes for unknown third-party files, detect the scheme from metadata or a one-time probe — do NOT blind-fallback to the opposite row, which silently mirrors instead of failing.
- Non-regression guarantee: MESA's own tiles declare `scheme=tms`, so the new single-lookup path is byte-identical to the old query-A result for every real tile; only the spurious query-B ghosts disappear. XYZ-declared files are now served correctly instead of mirrored.

## Sample-data generator: organic + scattered, not templates rotated round the centre (2026-06-11)

- Rule: `devtools/make_sample_packages.py` must generate each asset patch as a UNIQUE procedural outline and scatter features across the whole AOI. Do not reuse a few OSM templates rotated/scaled (looks copy-pasted), and do not place every feature near the centre or build linear features by rotating a strip about the AOI centre.
- Why: the first version placed all blobs within ±7 km of centre and built rivers/strips originating at centre then `shapely.affinity.rotate(..., origin=centre)` — producing a thick central blob with radial spokes (a "star") and no outliers, from a handful of templates that read as copies. Operator rejected it: wanted creativity, randomness, and satellites. Rewrite: `organic_blob` builds the boundary radius as `1 + Σ harmonic sines` (random amplitude/phase/vertex-count + anisotropy + free rotation), so every patch differs; `organic_line` meanders along its OWN random heading (never rotated about the centre). Placement uses theme-level shared *hotspots* at mid-radius for distributed overlap plus per-group *satellites* drawn from an outer annulus (`SAT_RING`). Verified on mount_kenya: 82 objects, median 9.4 km from centre, only 10% within 4 km, 65% beyond 8 km, reaching the 13 km rim; 82/82 unique areas.
- How to apply: keep it deterministic via a fixed `SEED` + per-(theme,group) `random.Random`, NOT `Math.random`/`Date`-style sources. Overlap depth (what the Classification histogram needs) comes from groups sharing hotspots, not from piling at the centre — tune `N_HOTSPOTS`/`HOTSPOT_*`/`SAT_RING`, not a central radius. The `.gpkg`/`.xlsx` outputs are gitignored (`*.gpkg`, `*.xlsx`); only the generator, per-theme `README.md`, and `sample_data/_preview.png` are tracked, so the data is reproduced by re-running the script. `osm_shape_templates.json` + `fetch_osm_templates.py` are now unused by this generator (kept, not imported).

## Segment config offered retired modes; "# objects vs # groups" per cell (2026-06-11)

- Rule: After retiring a stage mode, prune its config + UI controls, not just the engine. The Process dialog's "Segment mode" combo (Signatures / Clustering / Both) plus the "Zones (k)" spinner kept offering algorithmic clustering after `segment_layer` went signatures-only — so selecting "Both" wrote only signatures and only one mode showed in Maps. Fixed: removed the combo + spinner ([processing_pipeline_run.py], replaced with a static note), dropped `segment_n_clusters`/`segment_spatial_method` from `config.ini` (code reads them with safe defaults), and consumers now pass `segment_mode="signatures"`, `segment_n_clusters=0`. The `ProcessPlan` fields stay for signature stability. Clustering now lives only in the Classification tool (`segmv_*`).
- Why (data model): the Overview "# asset groups" vs "# asset objects" layers are `asset_groups_total` = `nunique(ref_asset_group)` per cell vs `assets_overlap_total` = count of overlapping object rows (`value_counts` of `code`) — so `# objects ≥ # groups`, equal **only** when each group covers the cell with a single object. This is NOT a basic_mosaic property; it depends on intra-group object overlap. The new sample data deliberately self-overlaps within a group, so objects > groups there.
- How to apply: when a "mode"/"method" is retired, grep the *setup* UIs (`*_setup.py`, `processing_pipeline_run.py`) and `config.ini` for its controls/keys, not just the worker. When wiring an A–E "equal counts?" question, check `nunique` vs row-count semantics in [processing_internal.py](code/processing_internal.py) `_flatten`/`tbl_flat` build.

## Hardcoded wiki anchors break when headings are renamed (2026-06-11)

- Rule: `_InfoCircleLabel`/status-row wiki links hardcode GitHub heading anchors, which silently rot when a wiki heading changes. The Status tab linked `User-interface#prepare-data` / `#configure-analysis` / `#run-processing`, but the headings had become "Prepare data (step 1)" / "Configure (step 2)" / "Process (step 3)" → real slugs `prepare-data-step-1` / `configure-step-2` / `process-step-3`. GitHub silently scrolls to page top on a bad anchor, so it looks "fine."
- Why: GitHub slug = heading lowercased, punctuation/parentheses dropped, spaces→hyphens, backticks stripped. "Process (step 3)" → `process-step-3`. Any "(step N)"/parenthetical in a heading makes a fragile anchor. Two further links in the **superseded** `map_overview.py` point at `Indexes#importance-index-index_importance` / `#sensitivity-index-index_sensitivity`, but those indices were **removed in 5.2** — dead links to a deleted feature, not just a moved anchor.
- How to apply: validate anchors against the wiki rather than eyeballing — extract `^#{1,6}` headings from each `mesa.wiki/<Page>.md`, compute the slug, and assert every code anchor is in the set (a ~20-line script does it). Re-run after any wiki heading edit. New info-icons added to the four Workflows step cards link to the matching `User-interface#*-step-N` anchors (validated). When adding a `_InfoCircleLabel`, prefer linking a stable page over a parenthetical sub-heading. The info-icon widget is now shared as `ui_style.InfoCircleLabel` (used by `segmentation_setup`; `mesa._InfoCircleLabel` is the same painted-circle, kept to avoid churn).

## Removed the two superseded map viewers; vulture must scan the whole tree (2026-06-11)

- Rule: `code/map_overview.py` and `code/asset_map_view.py` are GONE — they were superseded by `combined_map.py` (unified Maps window) and `asset_styling.py` (the promoted AI-styling helper), were never built (not in `build_all.py` helpers), and had zero real imports (only comment/docstring mentions). ~5,200 lines removed. Don't resurrect them; extend `combined_map.py` / `asset_styling.py` instead.
- Why: a reference-graph pass (for each `code/*.py` stem, grep the tree for real `import`/`from`/launch-string refs, excluding self) found both modules referenced only inside comments. Confirmed by `grep -E '^\s*(import|from)\s+(map_overview|asset_map_view)'` → none. Also stripped 5 genuinely-unused imports (mesa.py `QPalette`/`QSize`, geocode_manage.py `Union`/`linemerge`, processing_internal.py `_traceback`).
- How to apply: run `vulture code/ mesa.py --min-confidence 90` over the WHOLE tree at once — vulture matches used names across all scanned paths, so scanning files in isolation invents false positives (e.g. `locale`/`PILImage` flagged alone but used elsewhere). Always re-verify a flagged import with a whole-tree grep before deleting. Vulture does NOT flag dead functions in pywebview `Api` classes (called from JS) or Qt overrides (`paintEvent`/`eventFilter`) — those need manual JS/signal cross-referencing, so a clean 90% report ≠ "no dead functions". A flagged unused *parameter* of a public entry point (e.g. `report_generate.launch_gui(theme=...)`) is an API signature, not dead code — keep it.

## Classification map: dissolve doesn't scale, rasterise like seg_clusters (2026-06-21)

- Rule: For big geocode layers, the Classification (segmv) map must render as a raster MBTiles, not dissolved vectors. The Tiles stage now builds `<slug>_segmv_<run_id>.mbtiles` (newest run per group) from `tbl_seg_mv`, and `combined_map.segmv_layer` returns a `raster` ref for layers over `SEGMV_MAX_FEATURES` (250k) when that file exists, else `too_large` pointing at the Tiles stage. Layers under the cap keep the per-cell vector path (Certainty/p_max colouring + click-identify) unchanged.
- Why: the "too many polygons" message on basic_mosaic (9M cells) was the per-cell feature count, NOT a clustering failure — clustering correctly produced 15 types. The intuitive fix (dissolve cells per class to 15 multipolygons) does NOT work: clustering yields salt-and-pepper patches scattered across the AOI, so the dissolved boundary is dominated by perimeter, not area. Measured on H3_R9 (1M cells): dissolve→15 parts but 858k vertices / 36 MB GeoJSON, and `simplify` bottoms out at ~170k verts / 7 MB even at 1.1 km tolerance. basic_mosaic (9M, finer grid) would be 100+ MB and minutes per map-open. Raster is O(pixels), independent of cell count and fragmentation, and matches how MESA already shows big layers (seg_signatures/seg_clusters).
- How to apply: a new categorical tile layer only needs a `colors_by_mode[<mode>]` entry (per-feature RGBA) — the worker render branch is now `elif mode in _G_COLORS_BY_MODE` (was `mode.startswith("seg_")`), so any mode key flows through. Name per-run mbtiles so each classification run is independently viewable; the Tiles stage rasterises only the newest run per group. `slugify` (tiles) and `_safe_name` (combined_map) must agree on the layer slug for the filename to round-trip — they do for current group names. The raster view has no per-cell identify (inherent at that scale); keep the vector path for layers under the cap. Certainty (p_max) parity is preserved by baking a *second* raster `<slug>_segmv_<run>_cert.mbtiles` (ramp via `cert_rgba`, which MUST mirror `combined_map._certainty_colour`/`_CERT_STOPS`); the map's "Colour by" toggle swaps tile layers (`applyClassRaster`) just as it restyles vectors. So any per-cell *continuous* field can get parity with one extra baked raster — but each doubles tile build time + storage, so add them deliberately.
- Non-regression guarantee: layers ≤ 250k cells are untouched (vector per-cell path); the change is additive (one extra mode in the Tiles stage + a raster branch in segmv_layer), so existing seg/index/sensitivity tiles and small-layer Classification rendering behave exactly as before.

## p_max saturates near 1.0; Certainty raster needs the full grid + a contrast stretch (2026-06-21)

- Rule: The Classification "Certainty (p_max)" view must (a) be rendered from the FULL geocode grid (`tbl_geocode_object`), not `tbl_flat`, and (b) contrast-stretch the ramp over `[_CERT_LO, 1.0]` (currently 0.95). No-data cells (no cluster) are painted grey `#cccccc`; the legend states the stretched range so it reads as "marginal differences near full confidence", not a 0..1 scale.
- Why: a diagonal-covariance GMM over 26 Hellinger dims is wildly overconfident — its posterior is a product over 26 dims, so p_max saturates: for basic_mosaic median p_max=1.0, 97% ≥0.999, 10.8% exactly 1.0; `entropy` (also stored) confirms it (median 0). An un-stretched ramp paints the whole map one dark green. Separately, the "white holes" the operator saw on the Certainty map were no-data cells: of 661,463 no-cluster cells, **638,777 are absent from `tbl_flat`** (cells with zero asset overlap never enter tbl_flat), so a tile renderer driven by tbl_flat geometry simply never draws them — they show the basemap through. Greying them requires rendering tbl_geocode_object geometry instead.
- How to apply: the segmv rasters are built in a DEDICATED pool in `tiles_create_raster.main()` (after the shared tbl_flat pool is freed) using `tbl_geocode_object` geometry for the group; cluster colours / p_max come from `tbl_seg_mv` keyed by `code`. Keep `_CERT_LO` identical in `tiles_create_raster` and `combined_map._certainty_colour` (raster vs vector parity) — they're two copies on purpose (importing combined_map into the tiles helper would drag in webview). If you ever want a genuinely informative per-cell uncertainty, p_max/entropy won't give it here; you'd need posterior calibration (e.g. temperature scaling) or full-covariance GMM, not a different stored column.
- Non-regression guarantee: only the segmv (Classification) rasters changed source/colour; sensitivity/index/totals/seg_* tiles still render from tbl_flat exactly as before. Layers ≤ `SEGMV_MAX_FEATURES` (250k) still use the per-cell vector path in the map.

## assetstotal ramp skew — one-colour Overview map (2026-06-24)

- Rule: The `assetstotal` raster ramp top (`vmax`) must be the **99th percentile** of `assets_overlap_total`, not the raw max, paired with a **log1p** scale. Use the shared `tiles_create_raster.assetstotal_vmax()` helper in BOTH the production `main()` minmax pass and the legacy `run_one_layer()` so render + legend metadata agree.
- Why: `assets_overlap_total` is extreme right-skewed — on basic_mosaic p50=5, p95=8, p99=48, but max=460,829 (≈9,600× p99, one cell). With `vmax=np.nanmax`, ~99% of cells (values 1–20) squash into the palest sliver of the ramp → the operator sees "one value". log1p alone is not enough (log1p(48)/log1p(460829)≈0.30, so the bulk still lives in the bottom third). p99 cap + log1p spreads the bulk across the full pale→dark range; denser cells clamp to darkest. The calculation was never wrong — purely a ramp/normalisation issue.
- How to apply: when a totals/count raster looks flat, check the percentile spread before suspecting the data (`s.quantile([.5,.95,.99,1.0])`). The production tile path is `main()` (its inner `_run_layer`), NOT `run_one_layer()` (dead) — fix the `group_minmax` computation there. Legend stops + `mesa_value_max` mbtiles metadata derive from the same `vmax`, so capping vmax fixes the legend too. The log1p scale + legend-metadata infrastructure (mesa_scale/value_min/value_max/legend keys, read by `combined_map._mbtiles_meta`) came from an out-of-scope parallel session but genuinely fit and were merged.
- Non-regression guarantee: only `assetstotal` changed (p99 + log1p); `groupstotal` stays linear raw-min/max (its range is 1–32, not skewed), and all other layers are untouched.

## Intersect per-worker memory — parent-side asset pre-filter (2026-06-24)

- Rule: The intersect/tbl_stacked stage must ship each worker only its chunk's asset SUBSET (parent-side `asset_data.iloc[sindex.intersection(chunk.total_bounds)]`), not broadcast the full asset layer to every worker. Size workers from `intersect_prefilter_worker_gb` (bounded per-chunk footprint), NOT the full-data estimate.
- Why: workers held the entire asset_df (~5.76 GB measured on basic_mosaic — ~96% of per-worker RSS; the per-chunk sjoin output is only ~0.11 GB). That made intersect memory-bound: the old `data_gb × stage2_worker_overhead_multiplier` estimate (~8 GB/worker) capped the pool to 3 workers on a 64 GB box, so 9.6 h of mostly volume÷3. The worker ALREADY filtered assets per chunk via `_POOL_ASSETS.sindex.intersection(bbox)` — only the memory was wasteful. Relocating that exact query to the parent and shipping the subset cuts per-worker RAM ~21x (max subset 164k vs 3.5M assets), making intersect CPU-bound (→ ~12-16 workers).
- How to apply: correctness is preserved exactly — same sindex bbox query, just relocated; boundary-spanning assets are included in every chunk their bbox touches, and each geocode lives in exactly one chunk, so every geocode×asset pair is computed once (proven: byte-identical output across real chunks incl. a dense 323k-row one). Platform-neutral (no fork/COW — works on Windows spawn). `stage2_worker_overhead_multiplier` is now INERT for intersect (the pre-filter bypasses the full-data estimate). New candidate bottleneck is parent task-feed (sindex+slice+pickle per chunk, ~tens of ms vs ~36 s/chunk worker time → unlikely to bind); if it does, pre-package subsets to disk (toggle), since disk is cheap (~1-1.5 GB of subset files). Correctness-proven; full-pipeline perf validation pending.
- Non-regression guarantee: a 2-tuple task (no subset) still falls back to the broadcast global, so the change is behavior-identical if the parent pre-filter is bypassed.

## Intersect pre-filter — first full-run validation (2026-06-25)

- Rule: When shipping per-chunk asset subsets to intersect workers, skip the REDUNDANT top-level sindex query. The parent already filters `pool_assets` to the chunk's bbox, so the worker's first `pool_assets.sindex.intersection(geocode_gdf.total_bounds)` rebuilds an index only to return the whole subset — pure overhead. Use the subset directly at the top level; build a sindex only for the recursive geocode/asset sub-splits that actually narrow the bbox.
- Why: the first full-scale validation (basic_mosaic, Python 3.14, 10 workers) measured per-worker throughput ~36k rows/min vs ~53k in the old 3-worker broadcast run — ~30% lower per worker. Root cause is structural: the OLD path built one big `_POOL_ASSETS.sindex` per worker PROCESS and reused it across all ~199 chunks that worker handled; the pre-filter ships raw subsets, so each worker now rebuilds a sindex PER CHUNK, and the first query of each chunk is redundant (see Rule). Net wall-clock still ~2.3x faster (10 workers × lower per-worker rate), projecting ~4–4.5 h vs the 9.6 h / 3-worker baseline — a real win, but scaling is sub-linear: partly the self-inflicted sindex rebuild, partly genuine Apple-Silicon unified-memory bandwidth contention at 10 concurrent sjoin workers.
- How to apply: when iterating the pre-filter, fix the redundant top-level query first (cheapest win toward the ~3x ideal). Also observed: with the pre-filter + bounded estimate (effective 1.5 GB), `max_workers = 12` resolved to **10** — the avail-RAM budget (momentary *available* memory at pool sizing, not total) still undercuts the configured/CPU ceiling even when total-RAM headroom is large. So `max_workers` is a ceiling the avail-budget can lower; to actually hit N workers, available RAM at sizing must be ≥ N × effective_worker_gb / mem_target. Memory stayed safe throughout (predicted peak ~51% of 64 GB, no swap), and the run produced output error-free across all 1992 chunks — confirming the byte-identical equivalence proof holds at full scale, not just the spot-check.
- Non-regression guarantee: the ~2.3x speedup and the memory safety are real regardless of the sindex fix; that fix only improves parallel efficiency further (toward ~3x). The 2-tuple fallback to the broadcast global remains, so disabling the pre-filter restores exact prior behaviour.

## Intersect pre-filter — validation COMPLETE, final numbers (2026-06-25)

- Supersedes the preliminary figures in the entry above (those were measured mid-run during a front-loaded dense band and read pessimistic).
- Rule: The parent-side per-chunk asset pre-filter is validated end-to-end — ship it. Final full-pipeline run on Python 3.14, basic_mosaic, 10 workers (max_workers=12 → 10 via the avail-RAM budget).
- Why / measured: intersect **3.02 h** (23:18→02:19) vs the old 3-worker broadcast run's **9.6 h** = **3.18x faster** — near the 10/3=3.33x ideal. Output is byte-identical at full scale: **1387 parts / 91,083,233 rows**, exactly matching the old run (and tbl_flat = 9,830,778 rows, also exact). Aggregate per-worker throughput is only ~5% below the old run (3.01 vs 3.16 M rows/h/worker) — the ~30% I measured mid-run was a dense-band artifact, so the redundant-sindex-rebuild overhead is MINOR, not the ~30% it appeared. Memory stayed ~52% all run, no swap (the 140 GB failure mode is gone). Zero errors across all 1992 chunks.
- How to apply: the optimization is proven; promote with confidence. The sindex-rebuild tidy (skip the redundant top-level query) is now a nice-to-have, not a priority. Cost skew is real and FRONT-LOADED here (dense chunks early, sparse back-half), so mid-run throughput swings wildly (1.6–55 chunks/min) — judge by the running average, not any single heartbeat.

## 3.14 subprocess launch — segmv/combined_map run on the wrong venv (2026-06-25)

- Rule: `mesa.py` must launch the Classification helper (`segmentation_run`) and the map viewer (`combined_map`) via `sys.executable`, like the processing pipeline does — not a hardcoded `.venv` path.
- Why: in the 3.14 validation run (launched on `.venv314`), intersect/flatten/tiles correctly inherited 3.14 (they spawn via `sys.executable`), but `segmentation_run` and `combined_map` were launched on the hardcoded `.venv` (Python **3.11**), whose pyogrio is ABI-broken (`numpy.core.multiarray failed to import`). segmv then threw a scary multi-frame Traceback at `export_gpkg → gdf.to_file(driver="GPKG") → import pyogrio` — NON-fatal (it recovered, wrote classification_results.gpkg, completed), but misleading. (Earlier I twice misdiagnosed this as a SKATER/hdbscan-extras gap; it is purely the wrong-interpreter launch.)
- How to apply: find the hardcoded `.venv/bin/python` (or equivalent) launch for these two helpers in `mesa.py` and switch to `sys.executable`. Then a 3.14 run is 3.14 end-to-end and the broken-3.11-pyogrio dependency disappears.

## 3.14 launcher — CORRECTION: the venv re-exec, not sys.executable (2026-06-25)

- SUPERSEDES the "segmv/combined_map run on the wrong venv" entry above, which mis-prescribed switching those launches to sys.executable. The real cause is upstream.
- Rule: to run MESA on a non-default venv (e.g. .venv314), set `MESA_SKIP_VENV_RELAUNCH=1` before launching. `mesa.py`'s `_ensure_repo_dev_venv()` (top of mesa.py, called at import) re-execs the process into the hardcoded repo `.venv` at startup unless that env var is set or `sys.prefix` already equals `.venv`.
- Why: launching `mesa.py` with `.venv314/bin/python` is silently defeated — `_ensure_repo_dev_venv` sees `sys.prefix (.venv314) != .venv` and re-execs into `.venv` (Python 3.11). So EVERY "3.14" run this session actually ran on 3.11 (the segmv `.venv/lib/python3.11/...` pyogrio traceback is the tell; that broken-3.11 pyogrio then failed the GeoPackage export, non-fatally). The processing pipeline + segmv + combined_map all spawn via `sys.executable`, which was therefore the 3.11 `.venv`. The pre-filter speedup (3.18x, byte-identical output) is unaffected — it's algorithmic and version-agnostic — but the 3.14 stack was never actually exercised by a full pipeline run.
- How to apply: `run_mesa_314.sh` now exports `MESA_SKIP_VENV_RELAUNCH=1`. A full 3.14 pipeline run is still UNVALIDATED; do one with the fixed launcher to confirm numpy-2 / pandas-3 hold end-to-end. Long-term clean fix: make `.venv` itself the 3.14 env (rebuild) so the re-exec target is 3.14 and no env var is needed.

## Intersect sindex-rebuild optimization (2026-06-25)

- Rule: in `_intersection_worker`, when the parent pre-filtered (3-tuple), call the top-level `join_geocode_assets(geocode_chunk, prefiltered=True)` so it uses `pool_assets` directly instead of a redundant top-level sindex query. Recursive sub-splits keep `prefiltered=False` (they narrow to smaller bboxes and do need the sindex).
- Why: `pool_assets` is already scoped to the chunk bbox by the parent, so the worker's first `pool_assets.sindex.intersection(chunk.total_bounds)` rebuilt an index only to re-select everything. For non-splitting chunks (the common ~420-geocode case) this skips the entire per-chunk sindex build+query.
- How to apply: proven set-identical to the full-broadcast path across 8 real chunks incl. a dense 323,140-row one (row counts + content match exactly). The gain is small (the mid-run "~30% per-worker" was a dense-band measurement artifact; aggregate was ~5%) but free and correct.
- Non-regression guarantee: the 2-tuple fallback (full broadcast) still runs the sindex query; only the prefiltered top-level skips it.

## Python 3.14 — full-pipeline validation (partial, all-green) (2026-06-25)

- Rule: 3.14 is validated for the high-risk stages; run it via `MESA_SKIP_VENV_RELAUNCH=1` (else mesa.py re-execs into the 3.11 `.venv`). Not switching the default to 3.14 yet (operator's call).
- Why / measured: a genuine 3.14 headless run (`.venv314`: numpy 2.5 / pandas 3.0 / pyogrio 0.12 / sklearn 1.9), reusing the 3.11-built `tbl_stacked` (`--no-prep --no-intersect`). Results, all 0 errors:
  - **Flatten** ran its per-partition pandas-3 groupby/merge across all 1387 partitions; the RAM-throttle safety engaged correctly (7→3→1 workers as vm crossed 60%). (Final `tbl_flat` write was skipped as already-current vs the unchanged tbl_stacked, but the per-partition compute — the pandas-3 risk — executed.)
  - **Backfill + Segment**: clean.
  - **Classification (segmv)**: sklearn GMM (k=6..10 by BIC), pyarrow writes (appended 3,383,953 cells — matches), and CRUCIALLY the **pyogrio GeoPackage export** (`export_gpkg → gdf.to_file(driver="GPKG")`) — the exact line that threw a multi-frame Traceback on 3.11's broken pyogrio — **wrote cleanly, no Traceback**. This confirms the launcher fix → genuine 3.14 → working pyogrio resolves the segmv failure.
  - **Tiles**: started clean, built segmv rasters across groups (basic_mosaic + H3_* + QDGC_*) for ~10 min before the operator stopped the run.
- How to apply: **lines + analysis were not reached** (stopped during tiles) — low risk but untested; tiles only partially ran. To finish the validation: launch on 3.14 with `MESA_SKIP_VENV_RELAUNCH=1` and let tiles/lines/analysis complete. The migration's genuine unknowns (pandas-3 flatten CoW, classification, pyogrio GPKG export) are now PASSED.
- Non-regression: validation reused the 3.11 `tbl_stacked`; only `tbl_seg_mv` (one appended run) and some segmv mbtiles were rewritten. `tbl_flat` and `tbl_stacked` untouched — the good 3.11 output is intact.

## Geocode import must merge, not overwrite (2026-06-26)

- Rule: `run_import_geocodes` must persist through `_merge_and_write_geocodes(refresh_group_names=<imported group names>)`, never blind-`to_parquet` straight onto `tbl_geocode_group/object.parquet`. Deleting geocode groups is an explicit Manage-geocodes-tab action only.
- Why: the old import wrote the imported groups directly over the geocode tables, silently wiping every other group. During a ~10 h basic_mosaic run the operator triggered an import mid-run; it deleted the H3 (13.3 M) + QDGC (83 k) objects built earlier the same day (table dropped to 5 groups / 6,530 objects). basic_mosaic survived only because its own publish does read-modify-write and re-appended itself afterwards. H3/QDGC/mosaic writers already merged; import was the lone destructive path. The "Import && manage geocodes" tab was also split into separate "Import geocodes" and "Manage geocodes" tabs so the delete control no longer sits next to import.
- How to apply: any writer of `tbl_geocode_*` goes through `_merge_and_write_geocodes` with the group names it owns in `refresh_group_names`; never `to_parquet` onto the geocode tables directly. When adding a tab between existing ones in `GeocodeManagerWindow`, update the `tab_lookup` index map (a new tab shifts every later index).
- Non-regression guarantee: re-importing the same source still refreshes those group names (identical end state for the imported groups); only the previously-deleted unrelated groups are now preserved.

## Mosaic union reduction is spawn-bound, not compute-bound (2026-06-26)

- Rule: in `_tree_reduce_unions` the per-round `maxtasksperchild` must scale with the round's merge count (high early, 1 late), not a flat 1. Respawning a spawn-context worker per pair pays a full process spawn + re-import; for early rounds (thousands of small-geometry merges) that overhead dwarfs the GEOS union itself.
- Why / measured: a 3.53 M-asset basic_mosaic took ~9 h 56 m, of which ~87 % was the edge+coverage pairwise tree-reduction (linework extraction was 6 min; polygonize ~1 h at 21.7 GB RSS). The reduce ran ~2.2 merges/s on 4 workers ≈ ~1.8 s/merge for unions that take GEOS milliseconds — dominated by process spawn+reimport (Windows AND macOS default to 'spawn'; this code forces 'spawn' on Linux too). Round 1 alone had 7,053 merges. Fix: `mtpc = clamp(merges_total // (round_workers*4), 1..64)` when `merges_total >= 4*round_workers` (small geometries → safe to persist a worker), else 1 (late rounds hold large geometries → respawn to bound RSS). Added an optional `mosaic_union_grid_size` (snap-rounding via `union_all(grid_size=)`, default 0 = off) that cuts GEOS cost, robustness retries and vertex count — safe because the mosaic always runs in a metric CRS.
- How to apply: when touching the mosaic union path keep the mtpc heuristic (many merges ⇒ small geoms ⇒ persist; few ⇒ large ⇒ respawn). The residual single-threaded `polygonize` (21.7 GB peak; would OOM a 16–32 GB host) is unchanged in *cost*, but a **pre-flight memory gate** now estimates peak from the asset count (`mosaic_preflight_gb_per_million_assets`, default 7.0) and, when it exceeds `available × mosaic_preflight_safety_frac` (0.8), skips basic_mosaic early with a clear message instead of OOM-crashing mid-run (override: `mosaic_preflight_allow_oversized`). It scales with the host — high-RAM users are never blocked (e.g. 3.53 M assets ≈ 25 GB est. proceeds on a 74 GB-available box, but is skipped on a ~12 GB-available 16 GB box; the 16 GB crossover is ~1.37 M assets). Truly bounding the peak still needs the tiled-overlay + membership-dissolve approach (speed-up review Tier 2).
- Non-regression guarantee: the spawn fix is output-identical (pairwise union is associative+commutative; verified serial==parallel on synthetic geometry). Snap-rounding defaults OFF (grid_size None ⇒ exact prior result). The removed dead code (`_mosaic_tile_worker`, `_plan_tiles_quadtree`, `_split_tile`; the `mosaic_tile_*` / `mosaic_quadtree_*` / clip / dedup / simplify config keys) was never called — no behaviour change.

## Settings store: config.ini defaults overlaid by tbl_settings (Phase 1) (2026-06-26)

- Superseded (2026-11-04): the overlay and `write_settings` were removed and Phase 2 was dropped; see "config.ini is the one settings store".

- Rule: settings reads go through `read_config`, which now overlays a per-project key/value table (`output/geoparquet/tbl_settings.parquet`) on top of config.ini's `[DEFAULT]` via `mesa_shared.apply_settings_overlay(cfg, base_dir)`. config.ini stays the version-controlled defaults; the table (to be written by Tune processing in Phase 2) is the live store. **Absent table ⇒ config.ini is authoritative** — the fallback for helpers run before mesa.py has seeded anything.
- Why / shape: the operator wants tuning to live outside version control (seed from config.ini at init; carried by Data Management backups since it is a parquet under output/geoparquet). There is NO single read_config — 7 implementations across modules (mesa.py, geocode_manage, processing_internal, processing_setup, report_generate, analysis_present, mesa_shared) with different signatures — so the overlay is applied at each chokepoint, not by consolidating to one function. `mesa_shared` is intentionally stdlib-only, so pyarrow is lazy-imported *inside* the settings functions and only when the table exists (untuned projects pay just a `Path.exists()`); the overlay dict is cached per process on the file mtime.
- How to apply: Phase 1 is DONE and is a no-op in production (the table does not exist yet, so every overlay call returns config.ini unchanged; fallback + overlay + cache-invalidation verified in an isolated temp project). **Phase 2 — POSSIBLE FURTHER-DEVELOPMENT POINT, not done:** (1) seed the table from config.ini at mesa.py startup for *missing* keys only (do not clobber saved tuning); (2) make "Tune processing" Commit write via `write_settings(...)` instead of editing config.ini, and load current values from the table when the window opens. Any NEW `read_config` added later must call `apply_settings_overlay` to stay consistent.
- Non-regression guarantee: until something writes the table, every read_config returns exactly config.ini as before; each overlay call is wrapped so a failed import / unreadable table silently falls back to config.ini.

## Single-instance lock must cover the GUI path (and never os.kill on Windows) (2026-06-26)

- Rule: the pipeline single-instance lock (`<base>/output/.pipeline.lock`) must guard the **GUI "Process all"** path, not only the CLI/headless entry. Acquire atomically with `os.open(..., O_CREAT|O_EXCL)` and test holder liveness with `psutil.pid_exists` — **never `os.kill(pid, 0)` on Windows**, where a non-CTRL signal calls `TerminateProcess(handle, sig)` and *kills* the process.
- Why / observed: `_acquire_pipeline_lock` was only called from `run_headless`/`main()` (gated on `args.headless`); the GUI button ran `run_selected` in a worker thread without ever touching the lock. So two MESA windows could each start a run on the same project — they interleaved log.txt, raced the parquet outputs, and each called `_init_idle_status()` which reset the shared `__chunk_status.json` to idle (symptom: an empty minimap, and progress that oscillated 80↔81 / two alternating rows-written values instead of advancing). Two further latent bugs: `os.kill(pid,0)` would terminate the holder on Windows, and a check-then-write (`exists()` then `write_text`) TOCTOU let two processes both pass.
- How to apply: GUI acquires the lock in the Process-button handler (on the GUI thread, so the refusal QMessageBox is safe) and releases it in `_on_task_finished` — per-run, because the GUI process outlives individual runs, so atexit alone would hold the lock until MESA closes. The CLI path keeps the atexit backstop. Verified: fresh acquire / release / refuse-on-live-other-pid / reclaim-stale-dead-pid all pass.
- Non-regression guarantee: same-process re-acquire reclaims its own PID (a process never blocks itself); stale/garbage locks are reclaimed; psutil-absent falls back to a conservative "assume alive" on Windows so a live lock is never wrongly stolen.

## Config inline comments + mosaic pre-flight silent-default trap (2026-07-15)

- Rule: in config.ini, keep inline value comments to `;` only, and never put a `#` comment on the same line as a numeric key that `geocode_manage.read_config` consumes (the `mosaic_preflight_*` keys). `read_config` builds a plain `configparser.ConfigParser()` with NO `inline_comment_prefixes`, so `mosaic_preflight_safety_frac = 0.85  # note` is read verbatim as the string `"0.85  # note"`, `_cfg_float` fails to parse it, and it SILENTLY falls back to the code default (0.8) — no error logged.
- Why / observed: after a GitHub pull, "create basic mosaics" produced nothing — the new pre-flight gate skipped basic_mosaic (3.53 M assets: est 24.7 GB > budget 24 GB = 30 GB avail × 0.8). Raising `mosaic_preflight_safety_frac` to 0.85 inline (`= 0.85  # ...`) had NO effect because the inline `#` made the value unparseable → default 0.8 → still 24.0 GB budget → still skipped. The incoming commit had written every `mosaic_preflight_*` line with an inline `#` comment; they only "worked" because the written values happened to equal the code defaults (7.0, 0.8, false). Tempting fix — give `read_config` `inline_comment_prefixes=(";","#")` like `mesa_shared`/`asset_manage` — BREAKS colour reading: config.ini uses `#` as DATA in hex colours (`category_colour = #bd0026`, `report_inset_border_color = #1f1f1f`), which a `#`-stripping parser turns into empty string. So the file cannot safely treat `#` as both comment and data. Correct fix: move the notes to their own full-line `#` comments above each key; leave `read_config` as a plain parser.
- Durable fix (2026-07-15): `geocode_manage._cfg_float`/`_cfg_int` now strip any trailing inline comment via `_strip_inline_comment` (split on `#` then `;`) before parsing, and a new `_cfg_flag` does the same for the `mosaic_preflight_enabled`/`allow_oversized` booleans (previously read with a raw `.get().strip().lower()` that an inline `#` silently broke). This is done at the read site, NOT the parser, precisely so hex-colour string values (`#bd0026`, read via plain `.get()`) are never touched — numbers and flags never legitimately contain `#`/`;`, colours do. Result: the repo's inline-`#`-commented `config.ini` now loads correctly on every platform without reformatting the file.
- How to apply: read numeric config in geocode_manage via `_cfg_float`/`_cfg_int` and booleans via `_cfg_flag`, never a bare `.get()` — those tolerate inline comments; a bare `.get()` on a value line with a `; ...`/`# ...` note returns the comment too. Still prefer own-line comments for new keys as hygiene, but code no longer depends on it. Do NOT give `read_config` `inline_comment_prefixes` including `#`: it would blank the hex-colour values.
- Non-regression guarantee: `read_config` stays a plain parser, so colour reads (`#rrggbb`) and every other string value are byte-for-byte as before; the helpers only strip trailing `#`/`;`, which valid numbers/flags never contain, so all previously-correct values still parse identically.

## Standardize on Python 3.14 on both platforms; retire the 3.11 macOS req file (2026-07-15)

- Rule: macOS and Windows both target CPython 3.14. Mac dev/runtime venv = `python3.14 -m venv .venv` + `requirements_py314.txt`; Windows = `requirements_py314_win.txt` (same versions, pyobjc dropped, EdgeChromium webview). `requirements_macos_dev.txt` (the pre-migration 3.11 set) is DELETED — do not reintroduce a 3.11-specific requirements file. [SUPERSEDED 2026-07-23: the two base files are merged into a single cross-platform `requirements_py314.txt`; the six pyobjc-* pins carry `; sys_platform == "darwin"` so pip installs them on macOS and skips them on Windows. `requirements_py314_win.txt` is deleted; both platforms and the compile files use the one base.]
- Why: this Mac checkout carried a stale 3.11 `.venv` alongside the canonical 3.14 env (in the sibling `mesa-py314` git worktree). The 3.11 venv had drifted into a broken mix: numpy 2.x + pyogrio 0.7.2 (built against numpy 1.x → "numpy.core.multiarray failed to import", which killed the Assets dialog), and openpyxl 3.1.2 + pandas 3.x (→ "Pandas requires version '3.1.5' or newer of 'openpyxl'", which killed Excel load). `requirements_macos_dev.txt` still pinned numpy 1.26.2 / pyogrio 0.7.2 / pandas 2.1.4, so a fresh install from it recreated exactly those breakages. The confusing symptom: same errors on Mac but not Windows, because Windows was already on the 3.14 set.
- How to apply: fresh Mac setup is `python3.14 -m venv .venv && .venv/bin/python -m pip install -U pip -r requirements_py314.txt`. When bumping the geo stack keep pyogrio >= 0.8 (first numpy-2 build) and openpyxl >= 3.1.5 (pandas-3 Excel I/O). The displaced 3.11 venv was moved to `.venv.old-311` (gitignored) as rollback, not deleted outright.
- Non-regression guarantee: `requirements_py314.txt` is the exact pinned set validated 2026-06-24 that ran a full basic_mosaic pipeline on CPython 3.14 (macOS arm64); the recreated `.venv` imports numpy/pandas/pyogrio/openpyxl/geopandas/shapely/PySide6/rasterio/sklearn cleanly and mesa.py + geocode_manage + asset_manage compile under 3.14.

## Classification (segmv) over multiple geocode layers + grid-area caveat (2026-07-16)

- Rule: `segmv_geocode_layer` now accepts one layer, a comma list, or `all` (every generated geocode layer: basic_mosaic, H3/QDGC levels, uploaded admin layers). Each layer is classified as a separate GMM fit under ONE shared run_id and coexists in `tbl_seg_mv` / `tbl_seg_mv_profile` keyed on (run_id, name_gis_geocodegroup). The Maps window lists each (run_id, layer) as its own selectable result.
- Why / shape: previously classification ran on a single layer only, so H3/QDGC/admin layers had no interactive segmentation (only the seg_signatures raster). Enabling multi-layer required three touch-points: (1) `segmentation_run.run_all_layers` resolves the spec and loops `run_segmentation` per layer with a shared run_id; (2) `_write_parquet_coexist` gained a `layer` arg so per-layer writes accumulate instead of clobbering the same run_id (its old filter dropped ALL rows for the run_id — a per-layer loop would keep only the last layer); (3) `combined_map.segmv_layer`/`_segmv_profile` gained a `layer` arg (a run_id can now hold several layers, so `iloc[0]` was wrong) and the JS passes `run.layer`. The tiles stage needed NO change — it already filters tbl_seg_mv per group (`name_gis_geocodegroup == gv`) and rasterises whatever layers are present.
- How to apply: area for grid layers (H3_*/QDGC_*) is the grid-CELL area, which generalizes the true asset footprint; `_area_basis(layer)` tags each profile row `grid` vs `polygon`, and the Maps stats panel shows an amber warning when any row is `grid`. basic_mosaic and uploaded polygon layers report exact area. When adding a new geocode layer type, extend `_area_basis` if its geometry is a tessellation rather than the real feature.
- Non-regression guarantee: single-layer runs are unchanged (spec `basic_mosaic` → one layer, one run_id); `_segmv_profile`/`segmv_layer` default `layer=None` to the first layer (prior behaviour); existing tbl_seg_mv without an `area_basis` column reads as `polygon`. `all` is opt-in via config; the committed default stays a single layer to avoid surprising users with 12× longer classification.

## Module-level config in mesa.py hangs spawned worker pools (2026-07-17)

- Rule: nothing at mesa.py module level may read config.ini, raise, or touch disk. Put it in `_bootstrap_config()`, called only under `if __name__ == "__main__"`. Under `spawn`, every worker child re-executes mesa.py as `__mp_main__`, so module-level code runs once per child — and a raise there kills each child before it claims its task, which `Pool` answers by respawning it forever.
- Why: the MESA demo dataset (`jinja_sample.zip`, 8 features / 494k vertices) appeared to make basic_mosaic hang: "workers=12, chunks=1" then "0/1 chunks completed; workers alive=12/12" for 9+ minutes. Measured ground truth: `_mosaic_extract_chunk_worker` on all 8 features = 8.0s; the whole `Pool(12)` + spawn + that chunk = 9.2s from a clean `__main__`. The mosaic code was never the problem. The chain: `restore_backup_archive` deleted config.ini and the demo zip had no config.ini to put back -> `geocode_manage` (an INPROCESS_HELPER, so `__main__` is mesa.py) had already loaded its cfg and ran on defaults -> each of the 12 spawn children re-exec'd mesa.py, hit the module-level `raise FileNotFoundError`, and died. Reproduced the exact log signature: 3379 child deaths in 50s, `alive` flapping 11/12 <-> 12/12, forever. Tell: the log printed `chunk_size=2,500 maxtasksperchild=4` (code defaults) while config.ini says 250/20 — proof the config was already gone before the mosaic started.
- How to apply: when adding module-level statements to mesa.py, or making a helper an INPROCESS_HELPER, ask "does this run 12 more times, in a process with no GUI and no config?" A crash-looping pool never surfaces an error — it just stops making progress, so read "0/N completed with all workers alive" as *children dying at startup*, not as slow GEOS. `runpy.run_path(mesa.py, run_name="__mp_main__")` reproduces a child exactly; warm cost is 0.08s.
- Non-regression guarantee: `_bootstrap_config()` runs at the same point in module execution as the old inline block, so the main process sees identical ordering and the same `FileNotFoundError` when config.ini is genuinely missing. Only the `__mp_main__` re-exec skips it.

## Backup restore must not delete a config.ini it cannot replace (2026-07-17)

- Rule: `restore_backup_archive` only unlinks `<base>/config.ini` when the archive actually carries one; otherwise it keeps the current settings and logs that it did. Restoring settings from a backup stays the intended behaviour — an archive WITH config.ini still overwrites.
- Why: the delete was unconditional, but re-extraction is conditional on `m == "config.ini"` being in the zip. Archives built by the demo-data project carry only `input/`, so every restore silently destroyed the project config and left MESA unstartable (and, before the fix in the entry above, hanging rather than erroring). Top-level match also means a Mac-style zip nesting everything under a folder would not restore its config either.
- How to apply: demo/sample archives are expected to ship a config.ini at the zip root; the warning is the signal that one is missing. When adding restore targets, pair every delete with proof the archive can put the file back. Note the rmtree of `input/`+`output/` is still unconditional, and `input/` holds tracked repo files (readme.txt, sample images) — a restore wipes them.
- Non-regression guarantee: archives containing config.ini behave exactly as before (delete then extract).

## First green frozen build on Python 3.14 (2026-07-17)

- Rule: the Windows frozen build works on CPython 3.14.6 with `pyinstaller==6.21.0` + `pyinstaller-hooks-contrib==2026.6` — now PINNED in `requirements_compile_win.txt`. Do not unpin without re-running a full `devtools\compile_win_11.bat` and launching the result.
- Why: the 3.14 migration had been validated from source only; `requirements_compile_win.txt` deliberately left the build toolchain unpinned ("pin once a full build_all.py run on 3.14 confirms a working version") and `plans.md` A3 carried the gap. It went green on the first attempt: full clean build (helpers+main, parallel=4) in **435.9s / 7m16s** — faster than the last 3.11 builds (525-597s in `D:\dist\build_history.log`). Per-target: special_focus 338.3s, segmentation_setup 283.5s, main:mesa 304.2s, segmentation_run 222.2s, combined_map 124.9s, tiles_create_raster 123.0s. Result: 2.05 GB / 7,855 files.
- How to apply: PyInstaller exiting 0 is NOT the test — a frozen app can build clean and die on launch. Always smoke-test `D:\dist\mesa\mesa.exe`: it must stay up, show its version in the window title, and write `log.txt` + the host-capabilities snapshot (that last one proves config read + the background thread + a parquet write all work frozen). Benign build noise: `Library not found: could not resolve 'Qt6QuickShapesDesignHelpers.dll'` and similar PySide6 QML plugins MESA never loads.
- Non-regression guarantee: pinning records the exact set that worked; the 3.11 toolchain was already retired (see "Standardize on Python 3.14 on both platforms"). What is still NOT validated is a full pipeline run inside the compiled app — the 3.14 source validation never reached lines/analysis. Tracked in `plans.md` A3.

## Developer docs must live outside docs/ (2026-07-17)

- Rule: `docs/` ships to end users — it holds the user manuals (`MESA_User_Guide_en.docx`, `_pt.docx`) and `docs/templates/` (read at runtime by `report_generate`). Everything developer-facing goes in `devtools/docs/` (design documents, capacity records, yEd `.graphml` diagram sources, the segmentation PoC) or at the repo root next to `learning.md` (`plans.md`). Do not add developer material to `docs/`. *(Updated 2026-08-12: `plans.md`, `MESA_system_overview.md` and `presentasjon.md` moved from the root into `plans_oversight/`, which is likewise outside the copy allowlist and therefore cannot ship.)*
- Why: `build_all.py:864` copies `qgis/ docs/ input/ output/ system_resources/` wholesale, and `DEVELOPER_ONLY_FILES` only strips four root-level notes by filename. The 5.5.0 build shipped six roadmap documents to end users, including `further_development.md` — literally our not-yet-done list — plus `UNIFIED_MAP_PLAN.md`, which by then was not just stale but CONTRADICTED (it states "the Asset map stays a separate window"; Assets shipped as a tab in the unified Maps window). `devtools/` is removed from the dist wholesale, so anything under it is safe by construction — no strip-list entry to remember.
- How to apply: the copy list is a folder allowlist, so a folder that is not in it can never ship — prefer that over growing `DEVELOPER_ONLY_FILES`, which is filename-matched and must be maintained by hand. Never strip by `*.md`: `docs/templates/report_about.md` is a runtime asset and would break reports. When moving a doc, `git grep` its old path — `devtools/build_segmentation_doc.py` *writes* `MESA_Segmentation_PoC.docx` and would have put it straight back into the shipped folder.
- Non-regression guarantee: the three superseded plans (UNIFIED_MAP, SEGMENTATION_INTEGRATION, SEGMENTATION_OVERVIEW_VIEWER) were moved, not deleted — their durable content was already in learning.md (2026-06-06/08 entries), verified before the move.

## Package description surfaced after restore; it must not outlive its package (2026-07-17)

- Rule: `restore_backup_archive` extracts `docs/readme_demodata.txt` by EXACT member name, and unconditionally deletes any existing copy first. `create_backup_archive` deliberately does NOT include it. The restore-complete dialog offers an "Open description" button only when the file is present.
- Why: mesa_demodata packages ship a plain-text description of themselves — synthetic vs real data, sources and the credits they require, and the package's measured asset overlap. It was silently discarded. Two traps in the obvious implementation: (1) a `docs/` prefix match would let any archive replace `MESA_User_Guide_en.docx` or `docs/templates/report_about.md`, the latter being a RUNTIME asset that `report_generate` reads for every report — `_safe_zip_member_names` blocks traversal but not a member legitimately naming an existing doc; (2) restore rmtrees `input/` and `output/` but NOT `docs/`, so a readme from an earlier restore would survive and be offered as describing the package just restored — crediting the wrong sources, which is precisely the claim the file exists to make.
- How to apply: the delete-first rule is the OPPOSITE of the config.ini rule in the entry "Backup restore must not delete a config.ini it cannot replace", and the asymmetry is principled: config.ini is infrastructure the project cannot start without, so keep the old one when the archive has none; the readme is a claim ABOUT the archive, so a wrong one is worse than none. Apply the same test to anything new a package may carry — is it infrastructure, or a claim?
- Non-regression guarantee: an ordinary project has no such file, so ordinary restores are unchanged — verified that the completion dialog shows only OK without it, and that the shared `_ArchiveProgressDialog` (also used by backup) is unaffected. Round-trip: because create_backup_archive omits it and restore deletes stale copies, the description exists exactly while it is true and falls away the moment the user backs up their own evolved project. Do not "fix" that asymmetry.

## Qt stylesheet font-size: use px, not pt (cross-platform sizing) (2026-07-18)

- Rule: in Qt stylesheets (QSS) and inline setStyleSheet strings, size fonts in `px`, never `pt`. px is DPI-logical and renders identically on Windows and macOS; pt does not.
- Why: Qt converts `pt` to pixels via the screen's logical DPI, which differs by platform — 96 on Windows, 72 on macOS. So the same `10pt` renders ~33% larger on Windows (10 x 96/72 = 13.3 px) than on macOS (10 px). A stylesheet tuned on one platform looks oversized/undersized on the other. The MESA UI base was `font-size: 10pt` with no DPI override (no `AA_Use96Dpi`), so Windows buttons and text ran a third larger than intended — a user on Windows flagged the Edit-assets buttons as "a bit large". Converted all stylesheet font-sizes to px (10pt->11px, 9pt->10px, 8pt->9px) across ui_style.py + inline styles in mesa.py and six helpers (asset/atlas/geocode_manage, processing_pipeline_run, processing_setup, segmentation_setup) — 61 sites total. Both platforms now render at the same px; Windows comes down ~17%, macOS up ~10%, converging near native body size.
- How to apply: when adding any `font-size` to a QSS/setStyleSheet string, write px. Grep `font-size:\s*\d+pt` before shipping UI changes. Note this is separate from `QFont("Segoe UI", N)` calls, whose integer is a POINT size with the same 72-vs-96 divergence — those remain in the codebase (painted headers/labels) and would need `setPixelSize()` to be fully consistent; not converted here because the request was scoped to the stylesheet. There is one deliberate existing Mac/Win compensation to mirror the spirit of: `ui_style.py` forces left-aligned QTabBar tabs because macOS centres them by default.
- Non-regression guarantee: px values were chosen to land both platforms near their native body size, so neither platform regresses to unreadable; the conversion is unit-only (no layout/padding/logic change) and every touched file still compiles.

## "Compile/build" means build only — never touch input/ or output/ (2026-07-18)

- Rule: When the operator asks to compile or build ("kjor en kompilering", "run a Windows build"), run `devtools\compile_win_11.bat` against the working tree EXACTLY as it stands. Do not clean, restore config.ini, remove demo/project data, wipe the output folder, or "prepare a clean release" — unless the operator explicitly asks to change what is bundled.
- Why: `build_all.py` copies `input/` and the output folder into the distribution on purpose. The operator has always compiled with a populated project so END USERS do not start from an empty tree — they get a ready-to-explore project (assets, processed results, tiles). Treating a plain build request as a release-hygiene task and asking "what kind of build?" / clearing input+output is both wrong and destructive. In this incident the tree held a restored zirimiti demo project (12.8 MB assets + 93.6 MB output); a cleanup command was issued and only spared because the sandbox rejected the whole command (it contained a protected output-folder deletion). Nothing was lost, but the intent was wrong.
- How to apply: a build request is not a decision point. Verify the small mechanical preconditions (no MESA process is holding a helper `.exe`; `.venv_compile` exists) and launch the build. If you genuinely believe the bundled data is wrong for the operator goal, SURFACE it as a one-line note and let them decide — do not act on it, and never reshape the tree pre-build.
- Non-regression guarantee: building against the current tree is the operator long-standing default; this entry just forbids the assistant from deviating from it.

## Restore must back up config.ini before overwriting it (2026-07-18)

- Rule: `restore_backup_archive` copies the current `config.ini` to `config.ini.bak` before it unlinks + overwrites it from the archive. Restore is otherwise irreversible, and it takes `mesa_version` from the archive.
- Why: restore replaces `config.ini` in place with no recoverable copy. A user restoring a demo/backup package into a project they care about loses their own machine-specific tuning AND has `mesa_version` silently set to whatever the archive carried — with no undo. Observed live: this repo's `config.ini` became one of the demo project's generated configs (duplicated generator banner + throttled tuning: `mem_target_frac 0.60`, `chunk_size 8000`) after a demo restore, with no `.bak` to recover the canonical file (git was the only fallback, which end users don't have). See the paired entry "Backup restore must not delete a config.ini it cannot replace".
- How to apply: `config.ini.bak` is one level deep — the config as it was immediately before THIS restore; a second restore overwrites it. That covers the common "experimental restore, undo it" case; it does not protect across two restores. It is gitignored. Nice-to-have not yet done: surface a `mesa_version A → B` note in the restore confirmation dialog when the incoming archive carries a different version.
- Non-regression guarantee: the `.bak` is only written when the archive actually carries a `config.ini` to overwrite with (so an archive without one still keeps the current config and writes no spurious `.bak`); all other restore behaviour is unchanged.

## Analysis area maps – inside/outside sensitivity (2026-07-19)

- Rule: the analysis Compare/Single area maps (`_analysis_write_area_map_png`) draw sensitivity in TWO layers from the project-wide `tbl_flat` (`context_cells_gdf`), not from the per-area `tbl_analysis_flat` cells: a faint pass across the whole frame (surroundings, alpha ≈ overlay_alpha × `outside_alpha_frac`), then the same data clipped to the study polygon at full `overlay_alpha`. The per-area `flat_cells_gdf` is only a fallback for the inside layer when `tbl_flat` is missing.
- Why: the per-area analysis cells are sparse and area-specific — measured on the zirimiti demo, Area 1 had 14 cells and Area 2 only 9, while project-wide `tbl_flat` had 48,615. Sourcing the overlay from the per-area cells made Area 2 look almost empty inside its own boundary and gave no context outside; the two Compare maps were not visually comparable. Clipping the dense project-wide layer to each polygon fills both interiors consistently and the faint full-frame pass shows the sensitivity of the surroundings, which is the point of a study-area map.
- How to apply: load `tbl_flat` ONCE per analysis section (`analysis_context_cells = load_tbl_flat(...)`) and pass it as `context_cells_gdf` to every area — do not call `load_tbl_flat` per area (it materialises the whole flat table). The inside layer is `gpd.clip(context_3857, study_polygon_union)`; the context is bbox-trimmed with `.cx[minx:maxx, miny:maxy]` before drawing to bound cost. Alphas were lowered here for general transparency (inside 0.65→0.55, outside ≈0.22) so the basemap reads through — if tuning, keep inside > outside so the study area still reads as the emphasis.
- Non-regression guarantee: when no `context_cells_gdf` is supplied the function falls back to the old per-area `flat_cells_gdf` behaviour, so callers that don't pass the project-wide source render as before; only the analysis section was wired to pass it.

## Recent activity – Processing duration reflects the last full [Process] run (2026-07-19)

- Rule: the Status tab's "Recent activity" "Processing" row is scanned with the outer `[Process] STARTED` → `[Process] COMPLETED`/`[Process] FAILED` wrapper markers ONLY. Do not add the per-stage markers (`DATA PROCESS START/COMPLETED`, `LINES PROCESS …`, `ANALYSIS PROCESS …`, `[Tiles] …`) to that scan's marker lists. Its timestamp comes from the same run's end time (fallback: tbl_flat mtime, then config `last_process_run`), so duration and stamp describe the same run.
- Why: `_scan_last_run_from_log` restarts its interval on every start marker, so mixing the sub-stage markers in made it treat each sub-phase as a separate "run" and return only the LAST micro-phase. Measured on the live log this reported Processing = **1 s** (the analysis phase 21:01:46→47) for a run whose real span was 21:01:43→21:01:47; a full data+tiles run (~3.5 min) would likewise have collapsed to its trailing ~1 s. `open_process_all()` (mesa.py) logs `[Process] STARTED` on button click and `processing_pipeline_run` logs it again ~13 s later when the pipeline actually starts; reset-on-new-start keeps the pipeline's own start, so the duration is execution time excluding exe launch — the more consistent metric. `[Process] COMPLETED` is written after data+tiles+lines+analysis, so the wrapper brackets the whole run.
- How to apply: when a log-scanned "Recent activity" row shows an implausibly tiny duration, check whether its marker list contains nested sub-phase markers that also appear as their own start/stop pairs — that fragments the interval. Bracket each row by the OUTERMOST start/stop only. When adding new pipeline stages, keep their markers out of the wrapper scan.
- Non-regression guarantee: rows that already bracket cleanly (`Step [Assets] …`, `Step [Mosaic] …`, `Report mode selected:` → `Word report created:`) were not touched; only the Processing row's marker set and timestamp source changed, and the timestamp still falls back to tbl_flat mtime so a log without any `[Process]` run behaves as before.

## Windows taskbar button icon is fixed at button creation (2026-07-20)

- Rule: to get an icon on the Windows taskbar button, set `System.AppUserModel.RelaunchIconResource` (plus the AppUserModelID) on the WINDOW's shell property store, from the window's own process, BEFORE its first `show()` — `mesa_shared.set_window_taskbar_icon(hwnd, icon_resource)`. `setWindowIcon()` is not enough. `mesa_shared.set_windows_app_user_model_id()` is still called early in each process, but it only buys taskbar *grouping/identity*, NOT the icon.
- Why: the compiled app showed a blank taskbar button while the exe icon (Explorer), the window icon and the taskbar *thumbnail* were all correct. Windows decides a button's icon when it creates the button and never re-reads the window icon afterwards; with no icon associated with the AppUserModelID the button stays blank. Diagnosis ruled out, in order: icon cache (survived `ie4uinit -show` + reboot), a malformed .ico (9 sizes, all decode, 98% opaque), a missing exe resource (all 9 images embedded; `PrivateExtractIcons` returns content at 16–256), the non-square `128x127`/`256x254` entries (Windows pads them itself), and a missing `ICON_BIG` (measured `WM_GETICON` — SMALL, BIG and both class icons were all set). The tell was that hiding+showing the window made the icon appear: that re-registers the button, forcing the shell to re-read. Confirmed the real fix by running from source (host `python.exe`, which would otherwise show the Python icon) — with RelaunchIconResource set before show, the taskbar button rendered the MESA icon, and the property read back as set.
- How to apply: any new window that gets its own taskbar button needs this before its first show; the property store is READ-ONLY cross-process (`SetValue` → `0x80070008`), so it cannot be bolted on from a helper script — it must run in-process. Pass the **.ico path** (`system_resources/mesa.ico`, which ships next to the exe) in BOTH frozen and source builds. Do not use the `"<exe>,0"` resource form: an isolated test accepted all formats, but in the frozen app that value silently failed to stick (`AppUserModel.ID` still read back as set because it falls back to the process-wide id, which masked the failure — always verify the ICON key specifically, not just the id). When a taskbar icon looks blank, test hide/show first: if that fixes it, the icon data is fine and the problem is button-creation timing, not the icon.
- Non-regression guarantee: fully guarded (try/except, Windows-only, no-op without an hwnd) so it cannot affect startup or non-Windows platforms. NOTE: `mesa.py` lives at the repo root, so `code/` is not on `sys.path` when running from source — call `_ensure_code_dir_on_syspath()` and guard the import before importing `mesa_shared` in `__main__`, or the app starts fine when frozen (PyInstaller bundles it) but dies from source with ModuleNotFoundError. That regression shipped briefly and was caught only by running from source; `py_compile` cannot see it.

## Release automation: match version markers on word boundaries (2026-07-20)

- Rule: in `devtools/github_release_from_zenodo.py`, every keyword test matches on WORD boundaries (`_PRERELEASE_RE`, `_has_word`), never with a bare `token in text`. Never hardcode a version number into generated release copy — derive it from the release being built.
- Why: three substring bugs shipped in one generator. (1) `"rc" in joined` matched *a-rc-hive* and *sou-rc-es* in the Zenodo description, so a finished release was marked `prerelease` **and** got a "This is still a beta release … should not be used for decision-making" notice — the exact disclaimer MESA 5 is not supposed to carry. (2) `"ui" in text` filed *G-ui-de for counting LOC* under "User interface". (3) A highlight line was hardcoded to `"Version 5.1 fully replaces …"` and still said 5.1 while publishing 5.5.0. All three are invisible until you read the generated output.
- How to apply: always run the generator in preview (no `--publish`) and READ the output before releasing — the tag, the prerelease flag, and every generated sentence. Check the tag especially: it is derived from the Zenodo title, so a title like "MESA tool version 5.5.0 2026.07.20" yields the tag `5.5.0-2026.07.20` while previous releases used bare `5.2`/`5.0.3`; pass `--tag` to keep the series consistent. Release plumbing (Zenodo text, publishing checklist, release notes, changelog, LOC guides) is filtered out of the changelog by `_skip_subject` — it describes how the release was made, not what it does.
- Non-regression guarantee: the word-boundary form still detects genuine markers — verified `beta`, `rc1` and `pre-release` all return True, while `archive`/`sources` no longer do. Classification keywords were widened at the same time so real user-facing commits stop falling into the discarded "Other changes" bucket.

## QGIS project raster opacity: data mosaics see-through, basemaps opaque (2026-07-20)

- Rule: in `qgis/mesa.qgz` the MESA result rasters (the `type=mbtiles`, local `output/mbtiles/` layers: sensitivity/importance/index_owa/groups/assets totals, segmentation, classification) carry `rasterrenderer opacity="0.65"` (35% see-through). The external tile basemaps (`type=xyz`: Bing, Google, OSM, Waze) stay `opacity="1"`. Both kinds use QGIS's `wms` provider, so provider does NOT distinguish them — the datasource `type=` does.
- Why: "make all raster layers 35% see-through" means the data overlays should let the basemap show; making the basemaps themselves see-through is meaningless (nothing renders behind them → white). None of these rasters carry a `<layerOpacity>` element (that element belongs to the vector layers here), so `rasterrenderer opacity` is the single authoritative value to edit — no double-multiply risk. Edited block-aware (per `<maplayer>`) so only the 8 mbtiles rasters change and the 4 xyz basemaps are left alone.
- How to apply: a `.qgz` is a zip of `mesa.qgs` (+ a styles .db with a random-prefixed name); extract, edit the `.qgs`, repackage preserving the exact member names. Classify a raster by its datasource `type=` (`mbtiles` = MESA data, `xyz` = external basemap), not by provider. Validate the rewrite by re-opening the zip and XML-parsing the `.qgs` before overwriting the source.
- Non-regression guarantee: only the 8 data rasters' opacity attribute changed; basemaps, vector layers, styles.db, and all other project settings are untouched, and the repackaged zip re-parses as valid QGIS XML.

## Self-intersecting basic_mosaic faces come from the reprojection, not polygonize (2026-07-21)

- Rule: repair mosaic faces AFTER `to_crs("EPSG:4326")`, never before. In `geocode_manage.run_mosaic`'s `_flush_faces`, the batch is reprojected first and then passed through `_repair_faces` (`_fix_valid` → `_extract_polygonal`), and `[Mosaic][Sanity]` asserts that no invalid face survives.
- Why: a 5.5.0 Uganda project published 9 of 27,983 `basic_mosaic` faces that failed `ST_IsValid` with self-intersections (pinch points — a ring touching itself at one vertex). MESA's own numbers were unaffected (area identical, `[Mosaic][Sanity]` coverage diff 0 m²), but PostGIS 3.2 (GEOS 3.10.2) aborts any `ST_Intersection` against them with `TopologyException: Input geom 1 is invalid`, and GDAL/ArcGIS reject or silently alter them; it stayed hidden only because shapely 2.x's OverlayNG is tolerant. The obvious fix — repair right after `polygonize` — logged "all 27,983 faces already valid" and changed nothing: the faces ARE valid in the metric CRS (EPSG:3857); it is the coordinate rounding in the degrees reprojection that pinches near-coincident vertices together. The sanity assertion is what exposed that, one line after the repair claimed success. Inputs were not at fault (0 invalid of 16 asset objects); `H3_*`/`QDGC_*` never pass through polygonize and were clean.
- How to apply: when a geometry defect appears only in published output, check validity in BOTH the working CRS and the published one before deciding where to repair — a repair pass in the wrong CRS is a no-op that reads as a pass. Any new geocode-publishing path needs its own post-reprojection repair; measure area deltas in metres by projecting just the repaired subset back, since the faces are in degrees at that point. Repaired faces stay one face (Polygon → MultiPolygon), keeping face count and codes stable; downstream (`processing_internal`, `tiles_create_raster`) already handles MultiPolygon.
- Non-regression guarantee: verified on `mesa_5.5.0_uganda_full.zip` rebuilt with `geocode_manage.py --nogui --mosaic`: 27,983 faces in and out, 27,974 geometries byte-identical, only the 9 repaired faces changed, total area 553,818,529.797878 → 553,818,529.791762 m² (−0.006 m², 1.1e-11 relative; max per-face 0.003 m²), 0 invalid remaining, `[Mosaic][Sanity]` coverage diff unchanged at 0 m². Asset-side quality control was NOT removed or disabled along the way: `asset_manage._validate_geometry` (make_valid, buffer(0) fallback) still runs unconditionally before dissolve, and the user-facing "Validate geometries" checkbox still drives `_apply_quality_controls`. Its `import_validate_geometries` default has been "false" since it was written (`data_import.py`, 2026-01-13; carried into `asset_manage.py` on 2026-02-13) — off by default, but never silently dropped. It would not have caught these faces anyway: they are MESA's own geometry, generated after import.

## Classification run exports: the GPKG is opt-in (2026-07-21)

- Rule: `output/segmentation_mv/<run_id>/classification_results.gpkg` is written only when `segmv_export_gpkg = 1` (or `segmentation_run.py --gpkg`), like `segmv_make_png`. `summary.md` and `params.json` are always written — they are the run's only record of the BIC table, the chosen k and the ARI/NMI validation.
- Why: the GPKG is a denormalised copy of geometry MESA already stores (`tbl_geocode_object`) joined to six columns it already stores (`tbl_seg_mv`), and NOTHING reads it back: the Maps Classification tab, the Word report section and the shipped `qgis/mesa.qgz` vector layer all read `tbl_seg_mv*.parquet`, and the QGIS rasters read `output/mbtiles/*segmv_latest*`. It cost ~770 bytes per cell per run — 21.5 MB for a 27,983-cell mosaic, ~700 MB/run at a million cells — with no retention anywhere: every run adds a folder, nothing prunes, and the only cleanup is Manage data → Clear output, which deletes all of `output/`. It also shipped in every backup (`_classify_output_file` files `output/segmentation_mv/` under "databases"). Six runs on the Uganda project = 124 MB of GPKG against 0.6 MB of parquet driving the entire UI.
- How to apply: before adding a file export to a pipeline stage, check whether any MESA feature reads it — if the answer is "a user might open it in QGIS", make it opt-in, not default. Run-keyed output directories accumulate silently; anything written per run and never read needs either a flag or a retention policy. Note the run folder is keyed on `run_id` ALONE (`segmentation_run.py` `run_segmentation`) while `run_all_layers` gives every layer the same `run_id`, so with `segmv_geocode_layer = all` each layer's `summary.md`/GPKG overwrites the previous layer's — the parquet tables are keyed `(run_id, layer)` and are unaffected. Fix `out_dir` to include the layer if that export is ever turned back on by default.
- Non-regression guarantee: only the GPKG write is gated; the parquet tables, `summary.md`, `params.json` and the optional PNGs are unchanged, and existing run folders are left alone (no deletion, no migration). Verified from source on the Uganda fixture: a default run wrote `params.json` + `summary.md` only (3 KB, was 21.5 MB), `--gpkg` still wrote `classification_results.gpkg`, and both runs produced identical parquet output.

## Boundary-bleed filter must fail per row, not per batch (2026-07-21)

- Rule: `_drop_boundary_only_joins` (`processing_internal.py`) isolates geometry failures per row — the vectorised `shapely.intersection` is retried row-by-row (with a `make_valid` retry per pair) when it raises, rows that still cannot be evaluated are KEPT but counted, and every fallback appends a message to the worker's `logs` list. Never let this function swallow an exception silently.
- Why: the old `except Exception: return res` returned the WHOLE batch unfiltered, so one bad geometry republished exactly the boundary bleed the function exists to remove — and said nothing. The trigger was MESA's own self-intersecting `basic_mosaic` faces (see "Self-intersecting basic_mosaic faces come from the reprojection"): shapely is NOT tolerant here, `shapely.intersection` over the 39 sjoin rows touching the 9 invalid faces raises `GEOSException: TopologyException: side location conflict`. Measured cost on the 5.5.0 Uganda fixture, comparing the shipped `tbl_flat` against a full rerun with both fixes: **342 of 26,975 `basic_mosaic` cells (1.27%) had `sensitivity_max` too high, 340 changed A–E class, all downward** (56 of them out of A or B; mean drop 4.9, max 16), and 0 cells were too low — the error only ever inflates. The other seven geocode layers were bit-identical (0 cells changed), since only `basic_mosaic` has asset boundaries as cell boundaries. The extra rows were pure boundary contacts: 266 with zero overlap, 885 with a median overlap of 0.000008 m².
- How to apply: any vectorised geometry op over a batch inside a worker needs to degrade per element, not per batch — a batch-wide `except` turns a local defect into a silent, geographically clustered data error (here 1,151 bad rows sat in 2 of 9 chunks, which reads like a real spatial pattern rather than a bug). If a fallback cannot evaluate a row, keeping it is the safe choice, but the count MUST reach the operator. When touching this function, re-run the fixture comparison rather than trusting row counts: `tbl_stacked` row totals barely move while `sensitivity_max` shifts a full class.
- Non-regression guarantee: the healthy path is unchanged — when nothing raises, the vectorised branch runs exactly as before and emits no log lines (verified: the post-fix pipeline run produced zero boundary-bleed messages). Only batches that would previously have skipped filtering entirely now behave differently, and they can only remove rows the filter was always meant to remove.

## Geometry validity is repaired at every entry point, never dropped silently (2026-07-21)

- Rule: invalid geometry is repaired with `make_valid` (`buffer(0)` fallback) wherever it enters or leaves a stage, and the count is logged. Asset import (`asset_manage`, `import_validate_geometries`, now **true** by default and present in `config.ini`), geocode import (`geocode_manage._repair_imported_geometry`, both the vector and parquet readers), mosaic faces (`_repair_faces`) and line segments (`processing_pipeline_run._repair_invalid_segments`). Never `gdf[gdf.is_valid]` — dropping is silent data loss.
- Why: MESA's own invalid `basic_mosaic` faces inflated `sensitivity_max` in 1.27% of cells (see "Boundary-bleed filter must fail per row"), and the same class of defect can arrive from an imported layer, where nothing was checking. Three gaps were closed at once: (1) `import_validate_geometries` was hardcoded `false` in two places and absent from `config.ini`, so the visible "Validate geometries" checkbox was off unless a user ticked it — while `build_user_guide.py` and `code/README.md` both told users every geometry passes through `make_valid`; the docs were aspirational, not descriptive. (2) Geocode import repaired nothing at all, and an imported geocode layer becomes the cells assets are intersected against. (3) `processing_pipeline_run` did `segs = segs[segs.is_valid]`, deleting invalid segments — each one a hole in that line's sensitivity profile that nothing downstream reports.
- How to apply: after repairing, check the geometry TYPE, not just validity. `make_valid` on a collapsed polygon returns a Point — valid, non-empty, zero area — which would ride on into the segment intersect as a bogus row; `_repair_invalid_segments` keeps only Polygon/MultiPolygon and reports the rest as dropped. Prefer `make_valid` over `buffer(0)`: on a bowtie, `buffer(0)` silently keeps one lobe (area 1.25 in a synthetic test) while `make_valid` keeps both (1.5). Extract repair blocks to module level rather than nesting them inside a stage function — the three helpers here are unit-testable precisely because they are not closures.
- Non-regression guarantee: the healthy path is untouched everywhere — no invalid geometry means no repair, no log line, and identical output (verified: the lines stage produced the same 78 segments before and after the refactor). Turning asset validation on by default costs ~1 s per 800k vertices (measured: 995 ms over the Uganda fixture's 16 assets / 804,888 vertices) and changes area by exactly 0.0 m². Users who deliberately unticked "Validate geometries" keep their choice — `config.ini` wins over the new default.

## Dead per-group ranking in index_owa, and a test suite nobody ran (2026-07-21)

- Rule: `_compute_index_owa_from_counts` ranks over the WHOLE project — every geocode group pooled. It no longer takes a `labels` argument, because the one it had never worked. The published wiki still describes per-group ranking, so code and docs disagree until the method question below is settled — do not "fix" either side alone. Run `pytest tests/ -q` (deps in `requirements_dev.txt`) before a release; the suite is not wired into CI.
- Why: the call site built `group_map` indexed by `code` (`basic_mosaic_027213`) and the function did `labels.reindex(df.index)` against `tbl_flat`'s integer RangeIndex. Measured: **0 of 48,615 labels matched**, everything fell to `.fillna("__all__")`, and the `groupby` saw one group. The parameter had been inert since it was written, so the code read as if it ranked per group while behaving as if it did not — and the published wiki says per-group, so the documentation has been describing an intention rather than the code for as long as the parameter has been dead. Two things kept it invisible: `except Exception: tbl_flat["index_owa"] = 0` wrote a silently zeroed analytical column that no reader can distinguish from "no overlaps anywhere", and the `drop_duplicates(subset=["code"])` guard defended against duplicate labels in `reindex` — the one condition that WOULD have raised and exposed the mismatch. The defensive code addressed the failure mode that could not happen instead of the one that did. Separately, `tests/test_processing_internal.py` had been failing since 5.2 (it referenced `INDEX_WEIGHT_DEFAULTS`, removed then, and passed 4 args to a 3-arg worker), and `pytest` was not installed in `.venv` nor listed in any requirements file: the suite had not run in months, and there is no `.github/workflows` at all.
- How to apply: when a function takes a grouping/label argument, assert that it matched something — `labels.reindex(index).notna().any()` — rather than defaulting silently to one bucket; a `fillna` on a join key hides a total mismatch just as well as a partial one. Never write a computed analytical column inside a bare `except` that substitutes zeros: fail, or log loudly enough that the operator knows the column is not data. `requirements_dev.txt` is deliberately separate from the runtime and compile requirement sets so pytest never reaches a PyInstaller build.
- Non-regression guarantee: the refactor is value-preserving by construction — the removed loop ran exactly once over all rows. Verified against the pre-change implementation reconstructed from git on five randomised populations (1 to 20,000 rows, 0–100% all-zero rows): outputs identical in every case, including the 0-for-all-zero and single-row edges. Whether the ranking population SHOULD be per group is a method question, deliberately left open — changing it would move every published `index_owa` value (measured elsewhere: 19.9% agreement overall, 0.13% on `basic_mosaic`) and is worth doing once, together with the pending question of rank formulation, not twice.

## Verify a documentation claim against the committed file, not the working copy (2026-07-21)

- Rule: when a doc's wording is the PREMISE of a conclusion — "the code matches the docs", "this was already fixed" — read it with `git show HEAD:<file>` and check `git log -1 -- <file>` and `git status` first. A working copy is not evidence of what is published.
- Why: reviewing a field report that said the wiki documented per-group `index_owa` ranking while the code pooled, I opened `mesa.wiki/Indexes.md`, found it describing pooled ranking in three places including a callout on the exact consequences, and concluded the report's finding was outdated — telling the reporters to check they were reading the newest wiki. The text I read was an UNCOMMITTED edit the reporters had made in that working copy hours earlier; `git show HEAD~1:Indexes.md` still says "within each geocode group" on lines 23 and 68, and the last commit touching the file (2026-06-09) removed two index sections without touching the pooling statement. The conclusion inverted: code and published docs DO disagree. The wrong claim then propagated into a docstring, a learning.md entry and a commit message before it was caught by the people I had contradicted.
- How to apply: `git log -1 --format="%h %ad %s" --date=short -- <file>` costs one command and would have shown the dates did not support the story. Treat a mismatch between "what the file says" and "what the history says was changed" as the signal to stop. This applies with double force to sibling repos (`mesa.wiki`) and shared disks, where another person or agent may be mid-edit in a checkout that looks like yours: `git status` there is part of reading the file. When a correction lands, fix every place the wrong claim reached — code comments and commit messages included; unpushed commits can be soft-reset and rewritten, which is cheaper than a permanent falsehood in the history.

## Generated per-geocode QGIS results project (2026-07-22)

- Rule: `code/qgis_results_project.build_results_project` writes `qgis/mesa_results.qgz` by cloning the shipped `qgis/mesa.qgz` template and adding styled vector layers per geocode group found in `tbl_flat` (Sensitivity, Importance, OWA). It runs best-effort at the end of a Process run, from the `finally` of `_auto_run_tiles_stage` in `processing_internal.py`, and must never raise into the run. The seed template is never modified. The generated `qgis/mesa_results.qgz` is tracked and ships alongside `mesa.qgz` (a default that self-refreshes on each Process run) — so a Process run leaves it modified in git, by design.
- Why: the seed only carries the always-present `basic_mosaic` results, but a project's geocode layers (H3/QDGC levels, uploaded admin layers) vary run to run, so their result layers cannot be frozen into a static template — they must be generated against the actual `tbl_flat`. All geocode groups live in one `tbl_flat.parquet` keyed on `name_gis_geocodegroup`, each carrying `sensitivity_code_max`, `importance_code_max` and `index_owa`, so a per-group styled layer is the same renderer with a different subset filter. The `.qgs` is edited with ElementTree (add `<maplayer>` to `<projectlayers>`, a `<layer-tree-layer>` to a new group under "Results (step 4)", and an `<item>` to `<custom-order>`); QGIS links tree node to layer by id, not by source, and rebuilds legend/snapping from the tree, so those three sections are the minimum. Re-add the `<!DOCTYPE qgis ...>` line ElementTree drops on write.
- How to apply: clone renderers rather than authoring them — the seed's proven Sensitivity rule renderer (5 rules on A–E) is the single style reference; Importance reuses it with the filter column swapped to `importance_code_max`, and OWA rebuilds its `<rules>`/`<symbols>` (5 bins on `index_owa`) from the seed's fill symbol. Deep-copy the reference element per clone (`copy.deepcopy`) so mutating one never touches the seed or a sibling. NOTE a latent seed bug this surfaced and fixed: the template's own "Importance screen/map production" layers filtered on `sensitivity_code_max`, so the shipped basic_mosaic Importance vector was coloured by sensitivity. Fixed in `qgis/mesa.qgz` by swapping the column inside those two layers' filter attributes only (byte-exact edit, CRLF preserved — read/write in binary or `newline=''`, else every line shows as changed). "Importance segments" (tbl_segment_flat) still keys on sensitivity because that table has no `importance_code_max`, only numeric `importance_max` — a proper fix there needs a numeric-range renderer, deferred.
- Non-regression guarantee: purely additive and side-effect-free — the seed `qgis/mesa.qgz` is read-only, the generator only ever writes a separate `qgis/mesa_results.qgz`, and a failure (missing seed, missing `tbl_flat`, no groups) logs and returns None without touching run status. Verified on the Uganda fixture: 24 layers across 8 groups, XML re-parses, all ids unique, every subset returns rows, Sensitivity/Importance clones are byte-identical to the seed renderer (with the documented attribute swap for Importance), and OWA carries the five `index_owa` filters. Importance renders uniformly class E there because the demo land-cover data is uniformly E on importance — a data property, not a renderer fault. **SUPERSEDED 2026-07-30: that last sentence was wrong.** The uniform class E was not a data property; `importance_code_max` was the letter E in every row of every project, because the single factors were banded on the sensitivity ranges. See "Single-factor columns banded on the product's scale" below. The renderer was fine; its input was not.

## Restore must place packaged qgis/ files; it silently dropped them (2026-07-22)

- Rule: `restore_backup_archive` (mesa.py) extracts members under `config.ini`, `input/`, `output/`, `secrets/`, the demo readme, **and `qgis/`**. A package (e.g. a mesa-server demo/export) that ships `qgis/mesa_results.qgz` needs it landed at `<workspace>/qgis/mesa_results.qgz`. Convention for producers: put the file at exactly `qgis/mesa_results.qgz` in the archive — restore matches on that prefix; a file at the zip root or under another path is ignored.
- Why: the extraction whitelist is an explicit allowlist of path prefixes, so anything outside it is dropped without warning. `qgis/` was absent, so a bundled results project vanished on restore. Unlike `input/` and `output/`, the restore does NOT rmtree `qgis/` first — that folder holds the install's shipped `mesa.qgz` template, which is not project data. So `qgis/` members overwrite in place: a packaged `mesa_results.qgz` lands, a packaged `mesa.qgz` would update the template, and anything the package omits is left untouched. Verified on a synthetic package: `qgis/mesa_results.qgz` placed, a pre-existing `qgis/mesa.qgz` preserved, `output/` replaced, `config.ini` restored.
- How to apply: when adding a new shippable folder to MESA, update BOTH sides — `create_backup_archive` (does it go into packages?) and the `restore_backup_archive` whitelist (does it come back out?). They are independent lists and it is easy to add one and forget the other. Desktop backups still do not bundle `qgis/` (the results project regenerates on the next Process run), so this fix is restore-only and asymmetric by design; revisit if desktop packages should carry the results project too.

## Opening old backups in a newer MESA: schema is stable, values are not (2026-07-23)

- Rule: `restore_backup_archive(base, zip, mode=..., stamp_version=...)` in mesa.py handles cross-version restore. `_do_restore` reads the archive's `mesa_version` (`_archive_mesa_version`, reusing the line-based `_read_config_mesa_version`), compares with `_version_is_older`, and if older offers **Re-import** (restore input/ + config, skip output/, stamp version → operator runs Process) or **Upgrade in place** (keep stored output/, stamp version). Input-only backups (`_archive_has_geoparquet_output` False) get re-import automatically — there is nothing to keep. Same-version restores are unchanged.
- Why: the task assumed output schema drift makes old backups "half-unusable". A real column diff of 5.0.3 / 5.3 / 5.5.0 fixtures against what 5.6.0 reads disproved that: for every table the old backup is a column *superset* of what the reader needs — no column 5.6.0 requires is missing (5.0.3 merely carries the removed `index_importance`/`index_sensitivity`, and old `tbl_stacked` has extra columns). Extra columns don't break reading. So schema migration is a near no-op for 5.3+; the genuine cross-version difference is **values** (this cycle's sensitivity_max/index_owa fixes), and only re-import (regenerating output from raw inputs) yields current-version-correct numbers. That is exactly the path mesa-server uses for its input-only exports. Hence: re-import is the substantive mechanism; "upgrade" is a light stamp + honest "these numbers predate fixes" message, not a column rewriter.
- How to apply: when adding a cross-version data path, DIFF real old fixtures before writing a migrator — the migration you assume you need may not exist. Old-version fixtures live in `D:/data/mesa_demodata` (5.0.3 in the repo's `test_mesa_backup_*.zip`, 5.3 `mesa_backup_2026-07-13_*.zip`, 5.5.0 `fixtures/mesa_5.5.0_uganda_*` + `exported/*`). Stamp the version by targeted line-rewrite (`_stamp_config_version`), never a configparser round-trip — config.ini uses `#` as hex-colour DATA and a plain parser corrupts it. Re-import must exclude output/ from the extract list AND rely on the existing input+output rmtree, so output/ ends empty.
- Non-regression guarantee: same-version restores take the unchanged `mode="as_is"` path (no dialog, no stamping). Verified on fixtures: reimport of a 5.3 backup left 0 output parquet files with 48 inputs restored and `mesa_version` stamped to 5.6.0; upgrade of a 5.5.0 backup kept 33 output parquet files and stamped 5.6.0. Residual: `tbl_seg_mv`/`tbl_lines`/`tbl_segments`/`tbl_project_info` couldn't be diffed against a true 5.6.0 tree (the repo output lacks them) — but no code touched their schema this cycle; confirm against a real 5.6.0 run when one exists.

## Progress map stuck as "already open" (2026-07-25)

- Rule: The processing "Progress map" subprocess (`_map_process_entry` in `code/processing_internal.py`) ends with `os._exit(0)` after `webview.start()` returns, so closing the window terminates the process at once.
- Why: `open_minimap_window()` gates re-opening solely on `_MAP_PROC.is_alive()` — no separate flag, no on-closed reset. The gate is one-sided and has no timeout, so if the map process lingers after the window is visually closed, the guard stays stuck on "Minimap is already open" until the whole processing window is closed. It could linger because the OSM tile proxy feeding the map is a `ThreadingHTTPServer` without `daemon_threads=True` (`code/mesa_osm_tiles.py`): the `serve_forever` thread is daemon, but each in-flight tile-request handler thread is NOT, and interpreter shutdown joins them — a slow/hung OSM fetch (likely right after a run, when the map was actively loading tiles) blocks exit. Reported symptom: cancel a run, close the map, start again, ask for the map → "already open" with no window present. `os._exit` skips the thread-join entirely; the `finally` above it already releases the proxy.
- How to apply: when a window's "is it open?" state is a one-sided liveness check on a child process/thread with no reset path, make the child exit deterministically (hard-exit on close) rather than trusting graceful teardown — especially when non-daemon worker threads (HTTP handlers, network fetches) can outlive the visible window. The deeper defense (not taken here to keep the fix minimal) is `server.daemon_threads = True` on the proxy.
- Non-regression guarantee: only the map subprocess's exit path changed; it always ran to process end after the window closed anyway. The `finally` that stops the OSM proxy still runs before `os._exit`. Normal open/close is unaffected; the fix only removes the lingering-after-close case.

## Workspace relocation broke helper lookup and the Maps window (2026-07-26)

- Rule: when the workspace and the install are separate folders (frozen builds since 5.6: workspace `<Documents>/MESA`, helpers in `<install>/tools/`), every path that reaches for a *shipped* file must be resolved against the install dir, and every child process must be told the *workspace* explicitly. `_find_helper_runner` (`code/processing_pipeline_run.py`) now also searches `<sys.executable>/tools|system/<stem>.exe`, and `open_combined_map()` (mesa.py) passes `--original_working_directory` like every other launcher.
- Why: a field report on an imported mesa-server dataset — "Classification is greyed out, and segmentation results never appear on the map". Neither was about the data. `_find_helper_runner` searched `base_dir/{tools,code,system}` plus `<sys.executable>.parent/<stem>.exe`; `tools/` was only ever tried relative to `base_dir`, which used to *be* the install dir. With `base_dir` now in Documents, all five candidates missed, so `detect_classification_processing` reported "Missing: segmentation_run helper" and disabled the stage checkbox — and `detect_tiles_processing` failed identically, silently. That second failure did real damage: with Data run and Tiles unavailable, the "stale tiles" cleanup (`plan.run_data and not plan.run_tiles`) deleted 15 imported `.mbtiles` the operator had no way to rebuild. Separately, `open_combined_map()` was the one launcher not passing the working dir, so `_infer_base_dir_from_cmd` returned None, `_launch_gui_process` fell back to `PROJECT_BASE`, and the Maps window opened the demo data shipped beside the exe (H3_R7/QDGC_L6) instead of the operator's project (H3_R8/QDGC_L8) — a wrong map, not an empty one, which is why it read as "results missing".
- How to apply: after moving a writable root, grep for every consumer of the *old* combined meaning — here `base_dir` silently meant both "where the data is" and "where the program is". Two smells worth their own check: a candidate list where the install-relative layout (`tools/`) is only expressed relative to a variable that no longer points at the install, and a launcher call that differs from its siblings by a missing argument. Also: an availability probe that disables a stage must not leave a destructive cleanup enabled on the same condition — the tiles wipe assumes "unchecked" means the operator chose to skip, never "the helper could not be found".
- Non-regression guarantee: both changes are additive. The new `_find_helper_runner` candidates are appended after the existing ones, so any layout that resolved before resolves to the same path; they are `None` when not frozen. Passing `--original_working_directory` to combined_map makes it match the other eleven launchers, and in the old single-folder layout the argument equals the `PROJECT_BASE` fallback it replaces. Not fixed here, deliberately: the mbtiles wipe still fires when the tiles helper is missing, and the mac frozen layout (`system/<name>.app/...`) is still not covered by the exe-relative candidates.

## Parameter workbooks must join on name_original, not id (2026-07-28)

- Rule: an asset-group `id` is meaningful only inside one project's `tbl_asset_group`. Join parameter workbooks (`vulnerability` sheet) on `name_original`, matched exactly — whitespace stripped, case PRESERVED — and keep `id` only as a fallback for a legacy row that carries no name. Report unmatched rows in both directions; refuse values outside the valid scale rather than clamping them.
- Why: `_apply_vulnerability_from_df` merged on `id` when both sides had one. The moment a workbook is sorted, reused, or comes from another extract, its ids point at different layers, and the merge applied it in silence. Measured on Albertine Graben: 33 of 35 ids disagreed between a package's import order (`Land_Condition_Moderate=1`) and an alphabetical workbook (`Archaelogical_sites=1`); only two coincided, by chance. The same mechanism set Coral/Algae to 1/1 instead of 5/5 in the Mombasa project — the operator ran the Excel import, one row failed to match, and `sanitize_vulnerability` clipped the untouched 0 up to 1, so the most sensitive habitat in the dataset was published as the least. Case must not be folded: two layers differing only in case are two layers.
- How to apply: whenever a key crosses a project boundary — a workbook, a package, an export — ask what that key is stable *relative to*. Import order is not an identity. The paired export change is mandatory, not cosmetic: desktop seeds `importance = susceptibility = 0` at asset import, and mesa-server's reader refuses out-of-scale values, so exporting the seeded 0 makes the workbook unreadable there. Export blank for "not assessed". Mirrors mesa-server `app/param_io.py` (`_strip_name`, `join_valuations`, `read_vulnerability_xlsx`).
- Non-regression guarantee: verified against mesa-server's own acceptance test on the real 30-asset project — shuffling the `id` column now yields an identical import, which it did not before. Dropping the `id` column entirely is also identical; dropping `name_original` falls back to id and still values 30/30.

## Running MESA from source makes the repo the workspace (2026-07-28)

- Rule: when not frozen, `_resolve_working_dir()` returns `PROJECT_BASE` — the repo itself. Restore and "Clear generated data" therefore act on `d:\code\mesa`, not on `<Documents>\MESA`. Before running either from a source checkout, know which workspace you are pointed at.
- Why: a restore of `Elvegrisen_260726_1532.zip` from a source run replaced the repo's `input/` and `output/` at 17:51. Three tracked `readme.txt` placeholders vanished and the repo's sample assets were swapped for the package's. They were not in the recycle bin and never would be: `restore_backup_archive` calls `shutil.rmtree(folder, ignore_errors=True)` on `input` and `output`, which unlinks at filesystem level. Only the tracked files were recoverable (`git restore input/`); anything untracked was gone. The repo's `tbl_flat` and `tbl_stacked` are still that package's, computed by MESA 5.5.0 — which is why a fresh flatten differs from the stored file on ~2% of sensitivity codes, unrelated to any current change.
- How to apply: check `log.txt` for `base_dir=` before trusting where a source run wrote. If the repo's `output/` is a restored project rather than a generated one, say so in any measurement taken from it — otherwise a version difference reads as a regression.

## Watchdogs must not sum a metric over a changing process set (2026-07-28)

- Rule: when watching a worker pool, compare CPU time per PID across two samples and count only PIDs present in both. Never sum accumulated counters over the whole set: a worker that exits between samples takes its total with it and the delta goes negative.
- Why: three false alarms in one run, all self-inflicted, during a 25-hour mosaic. (1) A watchdog on the parent PID reported "CPU fell to 4% — it is swapping" at the exact moment the parent handed work to children and became a coordinator; the run was healthy. (2) A summed-CPU watchdog reported `-973s in 120s` when a worker finished mid-window. (3) A log-staleness watchdog with a 20-minute threshold fired on a merge that legitimately took 2h29m. Each pulled the operator into alarm over a run that was fine, which is its own cost.
- How to apply: pick the signal the work itself emits. The mosaic logs a line per completed merge, so log-file mtime with a threshold above the longest known merge was the only detector that never lied. Metrics derived from the process table are a fallback, and when used must survive processes appearing and disappearing. Also: a long silence is not evidence of a hang when the phase has no progress callbacks — verify with CPU before concluding, and verify per-PID.

## The mosaic pre-flight gate underestimates by an order of magnitude (2026-07-28)

- Rule: `mosaic_preflight_gb_per_million_assets` (default 7.0) scales the memory estimate on asset COUNT. Peak memory is driven by VERTEX count. On vertex-dense data the gate passes a job it should refuse. Do not read a green pre-flight as headroom.
- Why: Albertine Graben, 30 shapefile layers, 980,418 assets. Estimated peak `(980418/1e6) x 7.0 = 6.9 GB` against a budget of 63 GB — passed with a factor-of-nine margin. Measured peak: **85.65 GB**, with free RAM down to 2.35 GB. The tell was in the data all along: 831 MB of geometry over 980,418 polygons is ~964 bytes per polygon, and a per-column measurement shows geometry is 92% of that table against 8.3 bytes for the integer id. On the 32 GB server this job was meant for, the budget would have been ~22 GB and the estimate still 6.9 GB — the gate would have waved it through and let it swap-die, which is the opposite of its purpose.
- How to apply: when an estimator's independent variable is a row count, check whether the cost is actually per-row or per-byte. For geometry work it is almost never per-row. A cheap improvement without changing the config contract is to scale on the parquet size of `tbl_asset_object` rather than its row count. Until then, treat the gate as a floor, not a ceiling, and check geometry bytes-per-row before starting a large mosaic.

## Single-factor columns banded on the product's scale (2026-07-30)

- Rule: `[A]..[E]` in config band SENSITIVITY, which is importance x susceptibility and runs 1..25. Importance and susceptibility are single factors on `valid_input` (1..5) and need their own bands — `derive_value_class_ranges` (`code/processing_internal.py:1148`). Applying the sensitivity bands to a factor puts every value inside E's `1-5` range.
- Why: `importance_code_*` and `susceptibility_code_*` were the letter `E` in every row of every project — verified on real output, 2,722 of 2,722 rows in one and all 8,480 in another. Eight of `tbl_flat`'s 27 columns were constant and meaningless. They are not decorative: `qgis_results_project` keys an A–E rule renderer on `importance_code_max` (`_IMP_ATTR`), the shipped `qgis/mesa.qgz` references it 39 times and `susceptibility_code_max` 24 times, and Maps shows "Importance code" in the cell popup. All of it had been rendering one class for everything. This supersedes the closing sentence of "Generated per-geocode QGIS results project", which attributed the uniform class E to a data property.
- How to apply: when a derived quantity and its inputs share a classification vocabulary, check that they share a *scale* before reusing the bands. The banding cuts the project's own `valid_input` over the same letters worst-first, so 5 → A and 1 → E, and returns them in the config's A-first order — which decides the winner if bands ever overlap, since `map_num_to_code` returns the first match. Two rough edges are known and deliberate: an odd scale length puts the remainder on the last letter (1..7 gives A = 5-7 while B–E get one value each), and a scale shorter than the letter set omits the top letters entirely (1..3 yields only C, D, E). A `valid_input` containing 0 is incoherent with the sensitivity bands — the factor gets a valid letter while its product falls outside every band — and is not yet rejected.
- Non-regression guarantee: `sensitivity` keeps the config bands and is untouched — `_flatten_worker` over a real `tbl_stacked` partition before and after gives 0 differences across 2,723 cells on every sensitivity, min/max and count column. Existing `tbl_flat` files are not corrected retroactively; they carry the constant E until Process is run again.

## Unassessed values must not be clipped into the lowest bin (2026-07-30)

- Rule: `_compute_owa_counts_from_stacked` excludes sensitivity outside `min_score..max_score` from the histogram instead of clipping it in. A `0` is "not assessed" — the value asset import seeds for an unvalued group — not a real lowest-bin observation.
- Why: the clip turned every unvalued row into an `owa_n1` count, so each cell's `owa_n1` equalled its overlap count and `index_owa`'s lexicographic ranking ordered cells by how many assets touched them while presenting the result as a sensitivity index. On the Mombasa project every one of 37,184 stacked rows has sensitivity 0, yet `index_owa` spread 17..100 across 8,480 cells. The A–E code column was honest about the same input — null everywhere, because 0 falls outside every band — so one column admitted the data was missing while the other manufactured a plausible ranking from it. That asymmetry is the thing to notice: a fabricated number is worse than a null, because nothing downstream can tell it apart from a real one.
- How to apply: `clip()` on an input scale is almost always wrong where the scale has a meaning below its minimum. Ask what the out-of-range value means before folding it in. The count of dropped rows is logged, so an unassessed project now says so and yields `index_owa` 0 — which is what "nothing to rank" should look like.
- Non-regression guarantee: a no-op wherever every sensitivity is validly 1..25, which is every properly valued project. mesa-server took the same exclusion on 2026-07-30, in `worker/build_flat.sql`'s `owa_n*` counts, as the one deliberate exception to the 5.5.0 parity window that runs to 2026-08-04.

## A test that reads the repo's live project data is not a test (2026-07-30)

- Rule: `_flatten_worker` backfills from `tbl_asset_group` via `_get_asset_group_lookup()`, which resolves `gpq_dir()` from the working directory. Any test touching it must prime `pi._ASSET_GROUP_LOOKUP` with an empty frame, or it reads whatever project is sitting in `output/geoparquet`.
- Why: `test_flatten_worker_preserves_unique_asset_lists_and_scores` failed with `sensitivity_code_max == 'E'` on a row whose sensitivity is 25 — a value matching neither the fixture nor the ranges. The fixture's `ref_asset_group` values (10, 20, 30) collide with real ids in the repo's restored project, where id 10 is "Sand mining" with `sensitivity_code = E`, so the asset group's code was backfilled over the row's own. Considerable time went into hunting a selection bug in `_select_extreme_local` that does not exist; the helper is correct in isolation. It also explains why the suite went green in `73b3694` and red again with no code change in between: a restore on 2026-07-27 replaced `output/geoparquet` wholesale.
- How to apply: when a test fails with a value that appears in neither the fixture nor the expectation, suspect the environment before the logic — something is reading state the test did not set. Grep the unit under test for path resolution that starts from the working directory. `pytest tests/ -q` is the documented pre-release gate; it is not in CI, so it only protects a release if somebody runs it.
- Non-regression guarantee: isolating the lookup changed no production path. The suite is green at 4 passed, and its runtime fell from 5.66s to 1.18s once it stopped reading project data from disk.

## 3D landscape proportions follow the cell, not the scene (2026-08-05)

- Rule: `_landscape_max_height` in `qgis_results_project.py` caps the tallest column at `_LANDSCAPE_CELL_ASPECT` (4) times the grid cell width, computed per layer from the grid level. Height derived from the scene span alone is only correct for the coarsest grid in the project.
- Why: the height was computed once, outside the per-group loop, as 6% of the dataset span — 1733 m for a 28.9 km scene — and reused for every 3D view. Cell width across those views varies by a factor of 20, so QDGC_L11's 54 m cells got 1733 m columns: 32:1, and H3_R10 11:1. At that aspect a column is a pipe, its top face never turns toward the camera, and at scene distance the cell is under a pixel wide, so only the lit side walls register. The report was "hexagons look like walls without a roof". The geometry was never at fault — the cells are clean closed polygons and `rendered-facade="3"` (Walls|Roof) is correct in both QGIS 3 and 4. Cell width is derived from the level rather than measured (H3 edge = 1107.7 km / √7^r, QDGC = 2^-n degrees), so nothing reads geometry in the parent process.
- How to apply: whenever a visual property is scaled off the dataset extent, check it against the size of the feature it is drawn on. Extent-relative scaling silently assumes one feature size per project, and a multi-resolution grid breaks that assumption. Same class of check for symbol sizes, label offsets and buffer widths.
- Non-regression guarantee: the cap only ever lowers a column. The coarsest grid, whose cells are wide enough that the span still governs, is unchanged — H3_R8 stayed at 1733 m.
- Superseded in part (2026-11-29): all heights are three times these, the cap is 12 times the cell width, and a rendered fine grid at that ratio reads well. See "Light in the 3D views".

## Transparency in a 3D symbol is a render-pass decision, not a colour tweak (2026-08-05)

- Rule: treat `opacity` on a 3D phong material as a setting with a rendering cost, not a shade. It is now a named constant (`_LANDSCAPE_OPACITY`, 0.93) in `qgis_results_project.py` so it can be dialled back to 1 in one place if the columns start reading as hollow.
- Why: QGIS' forward render view has a dedicated transparent-objects pass whose render states include `QNoDepthMask` — geometry in that pass is drawn without depth writes, so faces blend in submission order and near faces stop occluding far ones. The first version of this generator carried `opacity="0.99"`, which is visually indistinguishable from opaque but semantically not opaque. It was suspected of causing the hollow-tube appearance, and that suspicion was written up here as fact; checking the QGIS source afterwards found the pass and its states but *no* code putting vector symbol entities into the transparent layer, so the mechanism is unconfirmed for polygon 3D symbols. The hollow look was fully explained by the aspect ratio (see the entry above) and 0.93 was added deliberately afterwards, at the user's request, with no return of the symptom.
- How to apply: when a near-opaque value shows up in generated style XML, ask whether the engine branches on `< 1` rather than on the visible difference — the answer decides which pass the geometry lands in. And when a plausible mechanism is inferred rather than read from the source, say which one it is before it hardens into a rule; this entry was corrected within the same session for exactly that. **SUPERSEDED 2026-11-13: the routing does exist** — `Qgs3DMapScene::finalizeNewEntity` puts any entity with opacity != 1 into the transparent layer; the 2026-08-05 source check missed it. See "Transparent 3D materials lose their roofs". `_LANDSCAPE_OPACITY` is now 1.

## Outsized mosaic cells in 3D (2026-08-05)

- Rule: `basic_mosaic` cells past `_OUTSIZED_CELL_AREA_MULTIPLE` (100) times the group's median area render at `_OUTSIZED_OPACITY` in the generated 3D landscapes, keeping their height. The threshold is per group and computed from `area_m2`, so a regular grid never trips it.
- Why: the mosaic is cut from the asset footprints, so its cells inherit their size distribution. In the Kampala demo the median cell is 1,215 m² and the largest is 186 km² — 153,000× the median and 34% of the mosaic's whole area. Extruded to the A-class height it roofed over the entire scene: the 3D view showed one flat red plate with the fine structure hidden underneath. Measured across the same project, every H3 and QDGC group has max/median = 1.0, which is the point — a cap that is meaningless for a regular grid is exactly what an irregular one needs. Filtering the big cells out instead was considered and rejected: cells above the threshold are only 435 of 26,975 but carry 76% of the mosaic's area, so dropping them guts the map rather than tidying it.
- How to apply: when a per-feature visual encoding meets a layer whose features vary in size by orders of magnitude, check the max/median ratio before assuming one setting fits the layer. `area_m2` is already in `tbl_flat`, so this costs one more streamed column, no geometry.
- Caveat, not yet closed: whether QGIS honours sub-1 opacity for these entities is unverified — the transparent render pass exists but no code was found routing vector symbol entities into it (see the entry above). If the outsized cells still render solid in QGIS, the fallback is to exclude them from the 3D layers with the same threshold. **SUPERSEDED 2026-11-13:** sub-1 opacity does take effect, but through a pass that ruins column roofs (see "Transparent 3D materials lose their roofs"), so outsized cells are no longer glass: they keep their colour and become low opaque slabs (`_OUTSIZED_HEIGHT_RATIO`, 4% of the ceiling).

## A swallowed read is a delete (2026-08-06)

- Rule: never turn a failed read of a table into an empty frame when the caller writes that table back. `_load_existing_geocode_groups` in `geocode_manage.py` raises instead, and `_rewrite_geocode_objects` raises rather than writing a partial table.
- Why: `_load_existing_geocodes` caught every exception from `gpd.read_parquet(tbl_geocode_object)` and returned an empty GeoDataFrame. `_merge_and_write_geocodes` then concatenated the new grid objects onto nothing and wrote the result, so generating H3/QDGC levels silently deleted 17,853,399 basic_mosaic faces while leaving the group row in `tbl_geocode_group`. The project therefore looked like it had `basic_mosaic` registered and processing ran without it. Nothing was logged, because the swallow was the whole error path. The code dated from 2026-05-06 and had not changed: what was new was a mosaic large enough for the read to fail.
- How to apply: when reviewing a `try/except` around a read, ask what the caller does with the fallback value. A fallback that is written back is a delete with extra steps. The rule is narrower than "do not catch broadly" - catching is fine where the value is only displayed.
- Non-regression guarantee: the group table's own read is unchanged for the case that matters, a project with no geocodes yet, which is handled by the `exists()` check rather than the exception path.

## Merging geocode objects (2026-08-06)

- Rule: `tbl_geocode_object` is merged by streaming row groups through pyarrow, never by loading it into geopandas. `_rewrite_geocode_objects` drops whole groups with an Arrow filter and appends the new objects, leaving geometry as the WKB it already is on disk.
- Why: decoding the table into shapely costs 1,269 bytes a row, measured on the Albertine Graben project - 23 GB for 19.4 million rows, before `pd.concat` copies it again. The machine has 127 GB but had 64 GB free while a mosaic build was running. Streaming the same merge, adding 250,000 objects to the real 2.3 GB table, took 15 s at a peak of 0.50 GB.
- How to apply: this is the same class as the pipeline's parent-side reads, and the same question applies anywhere in the desktop code that touches `tbl_geocode_object`, `tbl_stacked` or `tbl_flat`: does this need geometry as objects, or only as bytes to copy? Row group streaming keeps the cost proportional to the row group.
- Non-regression guarantee: writing order changed so objects commit before groups. A failure now leaves both tables as they were, where before it could leave a group listed with no cells.

## tbl_stacked carries no geometry (2026-08-08)

- Rule: `tbl_stacked` stores only (cell x asset object)-grained columns — the `STACKED_COLUMNS` contract in `processing_internal.py`. Geometry and `area_m2` are cell-grained and live in `tbl_geocode_object` / `tbl_flat`; `id_x`, `id_y`, `attributes` and `asset_group_name` are asset-grained. Readers use `_read_stacked_partition` (pyarrow, column-projected), never `gpd.read_parquet`.
- Why: the table has one row per (cell, asset), so a cell-grained column is stored once per asset that touches that cell. Measured on a live run here, geometry was 71.6% of a 15.5-million-row partition set; mesa-server measured 83% on a 94-million-row package where `tbl_stacked` alone was 30.41 GB against 2.15 GB for the same geometry stored once in `tbl_geocode_object`. One basic_mosaic cell had a 2,074,845-byte WKB repeated across thousands of rows. Flatten made the waste explicit: it read all 94 million geometries and kept 18 million by `drop_duplicates(subset=["code"])` — a de-duplication of something that should never have been duplicated. Three desktop consumers touched the column and none of them needed it per row: flatten (de-dup), the retired backfill stage (rewrote every partition, geometry included, to add 8 bytes a row), and the polygon analysis (clipping the *cell* geometry once per asset). The classification path already read the table geometry-free through pyarrow and joined geometry at render time — that stage was the working proof, and the rest now follows it.
- How to apply: before adding a column to a table, name the table's grain out loud and check the column matches it. If the value is constant across a group of rows, it belongs in the table keyed by that group. The same question applies to `tbl_flat` (grain: cell) and to any new per-pair table.
- Consequence: the Backfill stage is gone, not deprecated — with it the `backfill_max_workers` key, its auto_tune deriver, the GUI checkbox and `--no-backfill`. A script that still passes that flag now fails on an unknown argument, which is the intended signal.
- Non-regression guarantee: `tbl_flat` is unchanged. A/B against HEAD on a synthetic project with overlapping polygons, a point asset and empty cells produced identical values in all 27 columns including geometry, and the analysis outputs matched on every column except the per-run uuids and timestamp. `tbl_stacked`'s retained columns are row-for-row identical; only the dropped ones differ.
- Join key: geometry is joined on (`name_gis_geocodegroup`, `code`), never `code` alone. `_ensure_unique_geocode_codes` in `geocode_manage.py` only enforces uniqueness within one import batch, and H3, QDGC and the basic mosaic are generated on separate paths — the old `drop_duplicates(subset=["code"])` assumed a global uniqueness nothing guarantees.

## GeoParquet metadata lives in two places (2026-08-08)

- Rule: a writer that assembles its own Arrow schema must write the schema-level `geo` header itself. `GeoDataFrame.to_arrow()` gives you per-field geoarrow extension metadata, which is *not* what `gpd.read_parquet` looks for. `_geoparquet_header` in `geocode_manage.py` supplies it; `mesa_shared.read_geoparquet` recovers files written before that fix.
- Why: `_rewrite_geocode_objects` streams row groups through pyarrow and builds its output schema from `existing.schema_arrow if existing is not None else new_table.schema`. With no existing file — any project generating geocodes from scratch — the base schema came from `to_arrow()` and carried no `geo` key, so `_geo_metadata_extended` had nothing to widen and returned metadata without it. The written `tbl_geocode_object.parquet` was then plain Parquet with WKB bytes: complete, readable through Arrow, and rejected outright by `gpd.read_parquet`. It surfaced far from the cause. `read_parquet_or_empty` caught "Missing geo metadata" and returned a GeoDataFrame with `geometry=None`, and the next line's `geocodes.crs` raised "The CRS attribute of a GeoDataFrame without an active geometry column is not defined" — an error that names neither the file nor the metadata. Measured on the affected project: 29,682 cells, every geometry intact, CRS EPSG:4326 present in the field metadata the whole time.
- How to apply: when a write path stops going through `gdf.to_parquet` for performance, check the round trip, not just the row count — `pq.ParquetFile(p).schema_arrow.metadata` must contain `b"geo"`. And when a reader's exception handler substitutes a value, ask what the *caller* does next: a GeoDataFrame with no active geometry column passes every `isinstance` check and fails at the first `.crs`. This is the second incident from the same streaming-merge change; see "A swallowed read is a delete" (2026-08-06).
- Non-regression guarantee: `read_geoparquet` tries `gpd.read_parquet` first and only falls back on the specific "Missing geo metadata" message, so correct files take the same path as before. Files already on disk need no regeneration — verified by running intersect + flatten against the affected project.

## Tile projection is the hot loop, and it must be batched (2026-08-08)

- Rule: project a tile's candidate vertices in ONE `project_lonlat` call over the concatenated rings, never ring by ring. numpy's per-call overhead decides this at MESA's geometry sizes; `decimate_ring` stays a Python loop but only runs for the rings two vectorised screens cannot resolve.
- Why: `ring_lonlat_to_pixels` called `lonlat_to_tile_px` per vertex, doing `math.radians/tan/cos/log` in Python — measured 0.78 us a vertex against 0.041 us vectorised, over 1,027,039 vertices for 26,975 basic_mosaic cells, repeated for every zoom and every layer. The first fix vectorised *per ring* and delivered 1.1x, because the average cell is 38 vertices and numpy call overhead swallowed the gain. Batched across the whole tile it measured 3.1x on the render core (55.2 -> 18.0 us per cell) and cut the end-to-end tile stage from 63.3 s to 37.3 s on a 28,674-cell project.
- How to apply: before vectorising anything, check the size of the array the vectorised call will actually receive at run time, not the size in the benchmark. A benchmark that batches 153,651 vertices when production batches 38 measures the wrong thing, and it will report a speedup that does not exist.
- Non-regression guarantee: verified path-identical against the pre-change implementation over 26,984 rings at z6, z9 and z11 on two geocode groups — 0 mismatches, including which rings are skipped entirely.

## Painter order decides the pixel, so make it mean something (2026-08-08)

- Rule: a tile's candidates are drawn in ascending value order, so the highest value wins a contested pixel. The key is `_G_ORDER_BY_MODE`, separate from the colour value, because the sensitivity layer colours from a category code whose alphabetical order (A..E) runs *opposite* to severity — ordering by that would hand the pixel to the least sensitive cell.
- Why: one coarse-zoom pixel can cover hundreds of cells, and PIL's polygon fill is last-writer-wins, so the output depended on the order the spatial index happened to return candidates in. Replacing the per-tile `sindex.intersection` with vectorised bbox arithmetic changed that order and moved 1.32% of all pixels — with provably identical candidate *sets* (41 of 41 tiles, nothing lost, nothing gained). That measurement is the argument: an output that changes when the iteration order changes was never determinate.
- How to apply: whenever several features can land on one pixel or one cell, name the aggregation rule explicitly. "Whatever came last" is a rule too, just an unstated one.
- Non-regression guarantee: `--no-max-aggregate` restores index-order drawing.

## Benchmark the encoder on real output, not a synthetic frame (2026-08-08)

- Rule: tiles are written with `compress_level=6` and no palettisation. `optimize=True` cost 1.99 ms a tile against 0.67 ms to save 6.5% of the bytes.
- Why: palettising looked like a large win — 2.5 KB against 4.3 KB at a fifth of the time — on a synthetic tile covered in overlapping rectangles. Real MESA tiles are mostly transparent, and RGBA plus PNG's filters compress long transparent runs better than an index plane plus a palette and a tRNS chunk: measured over 195 real tiles, palettising was 3.53 ms and *larger*. The exact-palette machinery was written, measured, and deleted.
- How to apply: when a codec change is on the table, measure it on output the program actually produced. Synthetic inputs get the density wrong, and density is what compression responds to.

## A component speed-up is not a program speed-up until the program is timed (2026-08-09)

- Rule: measure the whole stage before claiming it got faster. A per-row or per-call improvement is a claim about that row or call; whether it reaches the wall clock depends on what fraction of the stage it was, and that fraction is usually smaller than it feels while optimising it.
- Why: three times in one session a component benchmark predicted an end-to-end result it did not deliver. Vectorising the tile projection per ring measured 19x per vertex and delivered 1.1x, because production batches 38 vertices and numpy call overhead ate it. Palettised PNG measured 5x faster and 40% smaller on a synthetic dense tile and came out slower and larger on real, mostly-transparent ones. And removing the geometry from `tbl_stacked` — with a measured 13.5x on the flatten read and 17.4x on the intersect write — moved a full data run from 505.0 s to 495.5 s, which is noise: flatten is 5.3 s in total and dominated by process spawn, while intersect is dominated by an sjoin and a boundary filter that were never touched. The same change made the table 92.8% smaller, which is the real result and a different axis entirely.
- How to apply: before writing a speed claim into a changelog, a commit message or a letter to another project, run the stage both ways on the same input and quote that. If only the component was measured, say which component. "The read is 13.5x faster" and "processing is 13.5x faster" are different sentences and only one of them was measured.
- Non-regression guarantee: none needed — this is about what gets claimed, not about behaviour. The component measurements all stand; they simply scale with data, and on a small project there is not enough data for them to surface.

## The map view is operator state; do not reset it on a change that does not move the data (2026-08-09)

- Rule: `fitBounds` belongs to the moment the view would otherwise be meaningless — the first layer shown, or a switch to data that lies somewhere else. `showResLayer` in `combined_map.py` tracks `resFitGroup` and refits only when the geocode group changes *and* the current centre falls outside the new bounds.
- Why: the Overview tab refit on every call, so switching Sensitivity to Importance threw away wherever the operator had navigated to — which defeats the purpose of the tab, since comparing layers over one area is what it is for. Three of the four call paths were switches that do not move the data at all: the layer-type radios, the geocode-group dropdown re-selecting the same group, and the master "geocode layer" checkbox, which reset the view every time it was toggled off and back on.
- How to apply: before calling a camera-moving function, ask what the operator did to trigger it. If the answer is "changed how the same place is drawn", the camera should not move. Every tab now goes through one `frameMap(key, bounds, keepView)`; if a seventh call site appears, it goes through that too.
- Non-regression guarantee: the first layer shown still fits, and switching to a geocode group whose extent does not contain the current centre still fits, so an operator cannot end up staring at an empty map.
- Extended the same day: the stale comment in `showClassTiles` turned out to be the tail of a real regression, not an oversight — see the entry below.

## A stale comment is evidence of a regression, not of sloppiness (2026-08-09)

- Rule: when a comment describes behaviour the code beside it does not have, treat it as a report that the behaviour was removed, and go find the commit. `git log -S` on the condition the comment mentions costs a minute and names the change.
- Why: `showClassTiles` carried "When linked, keep the synced view from the previous tab; only auto-fit when unlinked" directly above a `fitBounds` that ran unconditionally. It was noticed and set aside as a curiosity. It was in fact the tail of `d88d280` (2026-07-23, "always zoom to layer data, and size the map before the first fit"), which rewrote six sites from `if(linking){ syncFrom(x) } else { fitBounds() }` to `fitBounds(); if(linking){ syncFrom(x) }`. The commit fixed something real — a `fitBounds` against a not-yet-sized map picks the wrong zoom, which is why it added `invalidateSize()` — but it disabled "Link zoom & pan" as collateral, four days after `4a3a3ec`-era work had deliberately added the linked-view behaviour. The comment was the only trace left, and the operator reported the loss two weeks later.
- How to apply: a comment that contradicts its code is a free bug report. Do not tidy it away to match the code; find out which of the two is wrong. And when a fix rewrites the same expression at five or six sites, that is the moment to extract one function — six copies is how half of them keep an old rule while the rest get a new one.
- Non-regression guarantee: the `invalidateSize()` calls that commit added are all kept, and the first framing still always fits, so the problem it solved does not come back.

## macOS helpers are re-execs, not files on disk (2026-08-25)

- Rule: never resolve a helper on frozen macOS by looking for `<stem>.py` / `<stem>.exe`. Go through `_helper_argv()` in `processing_pipeline_run.py`, which returns `[sys.executable, "--run-helper", stem]` when `sys.platform == "darwin"` and `sys.frozen`.
- Why: the .app ships one binary that re-execs itself per helper (`mesa.py _maybe_run_helper`), so no per-helper file exists next to it. `_find_helper_runner` only knew the Windows layouts (`tools/<stem>.exe`, `<stem>.py`), so on macOS it returned nothing and both helper-backed stages died at the gate: Tiles raised "Missing tiles_create_raster helper" and Classification "Missing segmentation_run helper". Nothing crashed and the data stages ran, so a full Process pass looked successful while `output/mbtiles` stayed empty — which surfaces in the Maps window as an Overview tab with an empty geocode-group dropdown and no layer but Line segments, since `mbtiles_catalog()` scans that folder. Reported against the 5.6.0 macOS build.
- How to apply: any new stage that shells out to a sibling helper gets its argv from `_helper_argv`, not from a path search. When a macOS build reports a feature "missing" that works from source, check the helper-resolution path before the feature itself.
- Non-regression guarantee: the branch is guarded on frozen-and-darwin; the source and Windows paths still go through `_find_helper_runner` unchanged.

## --run-helper must own __main__ (2026-08-25)

- Rule: `_maybe_run_helper` runs the helper with `runpy.run_module(name, run_name="__main__", alter_sys=True)`. The `alter_sys` argument is load-bearing, not cosmetic.
- Why: without it runpy executes the helper's code under the name `__main__` but leaves `sys.modules["__main__"]` pointing at mesa.py. Any helper that opens a spawn `Pool` then fails to pickle its own module-level callables — `tiles_create_raster` died with `PicklingError: Can't pickle <function _worker_init>: it's not found as __main__._worker_init` the moment it built its worker pool. `alter_sys=True` installs the helper as the real `__main__` for the duration, so pickling resolves and the spawned children re-create it from `__spec__.name`. Verified end to end on an isolated workspace: 5 mbtiles built with `--procs 3`.
- How to apply: applies to every helper reachable through `--run-helper`, so treat spawn-based multiprocessing as the default assumption for new ones. Symptom to recognise: a pickling error naming a function that plainly exists in the running module.

## One report run at a time (2026-09-16)

- Rule: a long GUI job that writes to fixed paths must claim an exclusive slot before it starts, and the button that starts it must go insensitive until it finishes. `report_generate.py` takes `_report_run_lock`/`_report_running` in `_spawn_report()` and releases it in `_run_report_guarded`'s `finally`.
- Why: an operator pressed "Create report" twice, eight seconds apart (11:48:08 and 11:48:16). Nothing stopped the second click, so two daemon threads rendered the same report in parallel — visible in log.txt as every line doubled, with the two runs diverging on the numbers ("130 cached, 24 fetched" against "133 cached, 21 fetched" for the same basemap). They shared the scratch files in `output/tmp/` and then both composed into `MESA-report_2026-09-16_1155.docx`, because the name is stamped to the minute. The interleaved writes produced a zip whose local headers came from one run and whose compressed streams came from the other: 26 of 41 entries failed CRC, 22 would not inflate at all, and Word refused the file. Eight minutes of rendering, unrecoverable — a salvage attempt got `word/document.xml` out intact and nothing else.
- How to apply: when adding or reviewing a button that starts a background render, check three things — is a second press refused, does the output path collide if two runs land in the same minute, and do the scratch files in `output/tmp/` carry a per-run identity. A corrupt output is the failure mode here, not a lost race: the loser does not simply lose, both writers destroy the file.
- Non-regression guarantee: a single run behaves exactly as before, the filename keeps its `MESA-report_YYYY-MM-DD_HHMM.docx` form, and the `_2`, `_3` suffix only appears when that exact name is already on disk.

## Generated geocode names are zero-padded (2026-09-16)

- Rule: name generated grids through `h3_group_name()` / `qdgc_group_name()` in `mesa_shared.py` (`H3_R07`, `QDGC_L06`), never with an inline f-string. Anything that picks "the first" group by sorting relies on the padding.
- Why: the unpadded names sorted as text, so `H3_R10` came before `H3_R7` in the report's map selection and the maps. The same order silently inverted `choose_primary_geocode`: its docstring promised the coarsest H3 grid as the fallback when `basic_mosaic` is absent, and with R6 and R10 present it returned R10 — the finest and most expensive grid. The docstring described intent; nothing tested it. The group name is a join key (`name_gis_geocodegroup`), so the rename needed a migration, not just a new f-string: without one, regenerating a level writes `H3_R07` beside the old `H3_R7`, because generation replaces groups by name.
- How to apply: `migrate_geocode_group_names()` runs at startup, after every restore and before H3/QDGC generation. It is gated on a cheap check (the group table's names, two directory listings, config.ini) and rewrites `tbl_geocode_group` last, so that table is the marker — an interrupted run leaves the gate open and finishes next time. When adding a table, file or config key that stores a grid name, check the migration reaches it: whole-value string columns anywhere under geoparquet are covered, group-named files only in `tbl_segmentation/` and `output/mbtiles/`, free text only in config.ini values (`tbl_settings` was removed 2026-11-04). A name embedded inside a longer value is deliberately not touched.
- Non-regression guarantee: run on a copy of a real 5.6 workspace (11 groups, 69 MBTiles), 24 tables compared equal before and after once legacy names are mapped — row counts, every other column, and the schema-level `geo` header — in 0.50 s. H3 cell indexes and QDGC cell codes are unchanged; only the label is MESA's.

## px font sizes make QFont.pointSize() -1 (2026-09-23)

- Rule: sizing every widget in px is a deliberate choice and stays — but it means `QFont.pointSize()` returns `-1` app-wide, so Qt's own relative font scaling emits `QFont::setPointSize: Point size <= 0 (-1)`. `ui_style.install_font_warning_filter()` drops that one message; do not chase it as a bug, and do not silence anything else with it.
- Why: `ASSET_STYLESHEET` and `MESA_STYLESHEET` both set `font-size: 11px`, and a QSS px size sets the font's *pixel* size, leaving point size undefined (-1). Wherever Qt scales a font relatively — combo-box and menu popups do, on Windows and macOS alike — it multiplies that -1 and hands the result back to `setPointSize`/`setPointSizeF`. Qt rejects it and changes nothing: verified that a `QFont` with `pixelSize=11` still reports `pixelSize=11` after `setPointSize(-1)`, so the px size stands and nothing renders wrong. Reproduced offscreen with the shared stylesheet alone (three warnings, from a `QComboBox` popup and a `QMenu`); MESA's own code never calls `setPointSize` at all.
- How to apply: when this message reappears, check it is still only this cause before widening the filter — the handler chains to the previous one, so every other Qt warning (including `QFontDatabase` complaints) still reaches stderr. Converting the stylesheets from px to pt would remove the cause, but changes text size in every window and interacts with per-platform DPI scaling; that is a deliberate visual change, not a warning fix.
- Non-regression guarantee: no font, size or stylesheet value changed — the filter only suppresses a log line, and is installed from `apply_shared_stylesheet()` so helper windows and the main window get identical behaviour on both platforms.

## tbl_asset_group must stay GeoParquet (2026-09-23)

- Rule: never write `tbl_asset_group.parquet` from a plain pandas DataFrame. `asset_manage.save_asset_group_df()` now forces every write through `_as_geodataframe()`, which rebuilds shapely geometries from WKB and re-attaches the working CRS. A pandas `to_parquet` writes no `geo` metadata, and geopandas then refuses the file outright.
- Why: `load_asset_group_df()` read the table with `pd.read_parquet`, which turns the bbox polygons into opaque WKB bytes, and `save_asset_group_df()` wrote that straight back. Every Save in the Edit-assets tab — and, from 5.7, every Delete asset — therefore stripped the file's geo metadata while leaving the rows perfectly intact. The damage is invisible until something reads it with geopandas: atlas generation failed with `Failed reading tbl_asset_group.parquet: Missing geo metadata in Parquet/Feather file`, then `Cannot derive atlas extent`, because `_read_asset_group_parquet()` swallows the error and returns an empty frame. `processing_setup.py` had quietly grown `_load_asset_group_without_geo_metadata()` for the same corruption — a downstream workaround that hid the real writer for however long it had been there.
- How to apply: when a table holds geometry, the reader and the writer must agree on it. If a code path reads with `pd.read_parquet` for convenience, its writer owes the geometry column a reconstruction before writing. A repair needs no re-import: the WKB is still in the file, so decoding it and re-writing with a CRS restores the table exactly — verified on a 9-row table, every non-geometry column equal and every geometry equal.
- Non-regression guarantee: the import path already wrote real GeoDataFrames and is untouched; `load_asset_group_df()` still opens files that lack geo metadata, via a pandas fallback, so an older workspace loads and is healed by its next save.

## The availability gate is the one place both Process modes read (2026-09-23)

- Rule: a policy about whether a stage should run — opt-in, opt-out, "too expensive by default" — belongs in its `detect_*_processing()` function in `processing_pipeline_run.py`, never at the Advanced-mode checkbox. Normal mode builds its plan from availability alone and never reads checkbox state.
- Why: `_worker()` has two branches. Advanced reads `self._cb_classification.isChecked()`; Normal reads `self._avail_classification.available and (data_on or self._stacked_exists)` and never looks at a checkbox. A rule enforced only at the checkbox is therefore invisible to Normal mode, which is the mode most operators use. Classification (segmv) fits a Gaussian Mixture per k in the configured range and is the most expensive stage MESA has, so "off" has to mean off in both modes — `detect_classification_processing()` reads `segmv_enabled` itself, which is the single chokepoint both branches honour.
- How to apply: when adding a stage or a new reason a stage should be skipped, write it as a `ProcessAvailability(False, [reason])` in the detect function and check both modes. The reason string is what the operator sees, so name the setting and where it lives ("tick 'Run Classification as part of Process' in Configure → Classification"). Config values need `.split("#", 1)[0]` before comparison — config.ini carries inline comments.
- Non-regression guarantee: a stage with no policy of its own is unaffected; availability still reports True and both modes run it exactly as before.

## One report window per process (2026-09-23)

- Rule: `launch_gui()` in `report_generate.py` returns the existing window when one is alive, rather than constructing a second. `ReportGeneratorWindow.__init__` rebinds the module globals a running render writes through — `_signals`, `log_widget`, `progress_var`, `_gui_window` — so a second window is not a second view, it is a hijack.
- Why: an operator opened the report window at 11:31:24, started a render at 11:31:38, and opened the window again at 11:33:39 while it was still fetching basemap tiles (it ran until 11:35:18). The new window replaced `_signals` and `log_widget`, so the live run's progress started printing into the new window while the original went dead. The new window's Create button read "Create report" and was enabled, because `busy_changed(True)` had fired before that window existed — so it looked ready, did nothing when pressed, and logged "A report is already being generated" to log.txt only. Reported as "it refuses to make a report because one already exists", which is a reasonable reading of what it looked like. The `_report_running` lock itself was correct throughout and had genuinely refused a concurrent run — see "One report run at a time (2026-09-16)", which this entry extends rather than supersedes.
- How to apply: any helper window that writes to module-level globals is single-instance by construction; give it a `_live_*_window()` check (touch the Qt object, catch `RuntimeError` for a deleted one) and raise the existing one. Separately, a refusal an operator can trigger must be visible where they are looking — `write_to_log` alone is not a user-facing message. State it in the window, and say when the blocking run started, so "already running" is falsifiable rather than mysterious.
- Non-regression guarantee: the single-run lock, the output name's `_2`/`_3` uniquifier and the minute stamp are unchanged; the only new refusal path is a dialog where there was previously a silent no-op.

## Progress map must show what is actually computed (2026-09-24)

- Rule: a progress display fed from `imap_unordered` keys on the index each result returns, never on the count of results so far; and "done" on the map means the area's result exists in `tbl_flat`, not that an intermediate stage finished.
- Why: the processing minimap painted chunks `1..done_count` green and the next `max_workers` as running. Chunks finish out of order (dense asset areas take far longer), so a heavy chunk could show green while still intersecting and a finished one show queued — right count, wrong places. It also set every cell to done when intersect ended; flatten, where sensitivity is actually computed, never touched the cells, so the whole flatten stage showed a fully green map.
- How to apply: intersect marks the returned chunk's cells `intersected` (or `done` if it wrote no parts) and records `part_chunks` (partition basename → chunk) and `chunk_cells` in `__chunk_status.json`; `_FlattenMinimapTracker` turns a chunk's cells `done` when all its partitions are flattened. Any writer of the status file must carry existing keys (`{**existing, ...}`) or a later flatten-only run loses the maps. When adding a stage that works per area, give it its own map state rather than reusing `done`.
- Non-regression guarantee: without the maps (status file from an older run) the tracker is inert and the end of flatten marks every cell done, as before.

## GeoNode/GeoServer REST: two silent failures in map export (2026-09-24)

- Rule: in a GeoNode 5 map PATCH, `maplayers[].dataset` is the dataset **pk** (an int), never a dict; and against GeoServer 2.27, a PUT to a style that does not exist answers **400**, not 404, so check existence (`GET …/styles/<name>.json`) before deciding to POST.
- Why: every map MESA created was empty. The PATCH carrying the MapStore config and maplayers sent `{"dataset": {"alternate": …}}`; dynamic_rest resolves the relation with `objects.get(pk=data)` and raised `TypeError: Field 'id' expected a number` → HTTP 500, and because the view is `@transaction.atomic` the `data` blob was dropped too. The old single "MESA Sensitivity Map" had the same bug. Separately, the four alternative result styles were never created: the create branch only ran on 404, GeoServer returned 400, so each layer referenced `geonode:<name>_index_owa` etc. and WMS answered `StyleNotDefined`. The export still logged "Done", so the operator found out by opening a blank map.
- How to apply: when calling GeoNode's API, read the serializer on the server (`geonode/maps/api/serializers.py`) rather than guessing field shapes; relation fields take pks. After any GeoServer style push, verify with a WMS GetMap using that style — a 200 with `application/vnd.ogc.se_xml` is a failure. A map whose layer PATCH fails is deleted rather than left empty in the catalogue.

## GeoNode dashboards: chart widgets must not carry a widget-level layer (2026-09-27)

- Rule: in a GeoNode 5 / MapStore dashboard, a `widgetType: "chart"` widget puts its layer only inside `charts[].traces[].layer` (with `geomProp` on the trace); counters and tables keep `layer` and `geomProp` on the widget.
- Why: the first published MESA dashboard showed the map, text and counters correctly (counters even followed the map extent), but every chart said "No data in the current viewport". The same `gs:Aggregate` request run by hand returned the right sums, so the server was fine. On load, the client runs `convertDependenciesMappingForCompatibility`, which treats any chart widget with `w.layer` as legacy: it wraps the widget in a new chart without `traces`, and `legacyChartToChartWithTraces` then builds traces from legacy `options` that do not exist, so no data request is made and the empty state is shown.
- How to apply: when generating MapStore JSON, read the client's load-time converters (`WidgetsUtils.js`) as well as its save path; a field that looks harmless can switch the widget onto a compatibility path. Check a published dashboard by opening it, not by reading it back from the API, since the API returns what was stored, before conversion.

## Helper windows ask before discarding edits (2026-10-09)

- Rule: every window with editable fields checks for unsaved edits in `closeEvent` (not in the Exit handler) and before anything that reloads or rewrites what it edits — Previous/Next where edits live only in the form, Reload, jobs that rewrite the table, deletes. Use `ui_style.DirtyTracker` (snapshot of the values after load/save) and `ui_style.confirm_unsaved` (Save / Discard / Cancel, Cancel default). Save functions return `True`/`False` and report their own errors.
- Why: a review on 2026-10-09 found no window tracked unsaved edits. Atlas dropped a page's edits on Previous/Next; Assets, Geocodes, Classification, and the main window's Config/Welcome/AI sections lost edits on close without a word; a finished import or geocode job silently reloaded the editor over pending edits. Processing setup did the opposite — saved on every close, changed or not, and swallowed save errors.
- How to apply: when adding a field to an editor, add it to that window's snapshot function (`_edit_snapshot`, `_form_values`, `_collect`, `_config_values`, …) or it will not count as an edit. When adding a background job that rewrites a table an editor holds in memory, call `_edits_resolved()` before starting it. After a Discard, reload the data — the discarded values are still in the form and the in-memory frame.

## Never write a whole table back from a copy loaded when the window opened (2026-10-09)

- Rule: a window that edits a few columns of a shared table writes back only those columns, merged into a fresh read of the file, and swaps the file in atomically (temp file + `os.replace`).
- Why: Processing setup loaded `tbl_asset_group` on open and wrote the entire frame back on close. Titles, purposes or styling saved from Assets in the meantime were overwritten with the stale copy, silently. The save is now `_merge_vuln_into_disk_copy` + atomic write: only importance/susceptibility/sensitivity columns are taken from memory, matched on `id` (stable within one table), with `name_original` as fallback. Probe: a title written to disk after load survives the save, the importance edit lands, row count unchanged.
- How to apply: before any `to_parquet` of a table that another window or helper also edits (`tbl_asset_group`, `tbl_geocode_group`, `tbl_atlas`), ask whether the frame in hand could be older than the file. If so, merge your columns into a fresh read. `id` is fine as a row key inside one table; it is not a cross-project join key (see the Excel round-trip, which joins on `name_original`).

## Button roles need their own :disabled rule (2026-10-09)

- Rule: every `QPushButton[role="..."]` style needs a matching `:disabled` rule placed after it, in both `ui_style.ASSET_STYLESHEET` and `mesa.MESA_STYLESHEET`.
- Why: Qt gives an attribute selector and a pseudo-state the same specificity, so the role rule — which comes after `QPushButton:disabled` — wins, and a disabled primary/success/danger button kept its enabled colours. "Commit changes" in Tune processing looked clickable before Evaluate had run; the new busy-locking of job buttons would have been invisible.
- How to apply: when adding a new role, add it to the shared `:disabled` block too. Check by rendering the role enabled and disabled with the shared sheet.

## Destructive prompts need an explicit No default (2026-10-09)

- Rule: `QMessageBox.question(...)` for anything that deletes, replaces or discards data passes `QMessageBox.No` (or `Cancel`) as the default button.
- Why: without an explicit default Qt picks the accept button, so Enter confirmed Clear output, Restore package, Move workspace and the geocode deletes — the same keystroke that dismisses an info box.
- How to apply: grep new `QMessageBox.question` calls for a third argument after the button set. Non-destructive prompts ("Import now?") may keep Yes.

## An editor that feeds Process stages its edits and writes everything on Save (2026-10-11)

- Rule: an editor whose tables are read by a processing stage or the report keeps edits in memory, writes on an explicit Save, and that Save writes every table the readers need — atomically (temp file + `os.replace`) — and removes derived rows for items that no longer exist. While there are unsaved edits, the page says that Process and the report use saved data only.
- Why: the Analysis tab wrote on every operation, but not consistently: drawing a polygon wrote `tbl_analysis_polygons` and not `tbl_analysis_group`, so `detect_analysis_processing` (which checks both files) reported the stage unavailable and the report offered no study areas. Deleting a polygon or a group left its rows in `tbl_analysis_flat` / `tbl_analysis_stacked`, because the Analysis stage only rewrites the groups it runs; a deleted polygon's area stayed in report totals and a deleted group went on being exported to GeoNode. Lines had the right model but `Import` bypassed it and overwrote both line tables at once.
- How to apply: when adding an operation to `AnalysisStorage` or the Lines `Api`, change the in-memory frame and set the dirty flag; never call `to_parquet` from a mutator. When adding a table an editor owns, add it to `save()`. When a stage keeps results per item, give the editor's Save the job of purging results for deleted items (`_purge_orphan_results`).
- Non-regression guarantee: table names, column sets (`GROUP_COLUMNS`, `POLYGON_COLUMNS`, lines `REQUIRED_COLUMNS`) and id formats are unchanged; `tests/test_analysis_storage.py` and `tests/test_line_manage_api.py` pin the behaviour.

## Results must say when their inputs changed after them (2026-10-11)

- Rule: where an output combines current input with results computed earlier, compare the two and say so when the input is newer — in the editor, in the report and in any viewer. Use `mesa_shared.analysis_groups_edited_since_run()` for study areas.
- Why: the report takes a study area's map and total area from the current polygons and its sensitivity figures from the last Analysis run. After an edit they describe different shapes, and there was no signal: a polygon added after Process was missing from the figures, a reshaped one kept its old numbers. Both timestamps (`updated_at` on the polygon, `analysis_timestamp` on the result) were already written as naive UTC ISO strings; nothing compared them.
- How to apply: a new derived table that snapshots editor input should carry a run timestamp, and its consumers should check it against the input's `updated_at`. The check flags any saved polygon edit, a renamed title included, because results carry no fingerprint of the geometry they came from — acceptable while re-running the stage takes seconds; revisit if it ever does not.

## pywebview: ask about unsaved edits in the closing hook, not on the Exit button (2026-10-11)

- Rule: a pywebview window with unsaved state registers `mesa_shared.guard_unsaved_on_close(window, unsaved_fn)`; pages do not prompt on their own Exit button, and the unsaved state is tracked in Python.
- Why: `window.events.closing` fires for the window's X and for `destroy_window()` alike, synchronously on the GUI thread, and returning `False` cancels the close. A `confirm()` on the Exit button covered neither the X nor, in Special focus, the other tab — and with a hook as well it would ask twice, since Exit ends in `destroy_window()`. Tracking the state in Python also means the host window does not have to reach into an iframe.
- How to apply: give each backend a `has_unsaved()` / `_is_dirty()` that every staging method sets and Save / Discard clear, and list the parts by name in `unsaved_fn` so the prompt can say which tab it is about.
- Superseded in part (2026-11-29): the Exit buttons never reached this hook, and on a Mac `window.destroy()` does not fire it. See "Exit must take the same way out as the X".

## A probe that shows no difference may not have reproduced the fault (2026-10-11)

- Rule: before concluding from a before/after check that a fix is unnecessary or ineffective, confirm that the "before" run actually shows the fault.
- Why: the progress-map legend was reported hidden under the map. The first probe found the legend on top with and without the z-index fix — because its map had loaded no tiles, so nothing covered the legend in either case. Only an element simulating a tile over the whole map separated the two. Separately, a page probe found that the Analysis tab's first load calls `applyState` directly rather than through `callPython`, so a flag handled only in `callPython` was never set at start-up; reading the code had not shown it.
- How to apply: make the probe fail first. For interface work, drive the real page (QtWebEngine with a stub `window.pywebview.api`) through the first load as well as the later calls.

## Map frame order, and where to judge page flow (2026-10-11)

- Rule: `_add_map_decorations` takes the frame as (west, east, south, north); never pass a bounds tuple (minx, miny, maxx, maxy) to it. And judge the page flow of a report in Word, not in the docx XML.
- Why: the study-area map passed its bounds straight through, so the scale-bar label was drawn about 4,000 px below the map. With `bbox_inches='tight'` the saved image grew to include it — 1006 × 4901 px instead of 1006 × 763 — and on the page the map was 2.5 cm wide. The call had been wrong for a long time; a tiny map looked like a sizing problem, and a first fix (autoscale off) changed nothing. Listing the bounding box of every artist against the axes found it in one run. On page flow: a page break written as its own paragraph looked correct in the XML but spilled onto a blank page whenever the page before it was full; only Word's own page numbers showed it.
- How to apply: when a saved figure has an unexpected size, print each artist's `get_tightbbox()` beside the axes extent before changing limits or figure sizes. When changing `compile_docx`, generate a report, open it through Word (COM, read-only) and read `Range.Information(wdActiveEndPageNumber)` per paragraph; carry page breaks as `page_break_before` on the paragraph that starts the page, and group heading → introduction → figure → attribution → legend with keep-with-next rather than forcing a break.

## A build ships what git tracks, not what the working folder holds (2026-10-11)

- Rule: resources that are data or configuration (`config.ini`, the `input/` skeleton, `qgis/`) go into the distribution from git at HEAD, and the build verifies the result before it finishes.
- Why: the skeleton rule of 5.6 filtered the working folder, which only removes what it knows to look for. With a restored demo project in the working folder, a build would have shipped a `config.ini` with Classification switched on and demo tuning, an `input/` without three of its `readme.txt` files (deleted locally), an extra empty `input/evaluate_landuse/` and the `qgis/mesa_results.qgz` of the last run. None of that is data in the sense the filter checked for.
- How to apply: when a new resource is added to `copy_resources()` in `devtools/build_all.py`, decide whether it is code (taken from the working folder, like everything PyInstaller builds) or data and configuration (taken from git), and add what must never be there to `verify_distribution()`. Never clean or restore the user's working folder to make a build right.

## Tile proxy latency (2026-10-11)

- Rule: keep the connection to a tile server open between requests; do not call `urlopen` once per tile.
- Why: grey tiles after a zoom in the Special focus editors looked like failed downloads. They were not: every tile came back 200, but each one opened a new TLS connection, 0.74 s of handshake on top of 0.45 s for the tile. One connection per proxy thread brought a screen of 30 uncached tiles from about 6 s to 3.3 s. The report engine's basemap download has the same per-tile `urlopen` and is the reason a report with an empty tile cache took 78 minutes; it has not been changed.
- How to apply: when tiles are slow, time DNS, handshake and one request separately before suspecting the server or the cache. In `mesa_osm_tiles.py` the kept connection is per thread (`threading.local`), with one reconnect when it has gone stale.

## A progress estimate needs the unit of work and the part that varies (2026-10-11)

- Rule: derive progress from counted units and measured time per unit, and identify the one cost that varies between runs so it can be measured before it is paid.
- Why: the report bar used fixed percentage bands per stage, so a run that took 78 minutes instead of 5 spent nearly all of it inside a few points. The report is a countable set of maps, and what varies is basemap tile downloads, which can be counted in the cache before a map is assembled. Two mistakes in the first model were found only by logging the estimate against a real run: one unusually quick map set the price for all maps of its kind, and work between maps was not counted. A wrong prior (10 % of tiles assumed missing after an earlier run had filled the cache) made the opening estimate three times too long.
- How to apply: when adding a kind of map to the report, mark its drawing function with `@_map_unit(kind)` and add its count to `_plan_report_maps()`. Judge a change to `report_progress.py` by recording (time, percent, estimate) through a full run and comparing with what happened, not by unit tests alone.

## Tile proxy latency: the report engine too (2026-10-11)

- Rule: the report's basemap download uses the same kept-alive connections as the tile proxy, two at a time and no more.
- Why: this supersedes the last sentence of "Tile proxy latency" above, which said the report engine had not been changed. With `urlopen` per tile a report with an empty cache took 78 minutes. With two kept connections a tile costs about 0.22 s instead of 1.1 s, and a report that had to download 583 tiles took 333 s where a comparable one took 608 s. Two is OSM's limit for one client; more threads would be faster and would risk the block the proxy was built to avoid.
- How to apply: do not raise `_OSM_TILE_THREADS` in `report_generate.py`, and do not add a second downloader beside `_fetch_osm_tiles()`. Progress reports wall time between completed tiles, so the tracker's seconds per tile stays a real waiting time when tiles arrive in parallel.

## Helper windows opened behind the launcher (2026-10-12)

- Rule: a window opened from the launcher is put in front explicitly. A pywebview helper is created with `on_top=True` and released with `mesa_shared.release_on_top_when_shown()`; a Qt window gets `mesa_shared.bring_qt_window_to_front()`.
- Why: in the first 5.7.0 build the user found that workflow windows opened behind the launcher. Windows lets a newly started process take the foreground only until the user's next click, and a packaged helper needs seconds to start. "Always on top" needs no such permission. Releasing it was the hard part: pywebview's `window.on_top = False` sets a WinForms property from a foreign thread, which in testing sometimes never returned and once left the window behind the launcher, and the window handle cannot be read from that thread either. The release therefore enumerates this process's topmost windows through Win32 and clears the flag there, repeated until it has stayed clear for 1.5 s.
- How to apply: when adding a `webview.create_window(...)` call, pass `on_top=True` and call `release_on_top_when_shown(window)` before `webview.start()`. Do not call `window.on_top = False` on Windows. The in-process Qt path in `mesa.py` (`_launch_helper_inprocess`) is covered by code only; it was not checked on screen.

## A helper thread that reports progress must die with its run (2026-10-12)

- Rule: stop a progress pulse in a `finally`, and let a long-lived window accept progress only from the run it has just started.
- Why: the Process bar jumped up and down at the start of a run. The data stage's pulse thread was stopped after `run_headless` returned normally, so a cancel or an error left it alive, still reporting the old run's percentage into the same bar while the next run reported 0, 5, 12 %. The other three pulses in the file had the `finally`; this one did not, and nothing showed it until a run was cancelled and another started in the same window.
- How to apply: every `_start_progress_pulse(...)` in `processing_pipeline_run.py` is followed by `try: ... finally: stop_pulse.set()`. `progress_from_worker` compares a per-run token before emitting; keep that when touching the run start, because a force-stopped worker never reaches its `finally`.

## Scratch files do not belong in a synced folder (2026-10-12)

- Rule: a temporary file goes to the system temp folder when the project folder is inside OneDrive or another sync service, and a refusal from the first location falls back to the temp folder instead of ending the stage.
- Why: in the first 5.7.0 build the tile stage ended with "[Errno 22] Invalid argument" on `output/mbtiles/__wkb_<group>.bin`. The project was in `OneDrive - <organisation>/Documents/MESA`, which is where a packaged MESA puts it when Documents is redirected. The first Process run wrote and removed that scratch file; the second run, two minutes later, could not open the same name. The cause was not reproduced; the sync client holding the earlier file is the likely one, and the user also had the progress map open. The stage must not depend on which it was.
- How to apply: `spill_wkb_scratch()` in `tiles_create_raster.py` chooses the place and puts the process id in the name. Use `mesa_shared.cloud_sync_provider()` before writing any other large scratch file under `output/`. A frozen helper shows an "Unhandled exception in script" dialog and writes nothing to log.txt when it dies this way, so the log of the failed run has no tile lines at all.

## The program folder must not look like a data folder (2026-10-12)

- Rule: a packaged MESA has nothing beside `mesa.exe` that looks like a place for data. Templates ship inside `_internal/`; the user is asked where the data folder goes before anything is written; the location is always visible in the main window.
- Why: since 5.6 a packaged build keeps its project under Documents, but the Windows package still had `input/`, `output/` and `config.ini` beside the program, and the first start copied them to the data folder without a question. A user who put files in `input/asset` beside `mesa.exe` saw nothing happen. On a machine where Documents is redirected to OneDrive the project landed in a synchronised folder, which is also where the tile stage then failed.
- How to apply: `SEEDED_NAMES` in `devtools/build_all.py` lists what a first start copies; add a new template there, never beside the program, and `verify_distribution()` will hold the line. Anything the program writes goes under `original_working_directory`, not `PROJECT_BASE`. Questions that must be answered before the data folder exists belong in `_choose_workspace_at_start()` in `mesa.py`, which runs before `_bootstrap_config()` and only in a packaged build.

## A merge that renames a column loses it (2026-10-12)

- Rule: before merging two tables on a key, make sure no other column is in both. If one is, decide which copy wins and drop the other first.
- Why: `tbl_flat` was written with every numeric min/max (`importance_max`, `sensitivity_max` and their like) empty, in all 9,148 rows of a project, while the class codes were filled. The per-code aggregate and the table of (value, class) winners both carried the value column; `merge(on="code")` renamed them `_x` and `_y`, nothing downstream looked for those names, and the schema step created the expected column as nulls. The first visible symptom was a blank Importance (max) map layer three stages later. The branch only runs when a geocode's rows are split over partition files, so the large development project never showed it, and it has been in every MESA 5 release.
- How to apply: after a merge in the pipeline, a column ending in `_x` or `_y` is a bug; `_merge_code_extremes()` in `processing_internal.py` shows the pattern. When a map layer is blank, read the tile log line "tiles written 0 / scheduled N" and then count non-null values in the column, before looking at the viewer. Test on a small project as well as a large one: they take different branches.

## A script that starts the pipeline needs a main guard (2026-10-12)

- Rule: any script that calls `run_headless()` or anything else that opens a `spawn` pool must do so under `if __name__ == "__main__":`.
- Why: a reproduction script without the guard hung for ten minutes and left nine processes. Under `spawn` every worker imports the main script, and without the guard each import started the pipeline again.
- How to apply: write the guard first in any scratch script that touches `processing_internal`, `tiles_create_raster` or the report's worker pools, and give the run a timeout.

## A page that can be told twice to start will draw everything twice (2026-10-12)

- Rule: a web page that waits for its backend starts loading exactly once, and a load that draws on a map must be safe to run twice.
- Why: reshaped and deleted lines stayed on the Lines map as ghosts. The page listened for `pywebviewready` and also polled for the backend; inside Special focus both fired, two loads overlapped, and every line was drawn twice with only one copy tracked. The copies coincided, so nothing showed until a line was changed. It could not be seen by reading one function at a time: each load is correct alone.
- How to apply: guard the start (`startOnce`), give an asynchronous load a sequence number and let only the newest draw, clear immediately before drawing rather than before waiting, and make the function that adds an item replace an existing one with the same id. To check without a screen, drive the page in QtWebEngine offscreen with a stub `window.pywebview.api` that becomes ready by event after the page has started, and compare the number of layers on the map with the number tracked.

## A console window that flashes by (2026-10-12)

- Rule: a packaged MESA starts every child program without a console window, set once where processes are created, not call by call.
- Why: a black window appeared and closed during processing. MESA's own PowerShell calls already passed `CREATE_NO_WINDOW`; the one that did not belongs to joblib, which asks PowerShell for the core count the first time scikit-learn runs. A library's call cannot be given a flag at the call site, and the next library will have another.
- How to apply: `hide_child_console_windows()` in `mesa_shared.py` runs at import in a frozen build. Do not add `creationflags` to individual calls for this purpose. A child that must have a console passes `CREATE_NEW_CONSOLE` and keeps it. A test for this must not start such a child: it puts a window on the screen.

## A window too small for its content clips it silently (2026-10-13)

- Rule: a page of controls goes in `ui_style.FitScrollArea`, and its window is sized with `fit_window_to_content`. Do not set a fixed window size and trust the layout to cope.
- Why: Qt does not refuse a window that is too small. It squeezes word-wrapped labels, tick boxes, spin boxes and buttons below the height they need and draws what fits, so text is cut in the middle of a line and nothing is logged. A review of the wiki screenshots found this in Config, Manage data, the report window, the GeoNode window and Process in Advanced mode, and the user had seen it on their own screen. It grows worse with every line of text added to a tab, and with display scaling. A tick box does not wrap at all: a long label is cut at the edge of the window.
- How to apply: a new tab or window with more than a few rows gets a `FitScrollArea` around its page. Keep tick box labels short and put the detail in the tooltip. When a mode shows more controls (Process, Advanced), resize on the switch. Style the scroll area with child selectors only: a bare `background: transparent` on its viewport reaches every button inside and removes their colours. Check by capturing the window with `devtools/capture_ui_active_batch.py` and reading the image, at the size the window opens in.
- Non-regression guarantee: a window that already had room looks the same; the scroll bar appears only when the window is shorter than its content.

## The name of the product is spelled out in one way (2026-10-13)

- Rule: MESA is "Mapping Environmentally Sensitive Assets". Any other expansion in the repository is an error, and `tests/test_product_name.py` fails on it.
- Why: the Welcome tab (since 5.1) and the About tab (since 5.0) said "Method for an Easy Sensitivity Assessment", and two developer documents said "Methods for Environmental Sensitivity Assessment". Each was a plausible guess at an acronym, written once and copied forward, and the first screen of a published build carried it for several releases. The wiki, the user guide and the report template were right throughout, so comparing the program with its documentation would have shown it.
- How to apply: do not expand an acronym from memory; copy the expansion from the README. The test reads every text file in the repository for "MESA (...)" expansions and for look-alikes, including the misspelling "Environmentaly". A Portuguese expansion is allowed in the one form the user guide uses.

## Ready is not the same as callable (2026-10-13)

- Rule: a page that starts once must still try more than once. Report a backend as ready only when its methods can be called, and let the first load retry until it succeeds.
- Why: in Special focus each editor runs in a frame and reaches Python through a shim. The shim announced `pywebviewready` as soon as the parent's api object existed, which is a moment before the editor's own methods are added to it. A call in that moment failed with "no bridge method get_state". Until 5.7.0 the Lines page loaded twice, and the second load hid the failure. The fix for the ghost lines (`startOnce`, see "A page that can be told twice to start will draw everything twice") made it load once, and the failure became visible as an empty Lines tab with an API error. It depends on timing: three captures of the tab were right and the fourth was not.
- How to apply: when removing a duplicate call, ask what the duplicate was covering for. In `special_focus.py` the shim waits for a method with its own prefix before it reports ready; in `line_manage.py` `loadAll()` returns whether it succeeded and `startOnce()` retries for ten seconds. The study-area page already retried in `startBootstrap`. A new page behind the shim follows the same pattern.

## The program's version is the program's, not the data folder's (2026-10-13)

- Rule: a packaged build reports the version in the config.ini it ships. The config.ini in the data folder is data, and must not decide what the program calls itself.
- Why: the first 5.7.1 build showed "5.7.0" in the window title and the banner. The launcher read `mesa_version` from the config.ini in the data folder, and the user had kept the data folder from 5.7.0, as MESA itself offers at an upgrade. Until 5.7 a build carried its own config.ini beside `mesa.exe`, so the two were the same file; when the data moved out of the program folder they became two, and the display followed the wrong one. My check of the build read `_internal/config.ini`, found 5.7.1 and called it verified: it checked the file the program does not read for this.
- How to apply: in `_bootstrap_config()` a packaged build takes its version from `_program_version()` and stamps the data folder's config.ini to match, so that the helpers, which read that file, agree. When verifying a build, start it against a data folder left by the previous version and read the title bar; a file in the distribution proves what was shipped, not what is shown.
- Non-regression guarantee: a run from source is unchanged, and so is a first start with a new data folder.

## A large upload goes in parts that can be resumed (2026-10-15)

- Rule: a file of more than a few hundred megabytes is uploaded to Zenodo in parts (the multipart transfer of the records API), with the parts that have arrived recorded, so that a new run goes on where the last stopped.
- Why: the 5.7.1 zip, 1.5 GB, could not be uploaded in one piece. The line measured about 15 KB/s, so one piece would have needed a connection to hold for more than a day, and every attempt was cut after a few minutes, by the script and by the browser alike. A failure late in a single upload loses all of it.
- How to apply: `devtools/zenodo_release.py` uploads in 8 MB parts and keeps `<zip>.upload.json` beside the zip. Measure the line with a small file before a long upload. Verify a file someone else uploaded without downloading it: read the zip's directory on Zenodo with range requests and compare names, CRC and size with the local build.

## A build rule holds for every build script (2026-10-17)

- Rule: a rule about what a build ships applies to `devtools/build_all.py` and `devtools/build_mac.py` alike. A change to how one takes its resources goes into the other in the same commit, and each has a check that fails the build.
- Why: "A build ships what git tracks, not what the working folder holds" (2026-10-11) was applied to the Windows build. `build_mac.py` went on bundling `config.ini`, `docs/` and `qgis/` from the working folder, so the first Mac build of 5.7.1 would have carried this Mac's tuned `config.ini` (Classification with AI on, M4 Max worker sizing) and `docs/exchange/`. Found on 2026-10-17 while preparing that build, before anything was published.
- How to apply: `stage_resources()` and `verify_bundle()` in `build_mac.py` mirror `copy_resources()` and `verify_distribution()` in `build_all.py`. When `SEEDED_NAMES`, `DOCS_NOT_SHIPPED`, the skeleton rule or the data extensions change in one, grep the other for the same name. The Mac check reads `Contents/Frameworks`, which is `sys._MEIPASS`, through the symlinks PyInstaller 6 lays between it and `Contents/Resources`.

## A start from source is not a smoke test (2026-10-17)

- Rule: do not start `mesa.py` against the repository's working tree to see whether it runs. `_bootstrap_config()` migrates and writes the project in `output/` on every start. Check that the code runs with `compileall` and the test suite; a real start goes against a scratch data folder.
- Why: a 45-second offscreen start began the 5.7 geocode-name migration on the local project and was cut off at 192 of 801 `tbl_stacked` partitions. The migration held: it writes `<name>.renaming` and swaps it in per file, and rewrites `tbl_geocode_group` last, so the interrupted run was completed by calling it again. The design was right and the test was still wrong, and the project would have stayed half renamed until the next start.
- How to apply: "Build tooling lessons" above already keeps compile verification to `py_compile` and `--help`. The same holds for a check that the code runs: `compileall`, then `pytest tests -q` with `QT_QPA_PLATFORM=offscreen`. The smoke test of a build is the user's step 8 in `devtools/docs/release_procedure.md`, against a data folder of their choosing.

## A packaged build has no CA certificates of its own (2026-10-17)

- Rule: a packaged build points OpenSSL at the certifi bundle it ships, once, in the first process. `use_bundled_ca_certificates()` in `mesa_shared.py` runs at import in a frozen build, next to `hide_child_console_windows()`, and sets `SSL_CERT_FILE` only when OpenSSL reports no certificate file or directory of its own and the operator has not set the variable.
- Why: the first Mac build of 5.7.1 showed no basemap in the processing minimap and none in the report. Every HTTPS fetch with `http.client` failed with `CERTIFICATE_VERIFY_FAILED`. PyInstaller had taken `libssl` from the rasterio wheel, compiled with a certificate path on that wheel's build machine (`/Users/runner/work/rasterio/...`), so `ssl.get_default_verify_paths()` returned nothing. From source the Homebrew OpenSSL finds `/opt/homebrew/etc/openssl@3/cert.pem`, so the fault could not show there. `requests` (GeoNode) carries certifi itself; the tile proxy, the report's tile fetcher, the OpenAI call in `asset_styling.py` and `atlas_manage.py`'s `urlopen` do not. Found by running a script inside the packaged app: `mesa --run-helper code` with `exec(open(path).read())` on stdin gives the frozen interpreter without the UI.
- How to apply: a new HTTPS call made with the standard library needs nothing more. When a packaged build loses something that works from source and the feature talks to a server, test the connection inside the packaged interpreter before suspecting the feature. Windows is untouched: Python loads the Windows certificate store there.
- Non-regression guarantee: from source nothing changes; with a valid OpenSSL path or an `SSL_CERT_FILE` of the operator's, the function returns without touching the environment.

## Check the notary service before a release day (2026-10-18)

- Rule: before building for a macOS release, run `xcrun notarytool history --keychain-profile mesa-notary`. It must list submissions or say the list is empty; a 403 "A required agreement is missing or has expired" means the team's Account Holder has an agreement to accept, and nothing built that day can be notarized until Apple registers it.
- Why: the 5.7.1 Mac release build was made and signed on 2026-10-17 before the service was tried. Apple had reissued the Program License Agreement on October 14; accepting it on developer.apple.com the same evening did not reach App Store Connect, which the notary service follows, and a support case was needed (103000501367). The build itself was fine; a day was lost on the vendor's side. `store-credentials` validates against the same service, so a 403 there is the same fault, and a 401 is a wrong password, not the agreement.
- How to apply: step 6 of `devtools/docs/release_procedure.md` gets this check for the Mac; do it the day before, not the day of. Do not repeat `store-credentials` while the 403 stands: a failed attempt can remove the existing profile. Keep `notify-me` for the wait, and keep the hourly check in the Claude session, not in a shell loop that cannot tell a missing profile from a 403.

## A Zenodo draft that refuses its file can be filled in the browser (2026-10-19)

- Rule: when every part of an upload to a new Zenodo draft is refused with 403 "Permission denied" and the draft answers 500 when read, stop retrying. Delete the draft, make one more, and if it fails the same way, let the user upload the file in the browser and then run `zenodo_release.py` again.
- Why: the macOS dmg for 5.7.1 failed twice through the API, 20 attempts per part each time, which cost an hour of waiting, while the same token read and wrote metadata and a browser upload of the same file worked. The script treats a file already in the draft with the right size as uploaded, checks Zenodo's MD5 against the local one, and goes on with the metadata, so a hand upload loses nothing.
- How to apply: do not use `--publish` from the script when the file came in by hand; the user publishes after the preview. A draft the user has saved and closed can be read with the same script.

## Searching for dead code (2026-11-04)

- Rule: run the dead-code scan both over the whole project and file by file, and confirm every candidate with a text search that includes JavaScript embedded in Python strings. After removing something, scan again, until no new orphan appears.
- Why: the whole-project vulture run counted `tiles_create_raster.tile_bounds_lonlat` as used because `report_generate` has a local function of the same name; only the per-file run showed it. The other way round, pywebview API methods and Qt overrides (`do_GET`, `paintEvent`) look unused to vulture but are called by JavaScript or by Qt. The cascades were large: removing two `analysis_setup` functions left a whole MBTiles HTTP server unreachable, and removing the `geocode_manage` heartbeat left a `Stats` object that was only ever written.
- How to apply: treat vulture's 60 % findings as candidates, not results. Exclude `.claude/worktrees/` and `backup/` from the text search, or every count comes out too high. Keep a call when its side effect matters, and drop only the assignment (`session.get(...)` that sets a cookie, `box.addButton(...)`). Do not remove `app = QApplication(...)` even if ruff calls it unused: the reference keeps the application alive.

## config.ini is the one settings store (2026-11-04)

- Rule: settings live in the data folder's config.ini and nowhere else. A newer MESA that expects a setting the file lacks gets it added at startup, with the shipped default and its comment; a value already in the file is never changed.
- Why: the Phase 1 table overlay (2026-06-26) was meant to move tuning out of version control into `tbl_settings`, with config.ini kept for defaults. It was never written to, and by 5.7 the reason was gone: the user's config.ini lives in the data folder, apart from the program. A table as master would have meant two copies to keep in step, a silent loss of hand edits, a store that cannot be opened in a text editor, and machine tuning travelling inside packages; and seven of the fourteen config readers written since June never applied the overlay. The upgrade gap was real: from 5.5.0 to 5.7.1 three keys were added and one removed, and a data folder kept from the older version got none of them; the code fell back on its own defaults without telling anyone.
- How to apply: `_bootstrap_config()` calls `_upgrade_config_from_template()` before anything reads config.ini; it runs `mesa_shared.upgrade_config_file(data folder config.ini, shipped template)` in the main process only. Do not add settings lazily when they are read: fourteen modules and parallel helpers would write the same file. When adding a key, put it in the shipped config.ini with a comment above it; that is all a data folder needs to receive it. The upgrade works line by line (configparser would drop the comments) and keeps line endings and a byte order mark.
- Non-regression guarantee: running from source, the template and the data folder's config.ini are the same file and nothing is written; a config.ini that already has every key is not rewritten. Keys the new version no longer uses are left in place, and a default that changes between versions does not reach a key the file already has.

## Transparent 3D materials lose their roofs (2026-11-13)

- Rule: every 3D material in the generated project is fully opaque (`_LANDSCAPE_OPACITY = "1"` in `qgis_results_project.py`); never write an `opacity` below 1 in a 3D symbol. `test_no_3d_material_is_transparent` and `devtools/check_qgis_project.py` both fail on it.
- Why: `Qgs3DMapScene::finalizeNewEntity` puts any entity whose material has opacity != 1 into the forward view's transparent layer (read in release-3_44, release-4_2 and master). That pass blends, writes no depth (`QNoDepthMask`), does not cull, and sorts per entity, not per triangle (`QgsForwardRenderView`). All columns of one rule in one chunk are a single mesh, so inside it the later triangle wins whatever its depth: a column's roof can be painted over by the walls of a column drawn after it, which reads as pillars without tops. The generator wrote 0.93 on every one of the 280 materials in the Ghana project (0.3 on the outsized-cell variants), confirmed by reading the project back in QGIS 4.2.3. The visual consequence is inferred from those render states, NOT observed in pixels: no GUI-capable QGIS 4.x is installed on the development machine, and neither the 3.44 nor the 4.2 Python bindings can render a 3D scene offscreen (`Qgs3DMapCanvas` has no settings setter there, and grabbing the GL window returns only the GUI chrome). The 0.99 suspicion of 2026-08-05 was right in kind; that source check looked for the routing and missed it.
- How to apply: when editing `_polygon_3d_symbol` or `_add_3d_renderer`, keep `opacity` at 1. Glass is not available in 3D polygon symbols; make a feature recede by height or colour (outsized cells are now low slabs). Keep `rendered-facade="3"` as the legacy integer: 3.44 reads it with `toInt()` and turns `Walls|Roof` into 0 (no walls, no roof), while 4.x accepts both (verified in 4.2.3: `3` gives Walls|Roof, `1` Walls, `2` Roof). After any change to the generator, run `devtools/check_qgis_project.py qgis/mesa_results.qgz` with the Python of the QGIS being targeted (for 4.4: its Python console, or its own `python-qgis`); it reads the project the way QGIS does and checks that every 3D rule survives, that nothing is transparent, that each saved view resolves its layers, and what QGIS logs about the generated layers.
- Project file format: the generated file keeps the seed's `3.44.8` version stamp. QGIS 4 shows a "Project file is older" message-bar notice for any stamp below the running version (`QgisApp::projectVersionMismatchOccurred`), and `QgsProjectFileTransform` has no step after 3.0, so restamping would only hide the notice by misattributing the file. QGIS 4.2.3 reads the file with no log warnings and 0 invalid generated layers. QGIS 4.4 itself has not been run against it.
- Non-regression guarantee: heights, colours, filters, the A–E rules, the cell-width caps, cameras and the animation are unchanged. Only `opacity` ("0.93" and "0.3" to "1") and the height of cells past 100 times the group's median area (full height to 4% of the ceiling) changed. Verified on the Ghana project (14 groups, 28 landscapes, 280 rules): QGIS 4.2.3 and 3.44.15 both read it with all 280 rules kept, 0 transparent materials and every saved view resolving its layers; the previous project fails the same check with 280 transparent materials. 135 tests pass.

## Qt can open a window outside every monitor (2026-11-26)

- Rule: a window sized with `fit_window_to_content` also gets its position from it. Size and place a window that is not shown yet against the screen under the mouse pointer (`ui_style._screen_for_window`), never against `window.screen()`, and never leave the position to Qt.
- Why: Qt opens a window without a position on the screen under the pointer. If the window is smaller than 8/9 of that screen it is centred there. If it is larger, the position stays 0,0 and is still converted through that screen's origin and scale: physical = origin - origin x scale. With MESA on a 3840x2160 screen at 300 % placed at 1920,-1458 beside a laptop screen at 125 %, the report window's frame landed at -3849,2878, which is -3840,2916 less the border and title bar, on no monitor. The user clicked Report engine twice and saw nothing; the second click only raised the window where it lay. `fit_window_to_content` made it worse: before `show()` a window's `screen()` is the primary one, so the size was clamped against the laptop screen (1536x816 logical) while the window opened on one with 1280x672. Reproduced without MESA code on a 125 % screen at -1920,744: a 1080x1000 window got client origin 480,-186, exactly the formula, and a 900x500 one was centred as it should be. Qt's own geometry for the stranded window looked valid (near 0,0), so nothing on the Qt side can detect it.
- How to apply: a new helper window that may be taller than a small screen goes through `fit_window_to_content` before `show()`. A window that sets its own size without it should also set its own position. `mesa_shared.bring_qt_window_to_front` is the last resort on Windows: it reads the native rectangle and moves a window that lies outside its monitor's work area back inside, with 16 pixels of slack for the invisible border of a window snapped to an edge. A fix of this kind is checked against real monitors, with the pointer parked on each screen in turn (`QCursor.setPos`); the offscreen platform has one screen at 0,0 and cannot show it.
- Non-regression guarantee: a window that is already shown keeps its position and is sized against the screen it is on, as before; the launcher is fitted after `show()` and is not moved. `bring_qt_window_to_front` leaves a window alone when it lies inside its monitor's work area, when it is maximized, and when it is flush against an edge. The one intended change for a placed window: one the user has dragged more than 16 pixels past an edge is pulled back inside when its card is clicked again.

## A pin is not an install (2026-11-27)

- Rule: after raising a version in a requirements file, install it in every environment that builds, and let the build compare the two. `devtools/check_requirements.py` does that, and `build_all.py` and `build_mac.py` call it before they touch anything; do not bypass it.
- Why: `656e76c` (2026-07-23) raised Pillow to 12.3.0 to clear 13 CVEs and closed the Dependabot alerts. Both environments on the Windows build machine kept 12.2.0, and the released zips of 5.6.0, 5.7.0 and 5.7.1 carry that binary. PyInstaller packs what the interpreter holds, and the alerts only read the requirements files, so everything looked fixed for four months.
- How to apply: when editing `requirements_*.txt`, run `devtools\setup_venvs.bat` (on the Mac `pip install -r requirements_compile_mac.txt`) and the tests in the same piece of work. When an alert is closed, check the version inside a build, not in the file. The day before a release, run `pip-audit` on the compile environment (release procedure, step 4). `.venv314` on the Windows machine is a junction to `.venv`, not a third environment.
- Non-regression guarantee: with an environment that matches its pins the builds run as before. The check reads package metadata only and changes nothing.

## Data in a web view is code unless it is escaped (2026-11-29)

- Rule: Put every value that becomes HTML through `esc()`, create pywebview windows without `js_api` and use `mesa_shared.expose_bridge`, and load no script from the network.
- Why: A security check on 2026-11-28 found names from project data placed in `innerHTML`, popups and tooltips as they were. A headless browser test turned 27 fields of the Maps window, 5 of the study area editor, 1 of the processing minimap and 7 of the distributable web map into HTML elements. pywebview 6.2.1 also resolves whatever dotted name a page sends against the `js_api` object, private attributes included, so a script in a window could reach more than the API offered (upstream has narrowed this, not released on that date). The Maps window took Leaflet, html2canvas and Chart.js from a CDN without an integrity check. Packages and datasets are passed between people, so their contents are not trusted input.
- How to apply: New page code: `esc(value)` at each HTML sink, also inside attributes, and add the field to `tests/test_webview_safety.py`, which fails if a listed field is never shown as text. New window: `expose_bridge(window, api)`; a method the page must not call starts with `_`. New web library: put it under `system_resources/vendor`, add its hash to the test, load it with `mesa_shared.vendored_script`.
- Non-regression guarantee: The same methods are exposed under the same names, and ordinary text is displayed as before.

## The data folder's copy of a program file is never updated (2026-11-29)

- Rule: Read scripts and other program files from the program folder. The `system_resources` in the data folder is a copy made on a first start.
- Why: `_seed_working_dir` copies `system_resources` only when the folder is missing, so an upgraded user's data folder lacks anything added since. The Leaflet lookup searched the data folder first, and a frozen helper in `tools\` did not search `_internal` at all: a library added in 5.8 would have been found from source and missing after an upgrade.
- How to apply: Resolve vendored files with `mesa_shared.vendor_dir`. For any new run-time file under `system_resources`, do not assume the data folder has it.

## What a build ships is more than the pins (2026-11-29)

- Rule: Check the interpreter, the packages that should no longer be there, and the C libraries inside the wheels. A clean `pip-audit` covers none of them.
- Why: With `pip-audit` clean, CPython 3.14.6 had 21 advisories listed in OSV (3.14.10 had 1), and the GIS wheels carried older curl, OpenSSL, expat, libpng and libtiff. `--collect-all PySide6` put all of Qt in the build, including Qt WebEngine, a browser engine MESA never loads; with `PySide6_Essentials` alone the collected Qt files went from 626 MB to 186 MB. pip does not uninstall a package that leaves a requirement file. And the three PySide6 wheels share files: uninstalling `PySide6` and `PySide6_Addons` from an existing environment left `PySide6_Essentials` unable to load, which a trial in a fresh environment could not show.
- How to apply: Before a release, look for a newer 3.14 and newer GIS wheels and look their versions up in OSV. Check the lowest macOS of a candidate wheel before pinning it (rasterio 1.5.2 would have raised it from 14 to 15). When dropping a package, add it to `LEFT_OUT` in `devtools/check_requirements.py`. Try a removal on an environment that has the old set, not only on a new one.

## Exit must take the same way out as the X (2026-11-29)

- Rule: A page's Exit button calls `mesa_shared.close_window(window)`. Never call a close function from the `webview` module, and never end the process from an Exit handler.
- Why: `webview.destroy_window` does not exist in pywebview 6.2.1. Every Exit raised `AttributeError`, and the fallback `os._exit(0)` closed Special focus and the editors without asking about unsaved edits, while the 2026-10-11 entry above assumed Exit ended in the closing hook. The tests of that hook called it directly, so nothing exercised the button. On a Mac two more things differ, read in the pywebview source and not yet tried on one: `window.destroy()` is `NSWindow.close`, which asks no closing handler, and `create_confirmation_dialog()` called from a closing handler waits for the main thread it is running on.
- How to apply: Test a way out of a window by using it. `tests/test_webview_exit.py` covers each window's Exit; after changing how a window closes, press Exit with an unsaved edit in a real window and answer Cancel first.

## A projection library upgrade can move results (2026-11-29)

- Rule: After changing pyproj or PROJ, run the whole processing from raw input with the old and the new set and compare every table, not only the tests.
- Why: With pyproj 3.8.0 (PROJ 9.8.1 for 9.5.1) the line corridors of the same project grew 0.07 to 0.17 % in area and the line segments went from 861 to 853. `processing_pipeline_run.py` buffers and cuts lines in EPSG:4087. PROJ 9.5.1 computed it with spherical formulas, so north-south distances were 0.67 % too long at 8 degrees north and 0.38 % at 60; 9.8.1 matches the ellipsoid. The new figures are the correct ones, and results from earlier releases differ from them. All other tables agreed to rounding noise (tbl_stacked 34 777 rows, tbl_flat 13 102), and 194 tests had passed without showing any of this.
- How to apply: Compare with rows matched by geometry, not by position: row order differs between runs. Say in the release notes when a library changes a figure a user may compare with an earlier run.

## Light in the 3D views (2026-11-29)

- Rule: Keep the generated 3D materials nearly matt (`_LANDSCAPE_SPECULAR_K` 0.005) and the lights low enough that a column top stays at or below its legend colour. Choose light values for the QGIS version in use, and look at a rendered picture before calling them right.
- Why: the user found the views too shiny. The shaders inside `qgis_3d.dll` (3.44.16 and 4.4.0) multiply the highlight by (shininess + 2) / 2, so ks 0.45 at shininess 48 under a key light of 1.25 added up to 14 where white is 1. QGIS 4 also lights in linear colour and clips at 1. A render of the old project showed a large white glare across the middle of the scene; column tops there were white, which on a pale background looks like columns without roofs and may be part of what was reported in August and November. With ks 0.005, shininess 16, key 0.7 and fill 0.25 the tops keep their colour. The four height limits went up three times at the same request.
- How to apply: Render a saved view without opening a window through a print layout: `QgsLayoutItem3DMap(layout)`, `setMapSettings` with the view's `<qgis3d>` element read into `Qgs3DMapSettings` (`resolveReferences(project)`), `setCameraPose` (centre relative to `settings.origin()`), then `QgsLayoutExporter.exportToImage`. Done with the OSGeo4W Python of QGIS 4.4.0; this supersedes the 2026-11-13 statement that a scene cannot be rendered offscreen. A large mosaic layer may take more than four minutes.
- Non-regression guarantee: `test_a_column_top_is_lit_no_brighter_than_its_legend_colour` fails on the previous values.

## ArcGIS files written without ArcGIS (2026-11-29)

- Rule: `arcgis_export.py` writes map files from Esri's CIM specification and from files ArcGIS Pro saved. Check every change both ways, and say that it has not been opened in ArcGIS until somebody has.
- Why: no ArcGIS is installed on the development machine, and the user chose to publish early and collect feedback. Checked on 2026-11-29: 2 763 objects in the three map files had only properties and enumeration values of the specification (github.com/Esri/cim-spec, docs/v3), all but two of the properties also occur in map and layer files saved by ArcGIS Pro 2.9 to 3.3, the geodatabase held all 793 999 rows and 27 columns of tbl_flat, and every layer referred to an existing feature class and field. Nothing of this shows how ArcGIS draws it.
- How to apply: When a user reports a fault, ask for a map file that ArcGIS Pro saved of the corrected layer and compare it object by object. The file geodatabase is written by GDAL's OpenFileGDB driver; integers are stored as 32 bit where they fit, else as double, so that ArcGIS Pro 3.0 reads them. Heights come from `qgis_results_project._group_landscape`, shared with the QGIS views: change them there.

## A colour after "=" is a comment to some config readers (2026-11-29)

- Rule: Read config.ini with `inline_comment_prefixes=(";",)` wherever a colour is read.
- Why: `distributable_map._read_classes` allowed "#" too, so `category_colour = #bd0026` read as empty and the web map always used the default colours. The template's colours equal the defaults, so nothing looked wrong; a test with another colour showed it. `mesa_shared.read_config` has the same setting and returns the colours as empty.
- How to apply: Take colours through `distributable_map._read_classes`, or open config.ini with ";" only.

## An in-process helper returns its window (2026-11-29)

- Rule: a helper in `INPROCESS_HELPERS` must return its top-level window from `run()`. The launcher keeps the reference; a PySide6 window with no parent and no reference is destroyed when the function returns.
- Why: `analysis_present.main()` ended with `window.show()` and returned nothing, so "Compare study areas" closed the viewer as soon as it was built. The log said "Comparison viewer initialised" and no error was raised. The code had been that way since the move to PySide6 in April 2026. As a script it worked, because `app.exec()` runs while the local variable is alive.
- How to apply: when adding or rewriting a helper, end `run()` with the window, and test it through the launcher or by collecting garbage after `run()` (`tests/test_comparison_window.py`). A log line saying a window was initialised does not show that it is on screen.

## A blocked map tile looks like a success (2026-11-29)

- Rule: every request to tile.openstreetmap.org carries a MESA user agent (`mesa_osm_tiles.build_osm_user_agent`). With contextily, pass it as `headers={"user-agent": ...}`.
- Why: the atlas preview showed "Access blocked" tiles. contextily identifies itself as `contextily-<random hex>`, and OSM answered that with HTTP 200, a placeholder image and an `x-blocked` header, so `raise_for_status` passed and the tile fallback never ran. The same tile requested under a MESA name came back as a real map.
- How to apply: when adding a basemap, look at the picture; a status code does not show a block. `report_generate._plot_basemap` still calls contextily without headers when `report_basemap_mode` is `contextily` or `auto`; the shipped value is `xyz`, which does not use contextily.

## A build that cannot start is not found by looking inside it (2026-11-29)

- Rule: Start every program of a build before anything else is done with it. Keep Tk out of the Windows build. A build step that cannot find a file it needs must fail, not note it.
- Why: Python 3.14.10 ships Tcl/Tk 9, whose script library lies in a zip inside the DLL (`//zipfs:/lib/tcl/tcl_library`). `build_all.py` asked Tcl where its data was, logged `[NOTE] Tcl data dir not found` and went on. The signed build of 2026-11-29 carried PyInstaller's tkinter start hook without the data, and `mesa.exe` stopped on `Tcl data directory ... not found` before any window. The build ended with exit 0, `verify_distribution()` passed, all six signatures were valid and the look inside found the right versions. Tk was there for one stale line, the hidden import of matplotlib's TkAgg backend; no MESA code imports tkinter, and the five helpers never carried it.
- How to apply: `TK_EXCLUDES` is part of both flag lists. `build_all.py` ends by running `devtools/smoke_start.py`: each program on a desktop that is never shown, in a job object, with a throwaway APPDATA; an error box, an early exit, a missing window or a changed distribution fails the build. Add a program to the build and to `smoke_start.py` together (a test compares the lists). After a new Python version, build and start before planning a release date.
- Non-regression guarantee: the start check reads the distribution only. It shows that the programs start, not that they work: a person still tries the build.

## The license has to travel with the program (2026-11-29)

- Rule: Every build carries `LICENSE.txt` and `licenses/`, and the program states owner and license. The words come from `mesa_constants` (`COPYRIGHT_LINE`, `LICENSE_ID`); a test compares the places that repeat them.
- Why: MESA was GPL-3.0 in the repository's `LICENSE` and in Zenodo's metadata, and nowhere a user would see it: the zips up to 5.7.1 had no license file, the About tab listed only other projects' licenses, README and wiki were silent and no copyright holder was named. Of the libraries' texts the build carried a part: the Qt wheels ship only a pointer for commercial buyers, and the vendored Leaflet had no license file.
- How to apply: `devtools/third_party_licenses.py` gathers the texts from the environment the build is made in, for both build scripts. When it warns `No license text for`, add the text to `devtools/license_texts/` and name the package in the script. A new vendored JavaScript library gets a `LICENSE` file beside it. The installer takes the whole distribution folder; do not add `licenses` to `[InstallDelete]`, the name is too common to delete in a folder the user chose.

## Zenodo refuses the parts but takes the file whole (2026-11-29)

- Rule: when the first part of a multipart upload answers 403, send the file in one request through the draft's bucket (`links.bucket` of the deposition). Do not retry a 403.
- Why: on 2026-11-29 every part was refused with 403 "Permission denied" and the draft made by the old deposit API answered 500 when read, as for the dmg on 2026-10-19. A draft made with `POST /api/records/<id>/versions` read normally and refused the parts all the same. The same token then uploaded 8 MB through the bucket in 6 s (1.3 MB/s). The script had retried each part twenty times in silence; seven minutes passed before anyone could know. This supersedes the advice of 2026-10-19 to go to the browser first; the browser remains the last resort.
- How to apply: `zenodo_release.py` does this itself (`put_whole`). A broken line then costs the whole file, so on a line as slow as on 2026-10-15 (15 KB/s) parts are still the only way, and why Zenodo refuses them is not known.

## A packaged worker runs mesa.py as __main__ (2026-11-29)

- Rule: `freeze_support()` is the first statement of the first `if __name__ == "__main__":` block in `mesa.py`; nothing that reads or writes the data folder may come before it. This adds to "Module-level config in mesa.py hangs spawned worker pools": the `__main__` guard protects a run from source, not a packaged one.
- Why: in a PyInstaller build a worker (and the resource tracker) starts the executable again and runs `mesa.py` as `__main__`; only `freeze_support()` takes it over. It was called in the block at the foot of the file, so every worker first ran `_bootstrap_config()`: workspace migration, seeding, the `config.ini` upgrade and the geocode-name migration. 5.7.1 shipped that way. In a test where the helper's data folder was not the default one and the default one was empty, a worker moved `config.ini`, `input` and `output` into the default folder during the pipeline run, which then failed. No path to that state was found through the launcher.
- How to apply: keep new start-up code below the call. A test from source does not show this by itself; `tests/test_packaged_worker_start.py` stands in for PyInstaller's hook, and a packaged build is checked by running the pipeline on a data folder other than the default.
- Non-regression guarantee: from source `freeze_support()` does nothing, and the main process of a packaged build passes it as before.

## An Inno Setup line may not begin with # (2026-11-29)

- Rule: in `devtools/mesa.iss`, keep `#13#10` and other character codes off the start of a line, also inside the `[Code]` section.
- Why: the preprocessor reads every line that begins with `#` as one of its directives. A continuation line beginning with `#13#10` stopped the compile with "Unknown preprocessor directive", after the whole program had been built and signed.
- How to apply: end the line before with the character code, or begin the new line with the text. `tests/test_build_installer.py` refuses such a line, so a run of the tests shows it before a compile does.

## The interpreter sets the lowest macOS (2026-11-29)

- Rule: before stating which macOS a build runs on, read `minos` from every Mach-O in the bundle (`otool -l`); the highest one is the requirement.
- Why: the pinned wheels allow macOS 14, and the documentation said so. The 5.8.0 build made with Homebrew's Python has 61 files with `minos` 27.0, among them `libssl`, `libcrypto`, `libsqlite3` and the `_socket` and `_hashlib` modules, because Homebrew's bottles are built for the system they are poured on. The published 5.7.1 image has 60 files at 26.0. Neither has been tried on an older macOS.
- How to apply: build a release from `.venv_compile` with a `uv`-managed CPython (devtools/MAC_BUILD.md), and check the bundle before writing a requirement into the release texts. Done the same day: a test build with uv's CPython 3.14.10 has `minos` 15.0 at the highest (27 PySide6 and shiboken files), ran the pipeline and the detailed report with basemaps, and opened its windows. Decided by the user: MESA is open for use from macOS 15, and macOS 27 is recommended. Nothing older than 27 has been tried.

## The user guide takes its figures from the local wiki (2026-11-29)

- Rule: pull `mesa.wiki` before running `build_user_guide.py`, and compare the figures with the committed documents afterwards.
- Why: rebuilding on the Mac, whose wiki copy was from June, dropped one figure with only a "Figure missing" line in the document and would have replaced twenty screenshots with older ones. The build ended with exit 0. This time the figures were taken from the committed .docx files, and the text alone changed.
- How to apply: after a rebuild, the set of files under `word/media/` should differ from the committed one only where a screenshot was meant to change.
