# Plans — pending work & ideas

Single index of work that is **decided but not yet done** and **ideas worth
considering**. The durable "why/how" lives in `learning.md`; this file is the
roadmap surface so a future session (or the other dev host) can pick something up
without re-deriving it from the code. Keep entries short; link to `learning.md`
or `file:line` for detail. Move an item to "Done" (or delete it) when it lands.

Lives in `plans_oversight/` alongside the other roadmap and overview documents —
moved off the repo root on 2026-08-12. Neither this file nor `learning.md` ships.
Full design documents for individual items live in `devtools/docs/`, which
`build_all.py` strips from the distribution wholesale.

---

## A. Pending — committed direction, not yet implemented

### A1. Settings store — Phase 2 (config.ini → live table)
- **Dropped 2026-11-04.** config.ini in the data folder stays the one settings
  store. Phase 1's table overlay was removed; instead MESA adds at startup the keys
  a newer version expects (`mesa_shared.upgrade_config_file`). See `learning.md`
  "config.ini is the one settings store" and history.md 2026-11-04.

### A2. basic_mosaic — Tier 2 (tiled overlay + membership dissolve)
- **State:** Tier 1 landed (spawn fix + snap knob + pre-flight gate). The
  single-threaded `polygonize` peak (~21.7 GB on the 3.53 M-asset run) is only
  *guarded* by the pre-flight gate, not *bounded*.
- **To do:** partition the metric AOI into tiles; node + polygonize per tile in
  parallel; reconcile tile-boundary faces by **asset-membership-signature
  dissolve** (tag each face with the set of covering assets; dissolve adjacent
  faces with identical signature) to remove the moiré seams that retired the old
  tiled path. This parallelises polygonize *and* bounds per-process memory, so the
  largest projects become runnable on small machines instead of just skipped.
- **Refs:** `learning.md` "Mosaic union reduction is spawn-bound";
  `devtools/docs/basic_mosaic_capacity.md`. The deleted `_mosaic_tile_worker` (git history)
  is a starting point but needs the membership-dissolve it never had.

### A3. Python 3.14 — finish validation
- **State:** the frozen build is **done** (2026-07-17): green PyInstaller build on
  3.14.6, toolchain pinned, `mesa.exe` launches and reports its version. See
  `learning.md` "First green frozen build on Python 3.14".
- **To do:** what remains is the *run*, not the build — a full from-scratch pipeline
  in the **compiled** app: Prep/import + intersect + tiles-to-completion + **lines +
  analysis**. The 3.14 source validation stopped during tiles, so lines and analysis
  have never executed on 3.14 in any form.
- **Refs:** `learning.md` "Python 3.14 validation run"; `requirements_compile_win.txt`.

### A4. basic_mosaic — post-Tier-1 measurement
- **State:** Tier 1 should cut the spawn-bound ~87 % reduction dramatically, but
  the actual post-change wall-clock has not been measured.
- **To do:** re-run basic_mosaic on the 3.53 M-asset project and fill the result
  into `devtools/docs/basic_mosaic_capacity.md` ("Expected effect" → measured).

### A5. Windows installer + splash (parity with the macOS .dmg)

- **State:** Windows ships a flattened onedir folder (2.19 GB) that the recipient
  must open to find `mesa.exe`. macOS already gets a signed, drag-to-Applications
  `.dmg` from `build_mac.py` (`_codesign_deep` → `make_dmg(app, out, f"MESA {ver}")`).
  Decided 2026-07-31 to close the gap with Inno Setup. Not to be landed until
  5.6.0 is tagged — a new build dependency the week of a release is the kind of
  risk one regrets. Still not started at 5.7.1 (2026-10-18); the signing route
  (Phase 3) is the part that needs a decision and lead time, see the
  certificate note.
- **2026-11-26:** Phase 3 is done by route 1: Microsoft passed the identity
  validation, and a full build was signed with Azure Artifact Signing
  (`MESA_SIGN=1`, `devtools/sign_win.py`). Phase 1 is written and compiled once:
  `devtools/mesa.iss` and `devtools/build_installer.py` gave a signed
  `MESA-5.7.1-setup.exe` of 1.36 GB in 8.3 min. Left of Phase 1: the acceptance
  test below (nobody has run the installer yet) and the hook in `build_all.py`.
  Phase 2 is not started.
- **2026-11-29:** the installer goes into 5.8.0 beside the zip. The acceptance test below is
  still to be done, and the publisher name in `mesa.iss` is still unconfirmed.
- **2026-11-27:** targeted for 5.8. `zenodo_release.py` handles the zip only
  and has to learn the installer if the installer is what gets published.
- **Why it is possible now:** two prerequisites arrived by other routes.
  `e5ddada` moved writable data to `<Documents>/MESA`, so an install into a
  read-only location works at all; before it, the app wrote next to the exe.
  `bf45e3f` made helper lookup search `<exe dir>/tools`, so the install layout
  must preserve that folder exactly or Classification and Tiles grey out again.
- **Measured starting point:** `tools/` 1.00 GB, `_internal/` 0.97 GB,
  `mesa.exe` 0.02 GB, `docs/` 0.03 GB. `system_resources/mesa.ico` exists.
  Inno Setup is *not* installed on the Windows build host.

**Phase 1 — installer, unsigned (~1 day).** New `devtools/mesa.iss` plus
`devtools/build_installer.py`, which stamps the version from `config.ini` and
calls `iscc`. Hook it into `build_all.py:main()` after `strip_developer_only_files()`
and before `append_build_history()` — the same position `make_dmg` occupies on
macOS, i.e. once the distribution is complete and stripped. Guard the missing
`iscc` the way `ensure_pyinstaller()` guards its own dependency: fail loudly, not
silently. Proposed settings, all reversible:

| Choice | Proposal | Reason |
| --- | --- | --- |
| Scope | per-user (`PrivilegesRequired=lowest`) | no UAC, no admin; analysts rarely have local admin |
| Directory | `%LocalAppData%\Programs\MESA` | follows the per-user convention |
| Compression | `lzma2/max`, `SolidCompression=yes` | 2.19 GB → ~1.2-1.5 GB; costs 10-20 min of build time |
| Shortcuts | Start menu always, desktop optional | ordinary expectation |
| Uninstall | removes the install directory **only** | `<Documents>/MESA` is the user's data and must survive — test this explicitly |
| Upgrade | fixed `AppId` GUID across versions | 5.7 replaces 5.6 instead of leaving two entries |

Acceptance: install on a host with no `.venv`, launch from the Start menu, run
Process on a restored package, uninstall, confirm `<Documents>/MESA` is untouched.

**Phase 2 — splash (~0.5 day).** Two layers, because one cannot do both jobs.
PyInstaller's `--splash` is an image painted by the bootloader before Python
starts: it covers the unpack wait, which is noticeable at 2.19 GB, and it cannot
be interactive. Static text only — product name, version, `GPL-3.0`, the wiki
URL as text. Anything clickable belongs in the **Welcome tab**, which already
exists and already carries wiki info-icons: put "import a data package to try
MESA" there, with a real link and ideally a button straight to Manage data →
Restore data.

**Phase 3 — code signing (procurement + ~2 h).** The only item that decides
whether the installer feels like the macOS one; see the certificate note below.
An unsigned installer can feel *worse* than today's zip, because SmartScreen's
"Windows protected your PC" appears at the moment of installing rather than
never.

- **Certificate note (2026-10-18):** still open at 5.7.1, which shipped as an
  unsigned zip. Three routes, not mutually exclusive, all ending in `signtool`
  signing the installer inside `build_all.py`:
  1. *Azure Trusted Signing.* Microsoft's own service, open to individuals, a
     small monthly fee, identity validated by Microsoft; a signed file gets
     SmartScreen trust at once. A validation attempt was started in 2026 and
     stalled on Microsoft's side: the verification call never came, although an
     open calendar had been indicated. Needs to be restarted or escalated.
  2. *Authenticode certificate from a CA* (DigiCert, Sectigo or similar). OV
     builds SmartScreen reputation over weeks of downloads; EV gives it at once
     but needs a hardware token or cloud HSM and costs more.
  3. *Microsoft Store as MSIX.* Microsoft signs, but distribution moves into the
     Store, and the data-folder and helper layout must pass its rules. Least
     suited to how MESA is used.
  Whichever route, plan for the vendor's identity process to take days and to
  stall: the macOS side lost a day on 2026-10-17 to Apple's agreement status
  after everything on our side was correct (see history.md).

- **Licence, settled 2026-07-31:** the repo is **GPL-3.0** (`LICENSE`, the full
  674-line text). Two consequences: the splash and the installer's About/licence
  page must name GPL-3.0 and ship `LICENSE` with the program, and binary
  distribution obliges us to keep the corresponding source available — satisfied
  by the public GitHub repo, but it stops being satisfied if a build is ever cut
  from unpublished sources. Note that MESA carries **no copyright line of its
  own** anywhere in the repo or the UI; the About tab lists third-party licences
  only. A copyright holder needs deciding before it can be printed on a splash.
  **Settled 2026-11-29:** `GPL-3.0-or-later`, Copyright (C) 2023-2026 Ragnvald Larsen. In place:
  About tab, `LICENSE.txt` and `licenses/` in every build, README, `READ ME FIRST.txt`, user
  guide, release texts. See A10 for what is left.
- **Risks:** `iscc` is a new build dependency; build time roughly doubles (add
  `MESA_BUILD_INSTALLER=0` for fast iterations); and the 2.19 GB becomes visible
  as disk *consumed* rather than merely downloaded, which raises the value of the
  helper-footprint work — `tools/` alone is 1.00 GB across five helpers that
  share most of the same GIS stack.

---

### A6. Special focus — one editing model for Lines and Analysis
- **State:** done in code 2026-10-11 — both tabs stage edits and write on Save, share one
  layout, and the report and Compare study areas say when a study area was edited after its
  analysis ran (`4e0877c`, `bbb14de`, `ba6c813`, `5530c7d`, `39da1a0`).
- **Exit fixed 2026-11-29:** it had never reached the prompt (learning.md "Exit must take the
  same way out as the X"). Cancel and OK tried in hidden windows with the answer supplied.
- **To do:** see the real dialog once (X and Exit with unsaved edits on each tab), on the Mac
  too; wiki text and the two screenshots.
- **Refs:** `devtools/docs/SPECIAL_FOCUS_REDESIGN_PLAN.md`.

### A7. Security update — for 5.8

- **State:** committed and pushed 2026-11-29. Not built, not released.
- **Done:** pillow, certifi, urllib3, geopy and setuptools raised (2026-11-27); Pillow reads only
  PNG and JPEG. Web windows escape all data, expose named functions only and load no script from
  the network. Python 3.14.10, pyogrio 0.13.0, rasterio 1.5.1, shapely 2.2.0, pyproj 3.8.0.
  `PySide6_Essentials` only (no Qt WebEngine). The build scripts refuse an older Python, a package
  that was left out, a Qt that does not load and anything differing from the pins.
- **Checked:** 202 tests; `pip-audit` clean (62 and 79 packages); real hidden windows; processing
  from raw input compared old against new (2026-11-29 in history.md).

Left:

1. The signed build is made and checked inside (2026-11-29). Left: a person tries the windows,
   the basemaps in the editors and GeoNode publishing in it.
2. On the Mac: Python 3.14.10, the two pip commands in `devtools/MAC_BUILD.md`, tests, build,
   and Exit and X with an unsaved edit.
3. 5.8.0 release notes: users of earlier versions should upgrade (image library and web
   windows); line corridors and segments are computed more accurately and differ from earlier
   results; Exit in Special focus asks again.
4. GitHub: switch on secret scanning push protection (offered, not done).
5. Still open in the libraries: curl, OpenSSL and expat inside the GIS wheels have advisories
   listed in OSV, and lxml's Windows wheel carries libxml2 2.11.9. No newer wheel changes this
   today, except rasterio 1.5.2 for expat at the cost of macOS 14. Look again before the release.
6. A restored package may replace the AI connection settings, config.ini and the QGIS project,
   and GeoNode accepts an http:// address. Decide whether either needs a warning.

---

### A8. Segmentation signature tiles depend on row order

- **State:** found 2026-11-29, not started.
- At coarse zoom the signature and cluster layers paint whichever cell comes last, and the row
  order of tbl_flat differs between runs, so the same data gives slightly different tiles. A
  fixed order (by cell code) or a stated aggregation rule would settle it.
- **Refs:** `code/tiles_create_raster.py` (`mesa_aggregation` "none").

---

### A9. ArcGIS export — first version out for feedback

- **State:** written 2026-11-29 (`code/arcgis_export.py`, stage 7), never opened in ArcGIS.
- **Open:** whether the map files import, whether the 3D scenes draw with their columns, colours
  and light, and whether the camera frames the area well. Say in the release notes that it is a
  first version and ask for reports.
- **Left out on purpose:** ArcMap and ArcScene (retired 2026-03-01), a project file (.aprx),
  online basemaps.
- **Refs:** learning.md "ArcGIS files written without ArcGIS".

---

### A10. Licenses — what is left

- **Texts for compiled libraries.** The packages with native code (GDAL, curl, OpenSSL, expat
  and others) do not ship every text. `licenses/README.txt` names the libraries; the texts would
  have to be fetched from each project and kept in `devtools/license_texts/`.
- **The hand-on web map.** `view.html` carries MESA's own page code, so a shared map folder
  carries GPL code. Decide whether that page should have a permissive license of its own, and say
  which in the folder's README.
- **Source files** have no license header. An SPDX line in each is cheap if wanted.
- **Affiliation.** Zenodo and the user guide name the Norwegian Environment Agency as the
  author's affiliation; the copyright line names the author alone. 38 commits carry the work
  address, so confirm with the employer that this is right.

---

## B. Ideas — candidates, not yet decided

- **Scalable processing — bounded-working-set partitioning & adaptive sizing
  (5.4+).** Generalises A2 (mosaic tiling) into one principle covering the
  **intersect** stage too, plus upgrades the scaling mechanism (`auto_tune.py`)
  from open-loop static guesses to closed-loop calibration + a runtime memory
  watchdog, so peak memory is *bounded* (small machines slow down instead of
  aborting; big machines ramp up without hubris). Also records why GPU (CUDA/Metal)
  is not the cross-platform lever, and a 2026-07 benchmark showing config-only
  mosaic tuning tops out at ~1.0–1.1×. Full design: `devtools/docs/SCALABLE_PROCESSING_PLAN.md`.
- **MESA processing server — hosted heavy compute (version 6).** A **separate
  portfolio component** (not a desktop change): users upload a project as the
  existing backup ZIP, a high-capacity Linux server runs the headless pipeline under
  full environment control (`fork` instead of spawn-bound `spawn`, huge RAM, pinned
  GEOS), and returns an output backup. Additive — **no desktop implications**;
  reuses backup upload/download + headless entry points. Builds on 5.4's scalable
  processing. Full design: `devtools/docs/CLOUD_PROCESSING_SERVER_PLAN.md`.
- **Snap-rounding default.** `mosaic_union_grid_size` is opt-in (0 = off). Once
  validated on a few datasets, consider a small default (e.g. 0.05 m) for the
  extra speed/robustness — it is safe in the metric mosaic CRS.
- **Mosaic memory watchdog.** The two-tier panic watchdog
  (`_start_panic_watchdog`) is not wired into the mosaic pool. Wiring it would let
  the extraction/reduction pools throttle under pressure (complements the
  pre-flight gate, which only fires at start).
- **Settings reset / force-defaults.** An explicit "reset to the shipped
  defaults" action for operators: today the startup upgrade only adds missing
  keys, and a changed default never reaches a key the data folder already has.
- **Geocode import naming.** Import names groups `geocode_001..N` sequentially, so
  importing a *different* source folder can collide with a previous import's
  names (refresh semantics overwrite them). A stable per-source naming scheme
  would let multiple imported sets coexist.
- **Dependabot vulnerabilities (14).** Low priority for a local, air-gapped app;
  GDAL/numpy are the oldest. Revisit if the threat model changes.
- **Progress bar should reflect real work, not flat per-stage weights.** The
  "Process all" progress bar does not track actual progress for large projects —
  e.g. it showed ~90% while the run was still in Stage 1 (the data-extent
  dissolve), i.e. ~5% of the real work. The self-calibrating weights
  (`tbl_stage_runtime.parquet`: mean of the last 5 clean runs per stage —
  data/tiles/lines/analysis) help, but (a) they mix wildly different dataset
  sizes (a tiny run's timing skews a huge run's bar), (b) the whole "data" stage
  is one band, so prep / intersect / flatten / backfill / segment are not shown
  individually, and (c) the dominant cost variable — the intersect chunk count
  (≈ assets × geocode density) — is not used. Fix direction: scale each stage's
  band by the run's concrete work units (intersect chunk count, flatten
  partition count, tile count) rather than flat historical means; split the
  "data" band into its sub-stages; and drive the bar inside the intersect band
  from the already-reported done/total chunks. Goal: a bar that is roughly true
  regardless of dataset size and geocode detail.

---

*Update rule: when an item lands, delete it here and ensure the durable record is
in `learning.md`. Add new pending/idea items to the matching section.*
