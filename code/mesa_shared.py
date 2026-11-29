# -*- coding: utf-8 -*-
"""Shared utilities for MESA helper scripts.

This module centralises functions that were previously duplicated across every
helper (find_base_dir, read_config, parquet_dir).  New helpers should import
from here; existing helpers can migrate incrementally.

Intentionally stdlib-only so it is always safe to import early, before
optional GIS dependencies are loaded.
"""

from __future__ import annotations

import base64
import configparser
import os
import re
import sys
from pathlib import Path
from typing import Optional

# The picture formats MESA has Pillow read: map tiles and its own figures. Pillow picks a
# decoder from a file's content, so an open() without this reaches every decoder it has.
PILLOW_FORMATS = ("PNG", "JPEG")


def set_windows_app_user_model_id(app_id: str = "com.mindland.mesa") -> None:
    """Windows taskbar: give this process an explicit AppUserModelID so the
    taskbar shows MESA's own icon and groups MESA windows together, instead of a
    generic (blank) placeholder. Frozen (PyInstaller) builds otherwise inherit a
    loader identity and the taskbar button comes up iconless even though
    setWindowIcon is set. No-op off Windows and fully guarded; call once per
    process, before any window is shown. Every MESA process (main app + separate
    helper exes) uses the SAME id so their windows group under one MESA icon.
    See learning.md "Windows taskbar icon needs an explicit AppUserModelID".
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(str(app_id))
    except Exception:
        pass


def set_window_taskbar_icon(hwnd: int, icon_resource: str,
                            app_id: str = "com.mindland.mesa") -> bool:
    """Attach an explicit AppUserModelID + icon resource to one window's shell
    property store, so the taskbar has an icon to draw at the moment it creates
    the button.

    Windows decides a taskbar button's icon when the button is created and does
    NOT pick up the window icon afterwards, so a Qt window can show the right
    icon in its title bar and thumbnail while the taskbar button stays blank.
    (Re-registering the button — hide/show — makes the shell re-read it, which
    is the manual workaround this replaces.)

    ``icon_resource`` is a shell icon reference: ``"C:\\path\\app.exe,0"`` for an
    exe's embedded icon, or a plain path to an .ico file. Must be called from the
    window's OWN process (the property store is read-only cross-process) and
    before the window is first shown. Windows-only, fully guarded.
    See learning.md "Windows taskbar button icon is fixed at button creation".
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        import ctypes
        from ctypes import wintypes, POINTER, byref, c_void_p, c_ushort

        ole32 = ctypes.windll.ole32
        shell32 = ctypes.windll.shell32

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                        ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]

        class PROPERTYKEY(ctypes.Structure):
            _fields_ = [("fmtid", GUID), ("pid", ctypes.c_ulong)]

        class PROPVARIANT(ctypes.Structure):
            _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort),
                        ("r3", c_ushort), ("val", c_void_p), ("val2", c_void_p)]

        def guid(s):
            g = GUID()
            ole32.CLSIDFromString(ctypes.c_wchar_p(s), byref(g))
            return g

        IID_IPropertyStore = guid("{886d8eeb-8cf2-4446-8d02-cdba1dbdcf99}")
        FMTID = guid("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}")
        PID_APPID, PID_ICON = 5, 3
        VT_LPWSTR = 31

        ole32.CoInitialize(None)  # S_FALSE when already initialised — harmless
        ole32.CoTaskMemAlloc.restype = c_void_p
        ole32.CoTaskMemAlloc.argtypes = [ctypes.c_size_t]

        store = c_void_p()
        hr = shell32.SHGetPropertyStoreForWindow(
            wintypes.HWND(hwnd), byref(IID_IPropertyStore), byref(store))
        if hr != 0 or not store:
            return False

        vtbl = ctypes.cast(store, POINTER(POINTER(c_void_p))).contents
        SetValue = ctypes.WINFUNCTYPE(
            ctypes.c_long, c_void_p, POINTER(PROPERTYKEY), POINTER(PROPVARIANT))(vtbl[6])
        Commit = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p)(vtbl[7])
        Release = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(vtbl[2])

        def put(pid, value):
            key = PROPERTYKEY()
            key.fmtid = FMTID
            key.pid = pid
            buf = ctypes.create_unicode_buffer(value)
            nbytes = (len(value) + 1) * ctypes.sizeof(ctypes.c_wchar)
            mem = ole32.CoTaskMemAlloc(nbytes)
            if not mem:
                return -1
            ctypes.memmove(mem, buf, nbytes)
            pv = PROPVARIANT()
            pv.vt = VT_LPWSTR
            pv.val = mem
            return SetValue(store, byref(key), byref(pv))

        ok = (put(PID_APPID, app_id) == 0) and (put(PID_ICON, icon_resource) == 0)
        Commit(store)
        Release(store)
        return ok
    except Exception:
        return False


def ensure_bundled_geo_data() -> None:
    """Point PROJ/GDAL at the data bundled with pyproj/pyogrio, so a machine-wide
    ``PROJ_LIB`` or ``GDAL_DATA`` from another install (PostgreSQL/PostGIS, QGIS,
    OSGeo4W) cannot feed MESA an incompatible ``proj.db`` — the cause of
    "DATABASE.LAYOUT.VERSION.MINOR ... a number >= 6 is expected. It comes from
    another PROJ installation." Idempotent and fully guarded; must run before
    geopandas/pyproj/rasterio load. Uses importlib to locate the packages without
    importing them (keeps this stdlib-only module light and avoids early PROJ init).
    """
    import importlib.util
    try:
        spec = importlib.util.find_spec("pyproj")
        if spec and spec.origin:
            proj_dir = os.path.join(os.path.dirname(spec.origin), "proj_dir", "share", "proj")
            if os.path.exists(os.path.join(proj_dir, "proj.db")):
                os.environ["PROJ_DATA"] = proj_dir
                os.environ["PROJ_LIB"] = proj_dir  # legacy name still read by some GDAL builds
    except Exception:
        pass
    try:
        for _pkg in ("pyogrio", "rasterio"):
            spec = importlib.util.find_spec(_pkg)
            if spec and spec.origin:
                gd = os.path.join(os.path.dirname(spec.origin), "gdal_data")
                if os.path.isdir(gd):
                    os.environ["GDAL_DATA"] = gd
                    break
    except Exception:
        pass


# Run at import: helpers import mesa_shared before geopandas, so this repairs a
# polluted PROJ/GDAL environment before the GIS stack initialises.
ensure_bundled_geo_data()


def find_base_dir(cli_arg: Optional[str] = None) -> Path:
    """Locate the MESA project root in all execution modes.

    Search order:
    1. ``MESA_BASE_DIR`` environment variable (set by mesa.py launcher).
    2. ``cli_arg`` (value passed via ``--workdir`` or similar CLI flag).
    3. Directory of the frozen executable (PyInstaller onedir/onefile).
    4. Directory of the calling script (``__file__``).
    5. Current working directory.
    6. Walking up 5 levels from each candidate looking for a directory that
       contains *all three* of ``config.ini``, ``output/``, and ``input/``.

    Returns the best match or the first candidate if no match is found.
    """
    candidates: list[Path] = []

    env_base = os.environ.get("MESA_BASE_DIR")
    if env_base:
        candidates.append(Path(env_base))
    if cli_arg:
        candidates.append(Path(cli_arg))

    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent)

    try:
        frame = sys._getframe(1)
        caller_file = frame.f_globals.get("__file__")
        if caller_file:
            here = Path(caller_file).resolve()
            candidates.append(here.parent)
            candidates.append(here.parent.parent)
    except Exception:
        pass

    candidates.append(Path(os.getcwd()).resolve())

    def _normalize(p: Path) -> Path:
        """Walk up to the project root if *p* is inside a known sub-folder."""
        try:
            p = p.resolve()
        except Exception:
            pass
        if p.name.lower() in ("tools", "system", "code"):
            p = p.parent
        q = p
        for _ in range(5):
            if (q / "config.ini").exists() and (q / "output").exists() and (q / "input").exists():
                return q
            q = q.parent
        return p

    seen: set[Path] = set()
    for candidate in candidates:
        root = _normalize(candidate)
        try:
            key = root.resolve()
        except Exception:
            key = root
        if key in seen:
            continue
        seen.add(key)
        if (root / "config.ini").exists():
            return root

    # Fallback: return normalised first candidate
    return _normalize(candidates[0]) if candidates else Path.cwd()


def read_config(base_dir: Path) -> configparser.ConfigParser:
    """Read ``config.ini`` from *base_dir* (flat layout), falling back to the
    legacy ``system/config.ini`` location.

    Uses ``inline_comment_prefixes=(';', '#')`` and ``strict=False`` to
    tolerate the hand-edited config files used in this project.
    """
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), strict=False)
    for candidate in (base_dir / "config.ini", base_dir / "system" / "config.ini"):
        if candidate.exists():
            try:
                cfg.read(candidate, encoding="utf-8")
            except Exception:
                cfg.read(candidate)
            break
    return cfg


# ---------------------------------------------------------------------------
# config.ini upgrade: add what a newer version expects, never change a value
# ---------------------------------------------------------------------------
_CFG_SECTION_RE = re.compile(r"^\[([^\]]+)\]\s*$")
_CFG_KEY_RE = re.compile(r"^([^\s;#\[=:][^=:]*?)\s*[=:]")


def _config_layout(lines: list) -> list:
    """Map config.ini lines to sections and keys, the way configparser reads them.

    Each section is {name, header, lead, keys, order}; each key (lower-cased, as
    configparser's optionxform does) is {start, line, end}: the first line of the
    comment block directly above it, its own line, and the line after its last
    continuation. Lines before the first header form a section named None.
    """
    sections = [{"name": None, "header": None, "lead": 0, "keys": {}, "order": []}]
    comment_start = None
    last_key = None
    for i, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        current = sections[-1]
        m = _CFG_SECTION_RE.match(line)
        if m:
            sections.append({"name": m.group(1).strip(), "header": i,
                             "lead": i if comment_start is None else comment_start,
                             "keys": {}, "order": []})
            comment_start = last_key = None
            continue
        if not stripped:
            comment_start = last_key = None
            continue
        if stripped[0] in "#;":
            if comment_start is None:
                comment_start = i
            last_key = None
            continue
        if line[0] in " \t" and last_key is not None:
            current["keys"][last_key]["end"] = i + 1
            continue
        m = _CFG_KEY_RE.match(line)
        key = m.group(1).strip().lower() if m else None
        if key and key not in current["keys"]:
            current["keys"][key] = {"start": i if comment_start is None else comment_start,
                                    "line": i, "end": i + 1}
            current["order"].append(key)
            last_key = key
        else:
            last_key = None
        comment_start = None
    return sections


def upgrade_config_file(target: Path, template: Path) -> list:
    """Add to *target* every section and key the shipped *template* has and it lacks.

    A newer MESA may expect settings an older data folder's config.ini does not
    have. Each missing key is copied with the comment block above it and placed
    after the nearest preceding key the two files share; a missing section is
    appended whole. Existing values, comments and line endings are never changed,
    so the user's and Tune processing's values always win. Returns the added keys
    as "section.key"; writes nothing when nothing is missing or both paths are the
    same file (running from source).
    """
    target, template = Path(target), Path(template)
    if not target.is_file() or not template.is_file():
        return []
    if os.path.samefile(target, template):
        return []
    raw = target.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    tpl = template.read_text(encoding="utf-8-sig").splitlines()
    tpl_sections = _config_layout(tpl)
    added: list = []

    def _terminate(idx: int) -> None:
        if idx > 0 and not lines[idx - 1].endswith(("\n", "\r")):
            lines[idx - 1] += nl

    for n, tsec in enumerate(tpl_sections):
        name = tsec["name"]
        if name is None:
            continue
        have = next((s for s in _config_layout(lines) if s["name"] == name), None)
        if have is None:
            stop = tpl_sections[n + 1]["lead"] if n + 1 < len(tpl_sections) else len(tpl)
            block = tpl[tsec["lead"]:stop]
            while block and not block[-1].strip():
                block.pop()
            _terminate(len(lines))
            if lines and lines[-1].strip():
                lines.append(nl)
            lines.extend(b + nl for b in block)
            added.extend(f"{name}.{k}" for k in tsec["order"])
            continue
        for pos, key in enumerate(tsec["order"]):
            have = next(s for s in _config_layout(lines) if s["name"] == name)
            if key in have["keys"]:
                continue
            anchor = have["header"] + 1
            for prev in reversed(tsec["order"][:pos]):
                if prev in have["keys"]:
                    anchor = have["keys"][prev]["end"]
                    break
            entry = tsec["keys"][key]
            comments = tpl[entry["start"]:entry["line"]]
            # A group comment the target already has right below the anchor is
            # shared, not repeated: the key goes in under it.
            nxt = anchor
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            shared = 0
            while (shared < len(comments) and nxt + shared < len(lines)
                   and lines[nxt + shared].strip() == comments[shared].strip()):
                shared += 1
            if shared:
                anchor = nxt + shared
                comments = comments[shared:]
            block = comments + tpl[entry["line"]:entry["end"]]
            if comments and not shared:
                block = [""] + block
                if anchor < len(lines) and lines[anchor].strip():
                    block.append("")
            _terminate(anchor)
            lines[anchor:anchor] = [b + nl for b in block]
            added.append(f"{name}.{key}")

    if added:
        tmp = target.with_name(target.name + ".upgrading")
        tmp.write_bytes((b"\xef\xbb\xbf" if bom else b"") + "".join(lines).encode("utf-8"))
        os.replace(tmp, target)
    return added


def mesa_version_label(cfg: configparser.ConfigParser) -> str:
    """Return a filesystem-safe MESA version string from config, or ``"dev"``.

    Reads ``mesa_version`` (preferred) or ``version`` from ``[DEFAULT]`` and
    normalises spaces to underscores so it is safe in a User-Agent string.
    """
    try:
        default = cfg["DEFAULT"] if "DEFAULT" in cfg else {}
        for option in ("mesa_version", "version"):
            value = default.get(option)  # type: ignore[union-attr]
            if value:
                cleaned = str(value).strip().replace(" ", "_")
                if cleaned:
                    return cleaned
    except Exception:
        pass
    return "dev"


def parquet_dir(base_dir: Path, cfg: Optional[configparser.ConfigParser] = None) -> Path:
    """Return (and create if needed) the GeoParquet output directory.

    Respects the ``parquet_folder`` key under ``[DEFAULT]`` in *cfg*, falling
    back to ``output/geoparquet``.
    """
    rel = "output/geoparquet"
    if cfg is not None:
        try:
            if "DEFAULT" in cfg:
                rel = str(cfg["DEFAULT"].get("parquet_folder", rel)).strip() or rel
        except Exception:
            pass
    out = (base_dir / rel).resolve()
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return out


def read_geoparquet(path, columns=None, filters=None):
    """Read GeoParquet, tolerating a file that lacks the schema-level 'geo' header.

    GeoParquet records the geometry column twice over: a schema-level ``geo``
    key, which ``gpd.read_parquet`` requires, and per-field geoarrow extension
    metadata. A writer that assembles its schema through pyarrow gets the second
    for free and loses the first, producing a file that is complete — geometry
    and CRS both survive — but that geopandas refuses outright with "Missing geo
    metadata". Recover through Arrow rather than failing the run.

    Imports geopandas lazily so this module stays safe to import early.
    See learning.md "GeoParquet metadata lives in two places".
    """
    import geopandas as gpd

    kwargs = {}
    if columns is not None:
        kwargs["columns"] = list(columns)
    if filters is not None:
        kwargs["filters"] = filters
    try:
        return gpd.read_parquet(path, **kwargs)
    except Exception as exc:
        message = str(exc)
        if "Missing geo metadata" not in message and "Use pandas.read_parquet" not in message:
            raise

    import pyarrow.parquet as pq

    if columns is not None:
        present = set(pq.read_schema(path).names) if Path(str(path)).is_file() else None
        if present is not None:
            kwargs["columns"] = [c for c in columns if c in present]
    table = pq.read_table(path, **kwargs)
    try:
        return gpd.GeoDataFrame.from_arrow(table)
    except Exception:
        # No geoarrow metadata either — a genuinely non-spatial table.
        return gpd.GeoDataFrame(table.to_pandas(), geometry=None, crs=None)


# ---------------------------------------------------------------------------
# Leaflet vendor inlining
#
# All map views in MESA load HTML inline via pywebview (`html=...`), which
# means the document has no base URL and relative paths to JS/CSS/images do
# not resolve. We therefore inline the vendored Leaflet bundle as <style>
# and <script> blocks, with image references rewritten to data: URLs so the
# whole UI loads with zero network access.
# ---------------------------------------------------------------------------

_LEAFLET_BUNDLE_CACHE: dict[str, "LeafletBundle"] = {}

_IMAGE_MIME = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
}


# ---------------------------------------------------------------------------
# Generated geocode group names (H3_R07, QDGC_L06)
# ---------------------------------------------------------------------------
# The level is zero-padded to two digits so names sort in level order as plain
# strings. Only the group label is MESA's; the cell codes stay in the H3 / QDGC
# libraries' own formats. See learning.md "Generated geocode names are zero-padded".
_LEGACY_GRID_NAME_RE = re.compile(r"^(H3_R|QDGC_L)(\d)$")
_LEGACY_GRID_TOKEN_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(h3_r|qdgc_l)(\d)(?![A-Za-z0-9])")
# RE2 (pyarrow) spelling of _LEGACY_GRID_NAME_RE; "\10\2" is group 1, a literal 0, group 2.
_LEGACY_GRID_NAME_RE2 = r"^(H3_R|QDGC_L)(\d)$"
_LEGACY_GRID_NAME_RE2_REPL = r"\10\2"
_LEGACY_GRID_FILE_RE = re.compile(r"^(H3_R|QDGC_L)(\d)((?:_[^/\\]*)?\.(?:mbtiles|parquet))$")


def h3_group_name(resolution: int) -> str:
    """Geocode group name for an H3 resolution (0-15), e.g. 7 -> 'H3_R07'."""
    return f"H3_R{int(resolution):02d}"


def qdgc_group_name(level: int) -> str:
    """Geocode group name for a QDGC level (0-12), e.g. 6 -> 'QDGC_L06'."""
    return f"QDGC_L{int(level):02d}"


def canonical_geocode_group_name(name) -> str:
    """Map a pre-5.7 generated name ('H3_R7') to its padded form; others unchanged."""
    s = str(name)
    return _LEGACY_GRID_NAME_RE.sub(lambda m: f"{m.group(1)}0{m.group(2)}", s)


def _canonical_grid_tokens(text: str) -> str:
    """Pad legacy grid names inside free text such as a comma-separated config list."""
    return _LEGACY_GRID_TOKEN_RE.sub(lambda m: f"{m.group(1).upper()}0{m.group(2)}", text)


def _geoparquet_dir_for(base_dir: Path) -> Path:
    sub = "output/geoparquet"
    try:
        cp = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), strict=False, interpolation=None)
        cp.read(Path(base_dir) / "config.ini", encoding="utf-8")
        sub = (cp["DEFAULT"].get("parquet_folder", sub) or sub).strip()
    except Exception:
        pass
    p = Path(sub)
    return p if p.is_absolute() else Path(base_dir) / p


def _legacy_geocode_names_pending(base_dir: Path) -> bool:
    """Cheap gate: small reads and directory listings only, never the big tables."""
    base = Path(base_dir)
    gpq = _geoparquet_dir_for(base)
    try:
        import pyarrow.parquet as pq

        grp = gpq / "tbl_geocode_group.parquet"
        if grp.is_file():
            names = pq.read_table(grp, columns=["name_gis_geocodegroup"]).column(0).to_pylist()
            if any(_LEGACY_GRID_NAME_RE.match(str(n)) for n in names if n is not None):
                return True
    except Exception:
        pass
    for folder in (base / "output" / "mbtiles", gpq / "tbl_segmentation"):
        try:
            if any(_LEGACY_GRID_FILE_RE.match(p.name) for p in folder.iterdir()):
                return True
        except Exception:
            pass
    for text_file in (base / "config.ini",):
        try:
            for line in text_file.read_text(encoding="utf-8").splitlines():
                if not line.lstrip().startswith(("#", ";")) and _LEGACY_GRID_TOKEN_RE.search(line):
                    return True
        except Exception:
            pass
    return False


def _rewrite_parquet_legacy_names(path: Path) -> bool:
    """Pad legacy grid names in every string column of one parquet file.

    Streams row group by row group and writes the original Arrow schema back, so
    geometry stays as WKB bytes and the schema-level 'geo' header survives.
    Returns True when '<name>.renaming' was written; the caller swaps it in once
    the source handle is closed (Windows will not replace an open file).
    """
    import pyarrow.parquet as pq

    with open(path, "rb") as fh:
        return _rewrite_parquet_legacy_names_open(pq.ParquetFile(fh), path)


def _rewrite_parquet_legacy_names_open(pf, path: Path) -> bool:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    schema = pf.schema_arrow

    def _is_text(t) -> bool:
        if pa.types.is_dictionary(t):
            t = t.value_type
        return pa.types.is_string(t) or pa.types.is_large_string(t)

    text_cols = [f.name for f in schema if _is_text(f.type)]
    if not text_cols:
        return False

    def _fix(arr):
        if pa.types.is_dictionary(arr.type):
            return pa.DictionaryArray.from_arrays(arr.indices, _fix(arr.dictionary))
        return pc.replace_substring_regex(arr, _LEGACY_GRID_NAME_RE2, _LEGACY_GRID_NAME_RE2_REPL)

    def _has_legacy(arr) -> bool:
        if pa.types.is_dictionary(arr.type):
            arr = arr.dictionary
        return bool(pc.any(pc.match_substring_regex(arr, _LEGACY_GRID_NAME_RE2)).as_py() or False)

    found = False
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=text_cols)
        if any(_has_legacy(chunk) for col in t.columns for chunk in col.chunks):
            found = True
            break
    if not found:
        return False

    compression = "snappy"
    try:
        if pf.metadata.num_row_groups:
            compression = str(pf.metadata.row_group(0).column(0).compression).lower()
    except Exception:
        pass
    tmp = path.with_name(path.name + ".renaming")
    with pq.ParquetWriter(tmp, schema, compression=compression) as writer:
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            for name in text_cols:
                i = t.schema.get_field_index(name)
                col = t.column(i)
                t = t.set_column(i, t.schema.field(i), pa.chunked_array([_fix(c) for c in col.chunks], type=col.type))
            writer.write_table(t)
    return True


def migrate_geocode_group_names(base_dir, log=None) -> dict:
    """Rename pre-5.7 generated geocode groups (H3_R7 -> H3_R07) throughout a project.

    Idempotent and cheap when there is nothing to do. tbl_geocode_group is rewritten
    last, so an interrupted run leaves the gate open and is completed next time.
    Returns counts of what was changed.
    """
    base = Path(base_dir)
    summary = {"tables": 0, "files": 0, "config": 0}
    if not _legacy_geocode_names_pending(base):
        return summary

    def _log(msg: str) -> None:
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    gpq = _geoparquet_dir_for(base)
    _log("Geocode names: renaming pre-5.7 H3/QDGC groups to zero-padded names (e.g. H3_R7 -> H3_R07) …")

    # Files named after a group. An existing padded file is newer output, so it wins.
    for folder in (gpq / "tbl_segmentation", base / "output" / "mbtiles"):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            m = _LEGACY_GRID_FILE_RE.match(p.name)
            if not m:
                continue
            target = p.with_name(f"{m.group(1)}0{m.group(2)}{m.group(3)}")
            try:
                if target.exists():
                    p.unlink()
                    _log(f"Geocode names: removed stale {p.name} ({target.name} already exists).")
                else:
                    os.replace(p, target)
                summary["files"] += 1
            except Exception as exc:
                _log(f"Geocode names: could not rename {p.name}: {exc}")
                continue
            if target.suffix == ".mbtiles" and target.exists():
                try:
                    import sqlite3

                    con = sqlite3.connect(target)
                    try:
                        rows = con.execute("SELECT name, value FROM metadata").fetchall()
                        for key, value in rows:
                            if isinstance(value, str):
                                new = _canonical_grid_tokens(value)
                                if new != value:
                                    con.execute("UPDATE metadata SET value=? WHERE name=?", (new, key))
                        con.commit()
                    finally:
                        con.close()
                except Exception as exc:
                    _log(f"Geocode names: metadata of {target.name} not updated: {exc}")

    # Tables. tbl_geocode_group goes last: it is the gate's marker.
    group_table = gpq / "tbl_geocode_group.parquet"
    tables = [p for p in sorted(gpq.rglob("*.parquet")) if p.resolve() != group_table.resolve()] if gpq.is_dir() else []
    if group_table.is_file():
        tables.append(group_table)
    for p in tables:
        try:
            if _rewrite_parquet_legacy_names(p):
                os.replace(p.with_name(p.name + ".renaming"), p)
                summary["tables"] += 1
                _log(f"Geocode names: updated {p.relative_to(gpq) if gpq in p.parents else p.name}")
        except Exception as exc:
            _log(f"Geocode names: could not update {p.name}: {exc}")

    # config.ini values (lists such as segment_geocode_layer); comments are left alone.
    cfg_path = base / "config.ini"
    try:
        with open(cfg_path, "r", encoding="utf-8", newline="") as fh:
            lines = fh.read().splitlines(keepends=True)
        changed = 0
        for i, line in enumerate(lines):
            if line.lstrip().startswith(("#", ";")):
                continue
            new = _canonical_grid_tokens(line)
            if new != line:
                lines[i] = new
                changed += 1
        if changed:
            with open(cfg_path, "w", encoding="utf-8", newline="") as fh:
                fh.write("".join(lines))
            summary["config"] = changed
            _log(f"Geocode names: updated {changed} line(s) in config.ini")
    except Exception:
        pass

    _log(
        f"Geocode names: done — {summary['tables']} table(s), {summary['files']} file(s), "
        f"{summary['config']} config line(s)."
    )
    return summary


def choose_primary_geocode(available_groups, *, prefer: str = "basic_mosaic") -> str:
    """Pick the geocode group that downstream consumers should treat as the
    project's primary analytical unit.

    When `prefer` (default `basic_mosaic`) is in `available_groups`, return it.
    Otherwise return the first sorted group name — sorted lexicographically,
    which puts H3_R06 < H3_R07 < … < H3_R10 ahead of arbitrary imported set
    names. That ordering relies on the zero-padded names from
    `h3_group_name()`; see learning.md "Generated geocode names are zero-padded".
    It matches operator intuition that the coarsest-resolution H3
    grid covers the most area and is the safest fallback when the
    asset-shaped mosaic is absent.

    Returns an empty string when `available_groups` is empty so callers can
    short-circuit cleanly without raising.
    """
    if not available_groups:
        return ""
    groups = [str(g).strip() for g in available_groups if str(g).strip()]
    if prefer and prefer in groups:
        return prefer
    return sorted(groups)[0] if groups else ""


class LeafletBundle:
    """Inline-ready Leaflet + Leaflet-Draw assets, plus an offline banner.

    Two ready-to-paste fragments:

    - ``head_block``: drop inside ``<head>`` (CSS + JS for Leaflet[+draw],
      banner CSS, and the online/offline wiring script).
    - ``body_open``: drop right after ``<body>`` (the banner ``<div>``).
    """

    def __init__(self, head_block: str, body_open: str) -> None:
        self.head_block = head_block
        self.body_open = body_open


def vendor_dir(library: str, filename: str, base_dir: Optional[Path] = None) -> Path:
    """The folder holding a vendored web library, the program's own copy first.

    These scripts run inside MESA's windows, so they come from the program. The
    data folder's system_resources is the copy seeded on a first start: never
    updated, so after an upgrade it lacks newer libraries. It is searched last.
    """
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if getattr(sys, "_MEIPASS", ""):
            roots.append(Path(sys._MEIPASS))
        # A helper in tools/ finds the program's templates in ../_internal.
        roots.extend([exe_dir / "_internal", exe_dir.parent / "_internal", exe_dir, exe_dir.parent])
    here = Path(__file__).resolve().parent
    roots.extend([here.parent, here])
    if base_dir is not None:
        roots.append(Path(base_dir))
    candidates = [root / "system_resources" / "vendor" / library for root in roots]
    for cand in candidates:
        if (cand / filename).is_file():
            return cand
    # Fallback to the first candidate so the FileNotFoundError below names a useful path.
    return candidates[0]


def vendored_script(library: str, filename: str, base_dir: Optional[Path] = None) -> str:
    """A vendored script as an inline <script> block."""
    text = (vendor_dir(library, filename, base_dir) / filename).read_text(encoding="utf-8")
    return f"<script>\n{text}\n</script>"


def _inline_css_images(css_text: str, images_dir: Path) -> str:
    """Rewrite ``url(...)`` references in *css_text* to base64 data URLs.

    Only rewrites references whose path is ``images/<filename>`` (Leaflet's
    own convention). Anything else (e.g. ``url(#default#VML)``) is left alone.
    """

    pattern = re.compile(r"url\(\s*(['\"]?)images/([^'\")\s]+)\1\s*\)")

    def _repl(match: "re.Match[str]") -> str:
        filename = match.group(2)
        path = images_dir / filename
        if not path.is_file():
            return match.group(0)
        mime = _IMAGE_MIME.get(path.suffix.lower(), "application/octet-stream")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"url('data:{mime};base64,{encoded}')"

    return pattern.sub(_repl, css_text)


def leaflet_bundle(base_dir: Optional[Path] = None, *, include_draw: bool = True,
                   offline_banner: bool = True) -> LeafletBundle:
    """Return inline-ready Leaflet assets, cached per argument set.

    Pass ``include_draw=False`` for views that don't need the line/polygon
    editing controls — saves ~70 KB of inlined JS. ``offline_banner=False`` is
    for views whose map tiles are not cached, so the banner's text would be wrong.
    """
    cache_key = f"{base_dir or ''}|{int(include_draw)}|{int(offline_banner)}"
    cached = _LEAFLET_BUNDLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    vendor = vendor_dir("leaflet", "leaflet.js", base_dir)
    images = vendor / "images"

    leaflet_css = _inline_css_images((vendor / "leaflet.css").read_text(encoding="utf-8"), images)
    leaflet_js = (vendor / "leaflet.js").read_text(encoding="utf-8")

    head_parts = [f"<style>\n{leaflet_css}\n</style>"]
    script_parts = [f"<script>\n{leaflet_js}\n</script>"]

    if include_draw:
        draw_css = _inline_css_images(
            (vendor / "leaflet.draw.css").read_text(encoding="utf-8"), images
        )
        draw_js = (vendor / "leaflet.draw.js").read_text(encoding="utf-8")
        head_parts.append(f"<style>\n{draw_css}\n</style>")
        script_parts.append(f"<script>\n{draw_js}\n</script>")

    # Banner shown when the WebView reports offline. Kept stylistically neutral
    # so it works regardless of the host page's theme.
    banner_css = """
<style>
#mesa-offline-banner {
  position: fixed; top: 0; left: 0; right: 0; z-index: 10000;
  display: none; padding: 6px 12px;
  background: #b95c00; color: #fff;
  font: 12px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,.25);
}
#mesa-offline-banner.is-visible { display: block; }
body.mesa-has-offline-banner { padding-top: 28px; }
</style>
""".strip()
    head_parts.append(banner_css)

    banner_html = (
        '<div id="mesa-offline-banner" role="status" aria-live="polite">'
        'Offline - showing cached map tiles only. Pan to areas you have viewed online before.'
        '</div>'
    )

    banner_script = """
<script>
(function () {
  function applyState() {
    var el = document.getElementById('mesa-offline-banner');
    if (!el) return;
    var offline = (typeof navigator !== 'undefined') && navigator.onLine === false;
    el.classList.toggle('is-visible', offline);
    document.body.classList.toggle('mesa-has-offline-banner', offline);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', applyState);
  } else {
    applyState();
  }
  window.addEventListener('online', applyState);
  window.addEventListener('offline', applyState);
})();
</script>
""".strip()

    if not offline_banner:
        head_parts.remove(banner_css)
        banner_script = banner_html = ""
    head_block = "\n".join(head_parts + script_parts + [banner_script])
    bundle = LeafletBundle(head_block=head_block, body_open=banner_html)
    _LEAFLET_BUNDLE_CACHE[cache_key] = bundle
    return bundle


# ---------------------------------------------------------------------------
# Windows built on web pages
# ---------------------------------------------------------------------------
def expose_bridge(window, api) -> None:
    """Give the page api's public methods, by name, and nothing else.

    Create the window without js_api: pywebview 6.2.1 follows any dotted name the
    page sends through that object, beyond the methods it offers. See learning.md
    "Data in a web view is code unless it is escaped".
    """
    import inspect
    window.expose(*[member for name, member in inspect.getmembers(api)
                    if not name.startswith("_") and (inspect.ismethod(member) or inspect.isfunction(member))])


# ---------------------------------------------------------------------------
# No console windows from a packaged MESA
# ---------------------------------------------------------------------------
def child_creation_flags(flags: int) -> int:
    """Creation flags for a child of a packaged MESA: no console window, unless one is asked for."""
    import subprocess
    flags = int(flags or 0)
    if flags & subprocess.CREATE_NEW_CONSOLE:
        return flags
    return flags | subprocess.CREATE_NO_WINDOW


def hide_child_console_windows() -> None:
    """Make every program this process starts run without a console window (Windows).

    A packaged MESA has no console of its own, so Windows opens one for any
    console program it starts, and the user sees a black window flash by. It is
    not only MESA's own calls: joblib asks PowerShell for the number of processor
    cores the first time scikit-learn runs. Setting the flag where a process is
    created covers all of them. See learning.md "A console window that flashes by".
    """
    if sys.platform != "win32":
        return
    import subprocess
    if getattr(subprocess.Popen, "_mesa_no_console", False):
        return
    original_init = subprocess.Popen.__init__

    def __init__(self, *args, **kwargs):
        kwargs["creationflags"] = child_creation_flags(kwargs.get("creationflags"))
        original_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = __init__
    subprocess.Popen._mesa_no_console = True
    subprocess.Popen._mesa_original_init = original_init


def use_bundled_ca_certificates() -> None:
    """Point OpenSSL at the certificate bundle the packaged app ships (certifi).

    The OpenSSL inside a macOS build comes from one of the wheels and was compiled
    with a certificate path on that wheel's build machine, so it finds no CA
    certificates at all and every HTTPS connection made with http.client or
    urllib fails verification: no basemap tiles in the minimap, the editors or
    the report. requests uses certifi by itself; the variable covers the rest.
    Set once in the first process, children inherit it. Windows loads its
    system store and is left alone. See learning.md "A packaged build has no CA
    certificates of its own".
    """
    if sys.platform == "win32" or os.environ.get("SSL_CERT_FILE"):
        return
    try:
        import ssl
        import certifi
    except Exception:
        return
    paths = ssl.get_default_verify_paths()
    if (paths.cafile and os.path.isfile(paths.cafile)) or (paths.capath and os.path.isdir(paths.capath)):
        return
    bundle = certifi.where()
    if os.path.isfile(bundle):
        os.environ["SSL_CERT_FILE"] = bundle


# Every MESA process, the helpers and the worker processes included, imports this
# module early. From source there is a terminal and children should show in it,
# and the interpreter's own OpenSSL knows where its certificates are.
if getattr(sys, "frozen", False):
    hide_child_console_windows()
    use_bundled_ca_certificates()


# ---------------------------------------------------------------------------
# Example lines
# ---------------------------------------------------------------------------
# Process draws three random lines across a project that has none, so that the
# Lines stage has something to show. They carry this description until the user
# makes one of them their own (the line editor clears it when a line is reshaped).
EXAMPLE_LINE_DESCRIPTION = "auto line"


def example_line_mask(lines_df):
    """True for the rows of tbl_lines that are still Process's untouched example lines."""
    import pandas as pd
    if lines_df is None or len(lines_df) == 0 or "description" not in lines_df.columns:
        return pd.Series(False, index=getattr(lines_df, "index", None))
    return lines_df["description"].astype("string").str.strip().str.lower().eq(EXAMPLE_LINE_DESCRIPTION).fillna(False)


# ---------------------------------------------------------------------------
# Workspace (the folder a packaged MESA keeps a project in)
# ---------------------------------------------------------------------------
WORKSPACE_MARKER = ".mesa_workspace.json"


def cloud_sync_provider(path, env=None) -> str:
    """Name of the sync service a folder sits in ("OneDrive", "Dropbox", ...), or "".

    A MESA project is gigabytes of files that are rewritten while it runs; a sync
    client uploads all of it and can hold files open while MESA writes them.
    """
    env = os.environ if env is None else env
    try:
        target = os.path.normcase(os.path.abspath(str(path)))
    except Exception:
        return ""
    for key in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        root = (env.get(key) or "").strip()
        if root:
            root = os.path.normcase(os.path.abspath(root))
            if target == root or target.startswith(root + os.sep):
                return "OneDrive"
    parts = [part.lower() for part in Path(target).parts]
    for marker, name in (("onedrive", "OneDrive"), ("dropbox", "Dropbox"),
                         ("google drive", "Google Drive"), ("googledrive", "Google Drive"),
                         ("icloud", "iCloud")):
        if any(part == marker or part.startswith(marker + " ") or part.startswith(marker + "-")
               or (marker == "icloud" and "icloud" in part) for part in parts):
            return name
    return ""


def suggest_workspace_dir(documents_dir, home_dir, env=None) -> str:
    """Where a new workspace is proposed: Documents/MESA, or the home folder when Documents is synced."""
    default = os.path.join(str(documents_dir), "MESA")
    if cloud_sync_provider(default, env):
        return os.path.join(str(home_dir), "MESA")
    return default


def resolve_workspace_choice(picked) -> str:
    """The folder MESA will use for a folder the user picked.

    An empty folder, a folder that does not exist yet and an existing workspace
    are used as they are. Any other folder gets a MESA subfolder, so that MESA
    never spreads its files among somebody's other documents.
    """
    picked = os.path.abspath(str(picked))
    try:
        entries = [e for e in os.listdir(picked) if not e.startswith(".")]
    except OSError:
        return picked
    if not entries or os.path.isfile(os.path.join(picked, "config.ini")):
        return picked
    return os.path.join(picked, "MESA")


def config_mesa_version(config_path) -> str:
    """mesa_version from a config.ini, read without interpreting the rest of the file."""
    try:
        with open(config_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r"\s*mesa_version\s*[=:]\s*(.+?)\s*$", line)
                if m:
                    return m.group(1).strip()
    except OSError:
        pass
    return ""


def read_workspace_marker(workspace) -> dict:
    try:
        import json
        data = json.loads((Path(workspace) / WORKSPACE_MARKER).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_workspace_marker(workspace, program_version: str) -> None:
    """Record which MESA version last opened this workspace."""
    try:
        import json
        (Path(workspace) / WORKSPACE_MARKER).write_text(
            json.dumps({"program_version": str(program_version)}, indent=1), encoding="utf-8")
    except Exception:
        pass


def workspace_version_seen(workspace) -> str:
    """The MESA version this workspace was last used with, or "" for a folder that is not a workspace."""
    if not os.path.isfile(os.path.join(str(workspace), "config.ini")):
        return ""
    seen = str(read_workspace_marker(workspace).get("program_version") or "").strip()
    return seen or config_mesa_version(os.path.join(str(workspace), "config.ini")) or "an earlier version"


def archive_workspace(workspace, label: str, now=None) -> str:
    """Set a workspace aside by renaming it; nothing is deleted. Returns the new path."""
    import datetime
    workspace = os.path.abspath(str(workspace))
    stamp = (now or datetime.datetime.now()).strftime("%Y-%m-%d_%H%M")
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", str(label or "old")).strip("_") or "old"
    target = f"{workspace}_{safe}_{stamp}"
    n = 2
    while os.path.exists(target):
        target = f"{workspace}_{safe}_{stamp}_{n}"
        n += 1
    os.rename(workspace, target)
    return target


# A window opened from the launcher has to come up in front of it. Windows lets a
# newly started process take the foreground only until the user's next click, and a
# packaged helper needs seconds to start, so its window used to appear behind the
# launcher. "Always on top" needs no such permission; it is held while the window
# appears and then dropped. See learning.md "Helper windows opened behind the launcher".
FRONT_HOLD_SECONDS = 1.5


def _own_topmost_windows() -> list:
    """Handles of this process's visible top-level windows that are "always on top" (Windows only)."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    found: list = []
    pid_here = os.getpid()

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _each(hwnd, _lparam):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == pid_here and user32.IsWindowVisible(hwnd) and (user32.GetWindowLongPtrW(hwnd, -20) & 0x8):
            found.append(hwnd)
        return True

    user32.EnumWindows(_each, 0)
    return found


def release_on_top_when_shown(window, hold_seconds: float = FRONT_HOLD_SECONDS) -> None:
    """For a pywebview window created with on_top=True: make it an ordinary window again once it is up."""
    import threading
    import time

    started = threading.Event()

    def _ask_pywebview() -> None:
        try:
            window.on_top = False
        except Exception:
            pass

    def _release() -> None:
        time.sleep(hold_seconds)
        if sys.platform != "win32":
            _ask_pywebview()
            return
        # On Windows pywebview is not asked: it sets the WinForms property from this
        # foreign thread, which sometimes never returns and sometimes drops the window
        # behind the launcher. The Win32 call is thread-safe. It is repeated for a
        # while, because a window left "always on top" would cover everything else.
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            clear_rounds = 0
            for _attempt in range(40):
                handles = _own_topmost_windows()
                for hwnd in handles:
                    user32.SetWindowPos(hwnd, wintypes.HWND(-2), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)   # HWND_NOTOPMOST
                clear_rounds = 0 if handles else clear_rounds + 1
                if clear_rounds >= 5:        # stayed ordinary for 1.5 s
                    return
                time.sleep(0.3)
        except Exception:
            pass

    def _start(*_args) -> None:
        if not started.is_set():
            started.set()
            threading.Thread(target=_release, name="mesa-release-on-top", daemon=True).start()

    try:
        window.events.shown += _start
        window.events.loaded += _start      # in case "shown" is not delivered
    except Exception:
        _start()


def _pull_window_onto_a_monitor(hwnd: int) -> None:
    """Move a window that lies outside its monitor's work area back inside it (Windows).

    Works on the native rectangle: Qt's own geometry can look valid for a window that
    is on no monitor. See learning.md "Qt can open a window outside every monitor".
    """
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    user32 = ctypes.WinDLL("user32")        # an instance of our own: the types set here stay here
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.MonitorFromRect.restype = wintypes.HMONITOR
    user32.MonitorFromRect.argtypes = [ctypes.POINTER(wintypes.RECT), wintypes.DWORD]
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wintypes.UINT]

    if user32.IsIconic(hwnd) or user32.IsZoomed(hwnd):
        return
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return
    monitor = user32.MonitorFromRect(ctypes.byref(rect), 0)            # MONITOR_DEFAULTTONULL
    if not monitor:
        # On no monitor at all: take the one the user is looking at.
        point = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(point))
        monitor = user32.MonitorFromPoint(point, 2)                    # MONITOR_DEFAULTTONEAREST
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return
    work = info.rcWork
    slack = 16      # a window against a screen edge overhangs it by its invisible border
    if (rect.left >= work.left - slack and rect.top >= work.top - slack
            and rect.right <= work.right + slack and rect.bottom <= work.bottom + slack):
        return
    width = min(rect.right - rect.left, work.right - work.left)
    height = min(rect.bottom - rect.top, work.bottom - work.top)
    x = min(max(rect.left, work.left), work.right - width)
    y = min(max(rect.top, work.top), work.bottom - height)
    user32.SetWindowPos(hwnd, None, x, y, width, height, 0x0004 | 0x0010)   # SWP_NOZORDER | SWP_NOACTIVATE


def bring_qt_window_to_front(widget) -> None:
    """Show a Qt top-level window in front of the window that opened it, and give it focus.

    On Windows it is first moved inside its monitor if it lies outside.
    """
    try:
        if widget is None or not hasattr(widget, "raise_"):
            return
        if widget.isMinimized():
            widget.showNormal()
        widget.raise_()
        widget.activateWindow()
        if sys.platform == "win32":
            import ctypes
            hwnd = int(widget.winId())
            try:
                _pull_window_onto_a_monitor(hwnd)
            except Exception:
                pass
            flags = 0x0001 | 0x0002 | 0x0010          # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
            user32 = ctypes.windll.user32
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, flags)   # HWND_TOPMOST: to the front
            user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, flags)   # HWND_NOTOPMOST: and ordinary again
            user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


def close_window(window) -> None:
    """For a page's Exit button: close the window the way its X does.

    The closing handlers run, so unsaved edits are asked about and Cancel keeps
    the window. On a timer, so the page's call is answered first. pywebview has no
    destroy_window() in the module; see learning.md "Exit must take the same way
    out as the X".
    """
    import threading

    def _close() -> None:
        if sys.platform == "darwin":
            # Cocoa's destroy() is NSWindow.close, which asks no closing handler.
            from PyObjCTools import AppHelper
            AppHelper.callAfter(window.native.performClose_, None)
        else:
            window.destroy()

    threading.Timer(0.05, _close).start()


def _confirm_while_closing(window, title: str, message: str) -> bool:
    if sys.platform == "darwin":
        # A closing handler runs on the main thread, where create_confirmation_dialog()
        # would wait for that same thread and never return.
        from webview.platforms.cocoa import BrowserView
        return bool(BrowserView.display_confirmation_dialog("OK", "Cancel", message))
    return bool(window.create_confirmation_dialog(title, message))


def guard_unsaved_on_close(window, unsaved_fn) -> None:
    """Ask before a pywebview window closes with unsaved edits; Cancel keeps it open.

    unsaved_fn() returns the names of the parts that have unsaved edits. pywebview
    fires `closing` for the window's X and for close_window() alike, synchronously
    on the GUI thread, so this one hook covers every way out and can veto it.
    """
    def _on_closing():
        try:
            names = [str(n) for n in (unsaved_fn() or []) if n]
        except Exception:
            return None
        if not names:
            return None
        keep_closing = _confirm_while_closing(
            window,
            "Unsaved changes",
            f"You have unsaved changes in: {', '.join(names)}.\n\nClose without saving them?",
        )
        return None if keep_closing else False

    window.events.closing += _on_closing


def analysis_groups_edited_since_run(gpq_dir) -> dict:
    """Study areas whose saved polygons are newer than the results computed for them.

    Returns {group_id: "YYYY-MM-DD HH:MM"} with the time (UTC) of that group's last
    Analysis run. The report takes a study area's total area and map from the
    current polygons but its sensitivity figures from that run, so after an edit
    the two describe different shapes; callers use this to say so. A group with no
    results at all is not listed - "not analysed yet" is reported separately.
    Any polygon edit counts, a renamed title included; re-running is cheap.
    """
    import pandas as pd

    gpq = Path(gpq_dir)
    polygons_path = gpq / "tbl_analysis_polygons.parquet"
    flat_path = gpq / "tbl_analysis_flat.parquet"
    if not polygons_path.is_file() or not flat_path.is_file():
        return {}
    try:
        polygons = pd.read_parquet(polygons_path, columns=["group_id", "created_at", "updated_at"])
        runs = pd.read_parquet(flat_path, columns=["analysis_group_id", "analysis_timestamp"])
    except Exception:
        return {}
    if polygons.empty or runs.empty:
        return {}

    runs["ts"] = pd.to_datetime(runs["analysis_timestamp"], errors="coerce")
    runs = runs.dropna(subset=["ts"])
    last_run = runs.groupby(runs["analysis_group_id"].astype(str))["ts"].max()
    edited = pd.concat([pd.to_datetime(polygons["created_at"], errors="coerce"),
                        pd.to_datetime(polygons["updated_at"], errors="coerce")], axis=1).max(axis=1)
    last_edit = edited.groupby(polygons["group_id"].astype(str)).max()

    stale = {}
    for group_id, run_ts in last_run.items():
        edit_ts = last_edit.get(group_id)
        if edit_ts is not None and pd.notna(edit_ts) and edit_ts > run_ts:
            stale[str(group_id)] = run_ts.strftime("%Y-%m-%d %H:%M")
    return stale
