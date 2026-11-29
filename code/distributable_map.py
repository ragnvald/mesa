"""Write output/distributable_map: a 3D web map of basic_mosaic that can be handed on.

The folder holds view.html, which opens by double-click without a web server, and
three subfolders: lib/ (deck.gl, vendored), data/ (the cells and an editable
settings file) and nothing else. Data is written as .js, not .json, because a
browser refuses to fetch a local file from a page opened from disk.
"""
from __future__ import annotations

import configparser
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

MOSAIC_GROUP = "basic_mosaic"
FOLDER_NAME = "distributable_map"
# Above this the page gets too heavy to open on an ordinary laptop. A mosaic that
# large is skipped with a message rather than shipped half-usable.
MAX_CELLS = 300_000
# Simplification is raised step by step until the outlines fit this budget; at
# about 16 bytes per vertex in the data file it keeps the page under ~15 MB.
VERTEX_BUDGET = 900_000
COORD_DECIMALS = 5          # about one metre
SENSITIVITY_CODES = ("A", "B", "C", "D", "E")
DEFAULT_COLOURS = {"A": "#bd0026", "B": "#f03b20", "C": "#fd8d3c", "D": "#fecc5c", "E": "#ffffb2"}
DEFAULT_DESCRIPTIONS = {"A": "Very high", "B": "High", "C": "Moderate", "D": "Low", "E": "Very low"}
CONCEPT_DOI_URL = "https://doi.org/10.5281/zenodo.10775727"


def _vendor_deckgl_dir(base_dir: Path) -> Path:
    here = Path(__file__).resolve().parent
    roots = [Path(base_dir), here.parent, here]
    if getattr(sys, "frozen", False):
        roots[:0] = [Path(getattr(sys, "_MEIPASS", "")), Path(sys.executable).resolve().parent]
    for root in roots:
        cand = root / "system_resources" / "vendor" / "deckgl"
        if (cand / "deck.gl.min.js").is_file():
            return cand
    raise FileNotFoundError("system_resources/vendor/deckgl/deck.gl.min.js not found")


def _read_classes(base_dir: Path) -> dict[str, dict[str, str]]:
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), strict=False, interpolation=None)
    try:
        cfg.read(Path(base_dir) / "config.ini", encoding="utf-8")
    except Exception:
        pass
    classes = {}
    for code in SENSITIVITY_CODES:
        sec = cfg[code] if cfg.has_section(code) else {}
        classes[code] = {
            "colour": str(sec.get("category_colour", DEFAULT_COLOURS[code])).strip() or DEFAULT_COLOURS[code],
            "description": str(sec.get("description", DEFAULT_DESCRIPTIONS[code])).strip() or DEFAULT_DESCRIPTIONS[code],
        }
    return classes


def _program_version(base_dir: Path) -> str:
    try:
        from mesa_shared import config_mesa_version
        return config_mesa_version(Path(base_dir) / "config.ini") or ""
    except Exception:
        return ""


def _rings(geom, decimals: int) -> list[list[list[list[float]]]]:
    """Polygons of a (multi)polygon as [outer, hole, ...] rings of rounded [lon, lat]."""
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    out = []
    for poly in polys:
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        rings = [poly.exterior, *poly.interiors]
        out.append([[[round(x, decimals), round(y, decimals)] for x, y in ring.coords] for ring in rings])
    return out


def _simplified(geoms, budget: int):
    """Simplify until the vertex count fits the budget; returns (geoms, tolerance in degrees)."""
    import shapely

    def count(gs) -> int:
        return int(shapely.get_num_coordinates(gs).sum())

    tolerance = 0.0
    current = geoms
    while count(current) > budget and tolerance < 0.05:
        tolerance = 0.00002 if tolerance == 0 else tolerance * 2
        current = shapely.simplify(geoms, tolerance, preserve_topology=True)
    return current, tolerance


def _tile_xy(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    lat = max(-85.05, min(85.05, lat))
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def _tile_lonlat(x: float, y: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    return x / n * 360.0 - 180.0, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def _bake_basemaps(base_dir: Path, bounds, version: str, log) -> list[dict]:
    """Background images stitched from OSM tiles, as data URLs.

    A page opened from disk may not load tiles itself: OpenStreetMap refuses
    requests without a referring site, and a browser will not put a local image
    file on a WebGL surface. So the tiles are fetched here, through MESA's tile
    proxy (cache and proper User-Agent), and travel inside data/basemap.js.
    """
    import base64
    import io
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from mesa_osm_tiles import OsmTileProxyManager
    from mesa_shared import PILLOW_FORMATS

    minx, miny, maxx, maxy = bounds
    w, h = max(maxx - minx, 1e-4), max(maxy - miny, 1e-4)
    # A wide, coarse image for context when zoomed out, and a sharp one over the data.
    layers = [("context", 2.0, 2048, 80), ("detail", 0.5, 4096, 260)]
    manager = OsmTileProxyManager("MESA-WebMap", thread_name="mesa-webmap-tiles")
    images = []
    try:
        proxy = manager.start(base_dir, version)
        for name, pad, target_px, max_tiles in layers:
            box = (minx - w * pad, miny - h * pad, maxx + w * pad, maxy + h * pad)
            z = 15
            while z > 1:
                x0, y0 = _tile_xy(box[0], box[3], z)
                x1, y1 = _tile_xy(box[2], box[1], z)
                nx, ny = int(x1) - int(x0) + 1, int(y1) - int(y0) + 1
                if nx * 256 <= target_px * 1.5 and nx * ny <= max_tiles:
                    break
                z -= 1
            xs, ys = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)

            def fetch(xy):
                url = f"{proxy.base_url}/osm/{z}/{xy[0]}/{xy[1]}.png"
                with urllib.request.urlopen(url, timeout=30) as resp:
                    return xy, resp.read()

            with ThreadPoolExecutor(max_workers=2) as pool:
                tiles = dict(pool.map(fetch, [(x, y) for y in ys for x in xs]))
            canvas = Image.new("RGB", (len(xs) * 256, len(ys) * 256), (233, 230, 223))
            for (x, y), data in tiles.items():
                canvas.paste(Image.open(io.BytesIO(data), formats=PILLOW_FORMATS).convert("RGB"), ((x - xs[0]) * 256, (y - ys[0]) * 256))
            buf = io.BytesIO()
            canvas.save(buf, "JPEG", quality=82, optimize=True)
            west, north = _tile_lonlat(xs[0], ys[0], z)
            east, south = _tile_lonlat(xs[-1] + 1, ys[-1] + 1, z)
            images.append({"name": name, "bounds": [west, south, east, north],
                           "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")})
    except Exception as exc:
        log(f"[Web map] Background map not included: {exc}")
        return []
    finally:
        manager.stop()
    return images


def build_distributable_map(base_dir: str | Path, log: Callable[[str], None] = print) -> Path | None:
    """Write output/distributable_map from tbl_flat's basic_mosaic rows. Returns the folder, or None."""
    base_dir = Path(base_dir)
    flat = base_dir / "output" / "geoparquet" / "tbl_flat.parquet"
    target = base_dir / "output" / FOLDER_NAME
    if not flat.exists():
        log("[Web map] tbl_flat.parquet not found; distributable map skipped.")
        return None

    import geopandas as gpd
    import pyarrow.dataset as ds

    # Count before reading geometry: tbl_flat can be very large, the mosaic usually is not.
    n_cells = ds.dataset(str(flat)).count_rows(filter=ds.field("name_gis_geocodegroup") == MOSAIC_GROUP)
    if n_cells == 0:
        log(f"[Web map] {MOSAIC_GROUP} has no results; distributable map skipped.")
        return None
    if n_cells > MAX_CELLS:
        log(f"[Web map] {MOSAIC_GROUP} has {n_cells:,} cells, more than the {MAX_CELLS:,} a web page "
            "can carry; distributable map skipped.")
        return None

    columns = ["code", "sensitivity_code_max", "importance_max", "asset_groups_total",
               "asset_group_names", "area_m2", "index_owa", "geometry"]
    gdf = gpd.read_parquet(flat, columns=columns, filters=[("name_gis_geocodegroup", "=", MOSAIC_GROUP)])
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    geoms, tolerance = _simplified(gdf.geometry.values, VERTEX_BUDGET)

    classes = _read_classes(base_dir)
    cells = []
    for row, geom in zip(gdf.itertuples(index=False), geoms):
        code = str(row.sensitivity_code_max or "").strip().upper()
        if code not in classes:
            continue
        names = str(row.asset_group_names or "").strip()
        attrs = {
            "id": str(row.code),
            "s": code,
            "i": _num(row.importance_max),
            "g": int(_num(row.asset_groups_total) or 0),
            "n": names,
            "a": round(_num(row.area_m2) or 0.0),
            "o": _num(row.index_owa),
        }
        for rings in _rings(geom, COORD_DECIMALS):
            cells.append({**attrs, "p": rings})
    if not cells:
        log(f"[Web map] {MOSAIC_GROUP} has no cells with a sensitivity class; distributable map skipped.")
        return None

    minx, miny, maxx, maxy = (float(v) for v in gdf.total_bounds)
    meta = {
        "group": MOSAIC_GROUP,
        "cells": len(gdf),
        "bounds": [minx, miny, maxx, maxy],
        "classes": classes,
        "mesa_version": _program_version(base_dir),
        "doi": CONCEPT_DOI_URL,
        "simplified_m": round(tolerance * 111_320),
    }

    staging = target.with_name(FOLDER_NAME + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "lib").mkdir(parents=True)
    (staging / "data").mkdir()
    vendor = _vendor_deckgl_dir(base_dir)
    shutil.copy2(vendor / "deck.gl.min.js", staging / "lib" / "deck.gl.min.js")
    shutil.copy2(vendor / "LICENSE", staging / "lib" / "deck.gl-LICENSE.txt")
    payload = json.dumps({"meta": meta, "cells": cells}, separators=(",", ":"), ensure_ascii=False)
    basemaps = _bake_basemaps(base_dir, meta["bounds"], meta["mesa_version"], log)
    (staging / "data" / "basemap.js").write_text(
        "window.MESA_BASEMAP=" + json.dumps(basemaps, separators=(",", ":")) + ";\n", encoding="utf-8")
    (staging / "data" / "cells.js").write_text("window.MESA_MAP=" + payload + ";\n", encoding="utf-8")
    old_settings = target / "data" / "settings.js"
    if old_settings.is_file():
        # The communicator's own title and text survive the next Process run.
        shutil.copy2(old_settings, staging / "data" / "settings.js")
    else:
        (staging / "data" / "settings.js").write_text(_SETTINGS_JS, encoding="utf-8")
    (staging / "view.html").write_text(_VIEW_HTML, encoding="utf-8")
    (staging / "README.txt").write_text(_README.format(version=meta["mesa_version"] or "5"), encoding="utf-8")

    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    size_mb = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e6
    log(f"[Web map] {target} written: {len(gdf):,} cells, {size_mb:.1f} MB"
        + (f", outlines simplified to about {meta['simplified_m']} m" if tolerance else "") + ".")
    return target


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else round(v, 3)


_SETTINGS_JS = """// Text shown in the map. Edit freely; MESA keeps this file when it writes the map again.
window.MESA_SETTINGS = {
  title: "Environmental sensitivity",
  subtitle: "Where the most sensitive assets are, and how much is at stake",
  about: "Each area is coloured by the highest sensitivity class among the assets in it. Its height shows the measure chosen in the panel. Hover over an area for details.",
  credit: ""
};
"""

_README = """MESA web map
============

Open view.html in a web browser (double-click it). Nothing needs to be installed.

To share the map, share the whole distributable_map folder, for example as a zip
file. view.html does not work on its own: it needs lib/ and data/ beside it.

Everything is in the folder, the background map included, so it also works
without an internet connection.

Title and texts: edit data/settings.js in a text editor. MESA keeps that file
when it writes the map again.

Made with MESA {version}, https://doi.org/10.5281/zenodo.10775727
deck.gl is used under the MIT licence, see lib/deck.gl-LICENSE.txt.
"""

_VIEW_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MESA web map</title>
<style>
  :root { --ink:#2b2b2b; --muted:#6b6b6b; --panel:rgba(255,255,255,0.94); --line:#d9d4ca; --accent:#3d5a80; }
  html, body { margin:0; height:100%; background:#e9e6df; font-family:"Segoe UI", system-ui, -apple-system, sans-serif; color:var(--ink); }
  #map { position:absolute; inset:0; }
  .panel { position:absolute; background:var(--panel); border:1px solid var(--line); border-radius:8px;
           box-shadow:0 2px 12px rgba(0,0,0,0.12); padding:14px 16px; }
  #info { top:16px; left:16px; width:300px; max-width:calc(100vw - 64px); }
  #info h1 { font-size:19px; margin:0 0 4px; }
  #info .sub { font-size:13px; color:var(--muted); margin:0 0 10px; }
  #info .about { font-size:12.5px; line-height:1.45; margin:0 0 12px; }
  .label { font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:10px 0 6px; }
  .opts label { display:block; font-size:13px; margin:3px 0; cursor:pointer; }
  .legend div { display:flex; align-items:center; font-size:13px; margin:3px 0; }
  .legend span { width:16px; height:16px; border-radius:3px; margin-right:8px; border:1px solid rgba(0,0,0,0.15); }
  .buttons { display:flex; gap:6px; margin-top:12px; flex-wrap:wrap; }
  button { font:inherit; font-size:12.5px; padding:5px 10px; border:1px solid var(--line); border-radius:5px; background:#fff; cursor:pointer; }
  button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
  input[type=range] { width:100%; }
  #foot { bottom:12px; right:12px; font-size:11px; color:var(--muted); padding:6px 10px; }
  #foot a { color:var(--muted); }
  #tip { position:absolute; pointer-events:none; background:rgba(30,30,30,0.9); color:#fff; font-size:12px;
         padding:8px 10px; border-radius:6px; max-width:280px; display:none; line-height:1.4; z-index:5; }
  #offline { display:none; font-size:11.5px; color:var(--muted); margin-top:8px; }
  @media (max-width:600px) { #info { width:auto; right:16px; } }
</style>
</head>
<body>
<div id="map"></div>
<div id="info" class="panel">
  <h1 id="title"></h1>
  <p class="sub" id="subtitle"></p>
  <p class="about" id="about"></p>
  <div class="label">Height shows</div>
  <div class="opts" id="heights"></div>
  <div class="label">Height</div>
  <input type="range" id="scale" min="0.2" max="3" step="0.1" value="1">
  <div class="label">Sensitivity</div>
  <div class="legend" id="legend"></div>
  <div class="buttons">
    <button id="b3d" class="on">3D</button>
    <button id="spin">Rotate</button>
    <button id="home">Reset view</button>
  </div>
  <div id="offline">No background map was available when this map was made.</div>
</div>
<div id="foot" class="panel"></div>
<div id="tip"></div>
<script src="lib/deck.gl.min.js"></script>
<script src="data/settings.js"></script>
<script src="data/cells.js"></script>
<script src="data/basemap.js"></script>
<script>
(function () {
  var DATA = window.MESA_MAP, S = window.MESA_SETTINGS || {};
  var meta = DATA.meta, cells = DATA.cells, classes = meta.classes;
  var CODES = ["A", "B", "C", "D", "E"];
  function el(id) { return document.getElementById(id); }
  function txt(id, value) { el(id).textContent = value || ""; }
  txt("title", S.title); txt("subtitle", S.subtitle); txt("about", S.about);
  if (S.title) document.title = S.title;

  function rgb(hex) { var h = hex.replace("#", ""); return [parseInt(h.substr(0,2),16), parseInt(h.substr(2,2),16), parseInt(h.substr(4,2),16)]; }
  var colour = {}; CODES.forEach(function (c) { colour[c] = rgb(classes[c].colour); });
  el("legend").innerHTML = CODES.map(function (c) {
    return '<div><span style="background:' + classes[c].colour + '"></span>' + c + ' &nbsp;' + classes[c].description + '</div>';
  }).join("");

  var rank = { A: 5, B: 4, C: 3, D: 2, E: 1 };
  var maxG = 1, maxI = 1;
  cells.forEach(function (d) { if (d.g > maxG) maxG = d.g; if (d.i > maxI) maxI = d.i; });
  var MEASURES = {
    groups: { label: "Number of asset groups", value: function (d) { return (d.g || 0) / maxG; } },
    importance: { label: "Importance of the assets", value: function (d) { return (d.i || 0) / maxI; } },
    sensitivity: { label: "Sensitivity class", value: function (d) { return rank[d.s] / 5; } }
  };
  var measure = "groups";
  el("heights").innerHTML = Object.keys(MEASURES).map(function (k) {
    return '<label><input type="radio" name="h" value="' + k + '"' + (k === measure ? " checked" : "") + '> ' + MEASURES[k].label + '</label>';
  }).join("");

  var b = meta.bounds, lon = (b[0] + b[2]) / 2, lat = (b[1] + b[3]) / 2;
  var spanM = Math.max((b[2] - b[0]) * 111320 * Math.cos(lat * Math.PI / 180), (b[3] - b[1]) * 111320, 1000);
  var fit = new deck.WebMercatorViewport({ width: window.innerWidth, height: window.innerHeight })
    .fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: Math.min(window.innerWidth, window.innerHeight) * 0.06 });
  var maxHeight = spanM * 0.03;  // the tallest area is 3 % of the map's width
  var home = { longitude: fit.longitude, latitude: fit.latitude - (b[3] - b[1]) * 0.1, zoom: fit.zoom + 0.2, pitch: 55, bearing: -20 };
  var view = Object.assign({}, home), scale = 1, is3d = true, spinning = false;

  var foot = 'Made with <a href="' + meta.doi + '" target="_blank" rel="noopener">MESA ' + (meta.mesa_version || "") + '</a>'
    + ' &middot; Background &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors';
  if (S.credit) foot = S.credit.replace(/</g, "&lt;") + " &middot; " + foot;
  el("foot").innerHTML = foot;

  function fmtArea(m2) { return m2 >= 1e6 ? (m2 / 1e6).toLocaleString("en", { maximumFractionDigits: 1 }) + " km²" : Math.round(m2).toLocaleString("en") + " m²"; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  var BASE = window.MESA_BASEMAP || [];
  if (!BASE.length) el("offline").style.display = "block";
  function basemap() {
    return BASE.map(function (img) {
      return new deck.BitmapLayer({ id: "basemap-" + img.name, image: img.src, bounds: img.bounds });
    });
  }

  function areas() {
    var f = MEASURES[measure].value;
    return new deck.PolygonLayer({
      id: "areas", data: cells, pickable: true, extruded: is3d, stroked: !is3d, filled: true,
      getPolygon: function (d) { return d.p; },
      getFillColor: function (d) { return colour[d.s].concat([is3d ? 255 : 200]); },
      getLineColor: [255, 255, 255, 120], lineWidthMinPixels: 0.5,
      getElevation: function (d) { return Math.max(0.03, f(d)) * maxHeight * scale; },
      material: { ambient: 0.5, diffuse: 0.7, shininess: 16, specularColor: [40, 40, 40] },
      updateTriggers: { getElevation: [measure, scale], getFillColor: [is3d] },
      autoHighlight: true, highlightColor: [255, 255, 255, 90]
    });
  }

  var tip = el("tip");
  var map = new deck.DeckGL({
    container: "map",
    initialViewState: view,
    controller: { dragRotate: true, touchRotate: true },
    layers: basemap().concat([areas()]),
    // Light from the north-west, low, so that a step between two heights casts a visible face.
    effects: [new deck.LightingEffect({
      ambient: new deck.AmbientLight({ color: [255, 255, 255], intensity: 0.9 }),
      sun: new deck.DirectionalLight({ color: [255, 250, 240], intensity: 2.0, direction: [1, 2, -1.2] })
    })],
    onViewStateChange: function (e) { view = e.viewState; return view; },
    onHover: function (info) {
      var d = info.object;
      if (!d) { tip.style.display = "none"; return; }
      tip.innerHTML = '<b>Sensitivity ' + d.s + ': ' + esc(classes[d.s].description) + '</b><br>'
        + 'Importance: ' + (d.i == null ? "n/a" : d.i) + '<br>'
        + 'Asset groups: ' + d.g + (d.n ? ' <span style="opacity:0.8">(' + esc(d.n) + ')</span>' : '') + '<br>'
        + 'Area: ' + fmtArea(d.a);
      tip.style.left = (info.x + 14) + "px"; tip.style.top = (info.y + 14) + "px"; tip.style.display = "block";
    }
  });
  function redraw() { map.setProps({ layers: basemap().concat([areas()]) }); }
  function go(state, ms) {
    view = Object.assign({}, view, state, { transitionDuration: ms || 800, transitionInterpolator: new deck.FlyToInterpolator() });
    map.setProps({ initialViewState: view });
  }

  el("heights").addEventListener("change", function (e) { measure = e.target.value; redraw(); });
  el("scale").addEventListener("input", function (e) { scale = parseFloat(e.target.value); redraw(); });
  el("b3d").addEventListener("click", function () {
    is3d = !is3d; this.classList.toggle("on", is3d); redraw();
    go({ pitch: is3d ? 50 : 0, bearing: is3d ? view.bearing : 0 });
  });
  el("home").addEventListener("click", function () { if (!is3d) el("b3d").click(); go(home, 1200); });
  el("spin").addEventListener("click", function () {
    spinning = !spinning; this.classList.toggle("on", spinning);
    if (spinning) step();
  });
  function step() {
    if (!spinning) return;
    view = Object.assign({}, view, { bearing: (view.bearing || 0) + 0.15, transitionDuration: 0 });
    map.setProps({ initialViewState: view });
    requestAnimationFrame(step);
  }
})();
</script>
</body>
</html>
"""
