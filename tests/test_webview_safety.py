"""The windows built on web pages show data as text, and hand a page named functions only.

See learning.md "Data in a web view is code unless it is escaped". The page tests need
Edge or Chrome and run it headless; no window is shown and nothing is fetched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import types
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import analysis_setup  # noqa: E402
import combined_map  # noqa: E402
import distributable_map  # noqa: E402
import line_manage  # noqa: E402
import mesa_shared  # noqa: E402
import processing_internal  # noqa: E402

SOURCES = [ROOT / "mesa.py", *sorted((ROOT / "code").glob("*.py"))]


# ---------------------------------------------------------------------------
# The bridge between a page and Python
# ---------------------------------------------------------------------------
@pytest.fixture
def bridge(tmp_path: Path, monkeypatch):
    webview = pytest.importorskip("webview")
    from webview import util

    class Now:  # pywebview answers on a thread; the test wants the answer at once
        def __init__(self, target, args=()):
            self.run = lambda: target(*args)

        def start(self):
            self.run()

    monkeypatch.setattr(util, "Thread", Now)
    window = webview.create_window("probe", html="<p></p>")  # never started, so never shown
    window.gui = types.SimpleNamespace(probe=lambda: "reached")  # an attribute no page was given
    api = combined_map._Api(tmp_path)
    mesa_shared.expose_bridge(window, api)
    api._set_window(window)
    answers: list[str] = []
    window.evaluate_js = lambda code, *a, **k: answers.append(code)

    def call(name: str) -> list[str]:
        answers.clear()
        util.js_bridge_call(window, name, [], "probe")
        return list(answers)

    yield window, call
    webview.windows.remove(window)


def test_a_page_can_call_an_exposed_method(bridge) -> None:
    _, call = bridge
    assert len(call("area_stats")) == 1


@pytest.mark.parametrize("name", [
    "_window.gui.probe",
    "_set_window",
    "base.exists",
    "area_stats.__self__.base.exists",
    "area_stats.__globals__.get",
])
def test_a_page_reaches_nothing_behind_the_methods(bridge, name: str) -> None:
    _, call = bridge
    assert call(name) == []


def test_names_pywebview_still_follows_lead_to_no_module_and_no_python_code() -> None:
    """Without js_api, pywebview 6.2.1 resolves any other name against None."""
    seen: set = set()
    queue = [(None, "None", 0)]
    while queue:
        thing, path, depth = queue.pop(0)
        for name in dir(thing):
            try:
                member = getattr(thing, name)
            except AttributeError:
                continue
            assert not isinstance(member, types.ModuleType), f"{path}.{name}"
            assert not hasattr(member, "__globals__"), f"{path}.{name}"
            key = (type(member).__name__, getattr(member, "__qualname__", None) or repr(member)[:80])
            if depth < 6 and key not in seen:
                seen.add(key)
                queue.append((member, f"{path}.{name}", depth + 1))


@pytest.mark.parametrize("make", [
    lambda base: combined_map._Api(base),
    lambda base: line_manage.Api.__new__(line_manage.Api),
    lambda base: analysis_setup.WebApi.__new__(analysis_setup.WebApi),
])
def test_every_public_method_is_exposed_under_its_own_name(tmp_path: Path, make) -> None:
    api = make(tmp_path)
    public = {n for n in dir(type(api)) if not n.startswith("_") and callable(getattr(type(api), n))}
    exposed = []
    mesa_shared.expose_bridge(types.SimpleNamespace(expose=lambda *f: exposed.extend(f)), api)
    assert {f.__name__ for f in exposed} == public


def test_no_window_hands_pywebview_a_whole_object() -> None:
    offenders = [f"{path.name}:{number}" for path in SOURCES
                 for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                 if re.search(r"\bjs_api\s*=", line)]
    assert offenders == []


# ---------------------------------------------------------------------------
# Scripts come with the program
# ---------------------------------------------------------------------------
def test_no_page_loads_a_script_or_style_from_the_network() -> None:
    remote = re.compile(r"""<(script|link)\b[^>]*\b(src|href)\s*=\s*["']https?://""", re.I)
    offenders = [f"{path.name}:{number}" for path in SOURCES
                 for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                 if remote.search(line)]
    assert offenders == []


# SHA-256 of the published files, with LF line endings. Change one only together with the file.
VENDORED = {
    "leaflet/leaflet.js": "db49d009c841f5ca34a888c96511ae936fd9f5533e90d8b2c4d57596f4e5641a",
    "leaflet/leaflet.css": "337bfca5cabd03b39815b2700febe2b3b7edf55921c59cd49f88ecb328212303",
    "leaflet/leaflet.draw.js": "b22a1f7385308e5adadd85a4c2d84e9fc523ebd70d37868cba0fe2387362460b",
    "leaflet/leaflet.draw.css": "5f30f74696873efee5cd7f6ab7eda7d63e5c5a3e3c3b6e0ab2068662928df31f",
    "html2canvas/html2canvas.min.js": "e87e550794322e574a1fda0c1549a3c70dae5a93d9113417a429016838eab8cb",
    "chartjs/chart.umd.js": "74401d738dd3e03ee5dfb3b6841210fe2c4ead8a960c4011ca4ba0b78a9fd8f3",
}


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_vendored_files_are_the_published_ones_and_can_be_inlined(name: str) -> None:
    data = (ROOT / "system_resources" / "vendor" / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == VENDORED[name]
    assert b"</script" not in data.lower()


def test_a_helper_takes_scripts_from_the_program_before_the_data_folder(tmp_path: Path, monkeypatch) -> None:
    program, data = tmp_path / "program", tmp_path / "data"
    for root in (program / "_internal", data):
        folder = root / "system_resources" / "vendor" / "leaflet"
        folder.mkdir(parents=True)
        (folder / "leaflet.js").write_text(root.name, encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "unpacked"), raising=False)
    monkeypatch.setattr(sys, "executable", str(program / "tools" / "special_focus.exe"))
    assert mesa_shared.vendor_dir("leaflet", "leaflet.js", data) == program / "_internal" / "system_resources" / "vendor" / "leaflet"


# ---------------------------------------------------------------------------
# Data is shown, never interpreted
# ---------------------------------------------------------------------------
def _browser() -> str | None:
    found = [shutil.which(n) for n in ("msedge", "chrome", "google-chrome", "chromium")]
    found += [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    return next((p for p in found if p and os.path.isfile(p)), None)


def bad(field: str) -> str:
    """A name that becomes an element wherever it is treated as HTML, also from inside an attribute."""
    return f"""{field}"'><img src=x data-mesaprobe="{field}">"""


_HARNESS = r"""
(function(){
  var DATA = __DATA__, shown = {}, injected = {}, errors = [];
  window.onerror = function(m){ errors.push(String(m)); };
  window.addEventListener('unhandledrejection', function(e){ errors.push(String(e.reason)); });
  window.__scan = function(){
    document.querySelectorAll('[data-mesaprobe]').forEach(function(e){ injected[e.getAttribute('data-mesaprobe')] = true; });
    var text = (document.body ? document.body.textContent : '') + ' ' +
      Array.prototype.map.call(document.querySelectorAll('[title]'), function(e){ return e.getAttribute('title'); }).join(' ');
    var re = /<img src=x data-mesaprobe="([\w.]+)">/g, m;
    while((m = re.exec(text))) shown[m[1]] = true;
  };
  window.pywebview = { api: new Proxy({}, { get: function(_t, name){
    if(typeof name !== 'string' || name === 'then') return undefined;
    return function(){
      var args = arguments, d = DATA[name];
      if(d && d.__by_arg !== undefined) d = d.values[args[d.__by_arg]];
      return Promise.resolve(JSON.parse(JSON.stringify(d === undefined ? {ok:true} : d)));
    };
  }})};
  function pause(ms){ return new Promise(function(r){ setTimeout(r, ms); }); }
  window.addEventListener('load', async function(){
    try{
      window.dispatchEvent(new Event('pywebviewready'));
      var steps = [__STEPS__];
      await pause(600); window.__scan();
      for(var i = 0; i < steps.length; i++){
        try{ await steps[i](); }catch(e){ errors.push('step ' + i + ': ' + e); }
        await pause(300); window.__scan();
      }
    }catch(e){ errors.push(String(e)); }
    fetch('/mesa-result', {method:'POST', body:JSON.stringify(
      {shown:Object.keys(shown), injected:Object.keys(injected), errors:errors})});
  });
  // Opens every popup and tooltip on a map, one at a time, looking after each.
  window.__openAll = function(map){
    map.eachLayer(function(l){
      if(l.getPopup && l.getPopup()){ l.openPopup(); window.__scan(); }
      if(l.getTooltip && l.getTooltip()){ l.openTooltip(); window.__scan(); }
    });
  };
})();
"""


class _Report(SimpleHTTPRequestHandler):
    """Serves the page's folder and takes the one report the page sends back."""

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        self.server.report = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(204)
        self.end_headers()
        self.server.arrived.set()


def _stop_browser(profile: Path) -> None:
    """End the headless browser. Edge's launcher exits at once, so it is found by its profile."""
    mine = []
    for process in psutil.process_iter(["cmdline"]):
        if any(str(profile) in part for part in (process.info["cmdline"] or [])):
            mine.append(process)
    for process in mine:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(mine, timeout=10)


def run_page(tmp_path: Path, page: str, data: dict, steps: list[str]) -> dict:
    browser = _browser()
    if not browser:
        pytest.skip("neither Edge nor Chrome is installed")
    # "<" is written as an escape so that no value can end the script block it sits in.
    script = (_HARNESS.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
              .replace("__STEPS__", ", ".join(f"async function(){{ {s} }}" for s in steps)))
    page = page.replace("<head>", "<head><script>" + script + "</script>", 1)
    (tmp_path / "view.html").write_text(page, encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Report, directory=str(tmp_path)))
    server.arrived, server.report = threading.Event(), b""
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tmp_path / "browser-profile"
    try:
        subprocess.Popen(
            [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
             "--disable-extensions", f"--user-data-dir={profile}", "--window-size=1400,900",
             "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
             f"http://127.0.0.1:{server.server_address[1]}/view.html"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert server.arrived.wait(90), "the page never reported back"
    finally:
        _stop_browser(profile)
        server.shutdown()
        server.server_close()
    return json.loads(server.report)


def check(result: dict, expected: set[str]) -> None:
    assert result["injected"] == [], "data became HTML"
    missing = expected - set(result["shown"])
    assert not missing, f"never shown, so not tested: {sorted(missing)}; page errors: {result['errors']}"


def _square(properties: dict, offset: float = 0.0) -> dict:
    x, y = 10.0 + offset, 59.0
    ring = [[x, y], [x + 0.5, y], [x + 0.5, y + 0.5], [x, y + 0.5], [x, y]]
    return {"type": "Feature", "properties": properties, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _collection(*features: dict) -> dict:
    return {"type": "FeatureCollection", "features": list(features)}


def _tiles(field: str) -> dict:
    return {"name": bad(field), "bounds": [10, 59, 11, 60], "minzoom": 0, "maxzoom": 8, "label": bad(field + "_label")}


def test_the_maps_window_shows_names_as_text(tmp_path: Path) -> None:
    zone = {"zone": bad("zone.name"), "fill": bad("zone.fill"), "total_area_km2": 1, "n_polygons": 2,
            "sens_mean": 3, "mean_n_assets": 4}
    profile = {"cluster_id": 1, "cluster_label": bad("class.label"), "fill": bad("class.fill"),
               "total_area_km2": 1, "n_polygons": 2, "top_asset_groups": bad("class.top")}
    cell = {"cluster_id": 1, "cluster_label": bad("class.cell_label"), "code": bad("class.code"), "p_max": 0.9,
            "coverage_index": bad("class.coverage"), "top_bins": bad("class.bins"), "fill": "#abcdef"}
    group = bad("results.group")
    data = {
        "area_stats": {"labels": [bad("area.label")], "descriptions": [bad("area.description")],
                       "values": [5], "colors": [bad("area.colour")], "total": 5},
        "mbtiles_catalog": {"groups": {group: {"kinds": {"sensitivity_max": _tiles("results.tiles")}}}},
        "segments_geojson": _collection(_square({"name": bad("line.name"), "seg": bad("line.seg"),
                                                 "code": bad("line.code"), "sens": bad("line.sens"), "fill": "#123456"})),
        "query_feature_info": {"ok": True, "info": {
            "title": bad("info.title"), "subtitle": bad("info.subtitle"), "assets": [bad("info.asset")],
            "metrics": [{"label": bad("info.metric"), "value": bad("info.value"), "unit": bad("info.unit")}]}},
        "asset_groups": [{"gid": 1, "label": bad("asset.label"), "color": bad("asset.colour"), "count": 1}],
        "asset_layer": _collection(_square({"id": bad("asset.id")})),
        "seg_levels": [{"name": "vector", "cells": 1}, {"name": "raster", "cells": 1}, {"name": "broken", "cells": 1}],
        "seg_modes": ["signatures"],
        "seg_tile_layers": {"__by_arg": 0, "values": {"vector": {"modes": {}}, "broken": {"modes": {}},
                                                      "raster": {"modes": {"signatures": _tiles("seg.tiles")}}}},
        "seg_needs_build": False,
        "seg_overview": {"__by_arg": 0, "values": {
            "vector": {"geojson": _collection(_square(dict(zone, zone=bad("zone.popup")))), "legend": [zone]},
            "broken": {"error": bad("seg.error")}}},
        "seg_panel": {"zones": [zone]},
        "segmv_runs": [{"run_id": "v", "layer": "v", "label": "v"}, {"run_id": "r", "layer": "r", "label": "r"},
                       {"run_id": "e", "layer": "e", "label": "e"}],
        "segmv_layer": {"__by_arg": 0, "values": {
            "v": {"layer": bad("class.layer"), "geojson": _collection(_square(cell)), "legend": [], "profile": [profile]},
            "r": {"layer": bad("class.raster_layer"), "raster": _tiles("class.tiles"), "legend": [], "profile": [profile]},
            "e": {"error": bad("class.error")}}},
    }

    def pick(select: str, value: str) -> str:
        return (f"var s=document.getElementById('{select}'); s.value='{value}';"
                " s.dispatchEvent(new Event('change'));")

    steps = [
        "document.getElementById('resSegChk').click();",
        "window.__openAll(maps.results);",
        "maps.results.fire('click', {latlng: L.latLng(59.2, 10.2)});",
        "showTab('seg');",
        "window.__openAll(maps.seg);",
        pick("segLevel", "raster"),
        pick("segLevel", "broken"),
        "showTab('class');",
        "window.__openAll(maps.class);",
        pick("classRun", "1"),
        "maps.class.fire('mousemove', {latlng: L.latLng(59.2, 10.2)});",
        pick("classRun", "2"),
        "showTab('asset');",
        "document.querySelector('#assetList input').click();",
        "window.__openAll(maps.asset);",
    ]
    result = run_page(tmp_path, combined_map.render_page(ROOT), data, steps)
    check(result, {
        "area.label", "area.description", "results.group", "results.tiles_label",
        "line.name", "line.seg", "line.code", "line.sens",
        "info.title", "info.subtitle", "info.asset", "info.metric", "info.value", "info.unit",
        "zone.name", "zone.popup", "seg.tiles", "seg.error",
        "class.label", "class.top", "class.cell_label", "class.code", "class.coverage", "class.bins",
        "class.layer", "class.raster_layer", "class.error",
        "asset.label", "asset.id",
    })


def _editor_page(template: str) -> str:
    bundle = mesa_shared.leaflet_bundle(ROOT, include_draw=True)
    return (template.replace("__MESA_LEAFLET_HEAD__", bundle.head_block)
            .replace("__MESA_LEAFLET_BODY_OPEN__", bundle.body_open)
            .replace("__MESA_OSM_TILE_URL__", "http://tiles.invalid/{z}/{x}/{y}.png"))


def test_the_study_area_editor_shows_names_as_text(tmp_path: Path) -> None:
    state = {
        "ok": True, "dirty": False, "stale_groups": {},
        "groups": [{"id": "g1", "name": bad("group.name"), "notes": ""}], "active_group_id": "g1",
        "geocode_categories": [bad("geocode.name")],
        "polygons": _collection(_square({"id": "p1", "title": bad("polygon.title"), "notes": bad("polygon.notes"),
                                         "created_at": "<img>", "group_id": "g1"})),
        "geocode_layer": {"category": bad("geocode.name"), "bounds": [10, 59, 11, 60],
                          "features": [_square({"label": bad("grid.label")}, 0.6)]},
        "analysis_preview": _collection(_square({"analysis_polygon_id": "p1", "analysis_polygon_title": bad("result.title"),
                                                 "sensitivity_code": bad("result.code"), "analysis_area_m2": 5})),
    }
    steps = [
        "window.__openAll(MAP);",
        "SELECTED_IDS.add('p1'); syncSelectionHighlights();",
        "window.__openAll(MAP);",
    ]
    result = run_page(tmp_path, _editor_page(analysis_setup.HTML_TEMPLATE), {"bootstrap": state}, steps)
    check(result, {"group.name", "polygon.title", "polygon.notes", "grid.label", "result.title", "result.code"})


def test_the_processing_minimap_shows_names_as_text(tmp_path: Path) -> None:
    bundle = mesa_shared.leaflet_bundle(ROOT, include_draw=False)
    page = (processing_internal.MAP_HTML.replace("__MESA_LEAFLET_HEAD__", bundle.head_block)
            .replace("__MESA_LEAFLET_BODY_OPEN__", bundle.body_open)
            .replace("__TILE_URL__", "http://tiles.invalid/{z}/{x}/{y}.png"))
    status = {"phase": bad("map.phase"), "cells": [{"id": bad("map.cell"), "state": "running", "n": 5,
                                                     "bbox": [59, 10, 60, 11]}]}
    result = run_page(tmp_path, page, {"get_status": status}, ["window.__openAll(MAP);"])
    check(result, {"map.phase", "map.cell"})


def test_the_web_map_that_is_handed_on_shows_names_as_text(tmp_path: Path) -> None:
    classes = {c: {"colour": "#ff0000", "description": bad(f"web.class_{c}")} for c in "ABCDE"}
    cell = {"p": [[10, 59], [11, 59], [11, 60]], "s": "A", "g": 1, "i": 2, "n": bad("web.names"), "a": 100}
    meta = {"classes": classes, "bounds": [10, 59, 11, 60], "doi": bad("web.doi"), "mesa_version": bad("web.version")}
    (tmp_path / "data").mkdir()
    (tmp_path / "lib").mkdir()
    # Stands in for deck.gl, which needs a graphics card; it keeps the hover callback.
    (tmp_path / "lib" / "deck.gl.min.js").write_text(
        "window.deck={WebMercatorViewport:function(){this.fitBounds=function(){return {longitude:10,latitude:59,zoom:5};};},"
        "DeckGL:function(p){window.__hover=p.onHover; this.setProps=function(){};},"
        "BitmapLayer:function(){},PolygonLayer:function(){},LightingEffect:function(){},AmbientLight:function(){},"
        "DirectionalLight:function(){},FlyToInterpolator:function(){}};", encoding="utf-8")
    (tmp_path / "data" / "settings.js").write_text(
        "window.MESA_SETTINGS=" + json.dumps({"title": bad("web.title"), "credit": bad("web.credit")}), encoding="utf-8")
    (tmp_path / "data" / "cells.js").write_text(
        "window.MESA_MAP=" + json.dumps({"meta": meta, "cells": [cell]}), encoding="utf-8")
    (tmp_path / "data" / "basemap.js").write_text("window.MESA_BASEMAP=[]", encoding="utf-8")
    steps = [f"window.__hover({{object: window.MESA_MAP.cells[0], x: 1, y: 1}});"]
    result = run_page(tmp_path, distributable_map._VIEW_HTML, {}, steps)
    check(result, {"web.title", "web.credit", "web.names", "web.class_A", "web.version"})
