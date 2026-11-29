"""output/distributable_map: written from basic_mosaic, self-contained, settings kept."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import distributable_map as dm  # noqa: E402


def _flat(base: Path, rows: list[dict]) -> None:
    gpq = base / "output" / "geoparquet"
    gpq.mkdir(parents=True)
    gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_parquet(gpq / "tbl_flat.parquet")


def _row(code, group, sens, geom, groups=1):
    return {"code": code, "name_gis_geocodegroup": group, "sensitivity_code_max": sens,
            "importance_max": 3.0, "asset_groups_total": groups, "asset_group_names": "a, b",
            "area_m2": 1_000_000.0, "index_owa": 50.0, "geometry": geom}


def _cells(folder: Path) -> dict:
    text = (folder / "data" / "cells.js").read_text(encoding="utf-8")
    assert text.startswith("window.MESA_MAP=") and text.rstrip().endswith(";")
    return json.loads(text.rstrip()[len("window.MESA_MAP="):-1])


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(dm, "_bake_basemaps", lambda *a, **k: [])


def test_writes_a_self_contained_folder_from_the_mosaic_only(tmp_path):
    holed = Polygon(box(0, 0, 1, 1).exterior.coords, [box(0.4, 0.4, 0.6, 0.6).exterior.coords])
    _flat(tmp_path, [
        _row("m1", "basic_mosaic", "A", holed, groups=3),
        _row("m2", "basic_mosaic", "C", MultiPolygon([box(2, 0, 3, 1), box(4, 0, 5, 1)])),
        _row("m3", "basic_mosaic", None, box(6, 0, 7, 1)),
        _row("h1", "H3_R07", "B", box(0, 0, 9, 9)),
    ])
    folder = dm.build_distributable_map(tmp_path, log=lambda m: None)

    assert folder == tmp_path / "output" / "distributable_map"
    for rel in ("view.html", "README.txt", "lib/deck.gl.min.js", "lib/deck.gl-LICENSE.txt",
                "data/cells.js", "data/settings.js", "data/basemap.js"):
        assert (folder / rel).is_file(), rel
    html = (folder / "view.html").read_text(encoding="utf-8")
    # Everything is loaded from the folder itself: a page opened from disk cannot fetch.
    assert 'src="lib/deck.gl.min.js"' in html and "fetch(" not in html and "https://unpkg" not in html

    data = _cells(folder)
    assert data["meta"]["group"] == "basic_mosaic" and data["meta"]["cells"] == 3
    ids = sorted(c["id"] for c in data["cells"])
    assert ids == ["m1", "m2", "m2"]                  # no H3 cell, no unclassified one, multipolygon split
    holed_cell = next(c for c in data["cells"] if c["id"] == "m1")
    assert len(holed_cell["p"]) == 2 and holed_cell["g"] == 3   # outer ring and hole
    assert set(data["meta"]["classes"]) == set("ABCDE")


def test_the_communicators_settings_survive_a_new_run(tmp_path):
    _flat(tmp_path, [_row("m1", "basic_mosaic", "B", box(0, 0, 1, 1))])
    folder = dm.build_distributable_map(tmp_path, log=lambda m: None)
    (folder / "data" / "settings.js").write_text('window.MESA_SETTINGS={title:"Volta"};', encoding="utf-8")
    dm.build_distributable_map(tmp_path, log=lambda m: None)
    assert "Volta" in (folder / "data" / "settings.js").read_text(encoding="utf-8")


def test_no_mosaic_writes_nothing(tmp_path):
    _flat(tmp_path, [_row("h1", "H3_R07", "B", box(0, 0, 1, 1))])
    messages = []
    assert dm.build_distributable_map(tmp_path, log=messages.append) is None
    assert not (tmp_path / "output" / "distributable_map").exists()
    assert any("basic_mosaic" in m for m in messages)


def test_tile_maths_round_trip():
    x, y = dm._tile_xy(10.75, 59.91, 10)
    lon, lat = dm._tile_lonlat(x, y, 10)
    assert abs(lon - 10.75) < 1e-9 and abs(lat - 59.91) < 1e-9


def test_the_projects_own_colours_are_used(tmp_path: Path) -> None:
    lines = ["[A]", "category_colour = #010203", "description = Top ; a remark"]
    (tmp_path / "config.ini").write_text(chr(10).join(lines), encoding="utf-8")
    assert dm._read_classes(tmp_path)["A"] == {"colour": "#010203", "description": "Top"}
