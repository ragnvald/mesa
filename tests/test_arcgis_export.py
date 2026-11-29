"""output/arcgis: a file geodatabase and map files for ArcGIS Pro, written without ArcGIS."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import pyogrio
import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import arcgis_export  # noqa: E402
import qgis_results_project as qrp  # noqa: E402


def _project(base: Path, groups=("basic_mosaic", "H3_R08", "2019 wards")) -> gpd.GeoDataFrame:
    rows = []
    for g, group in enumerate(groups):
        for n in range(6):
            x, y = 10.0 + 0.01 * n, 59.0 + 0.02 * g
            code = "ABCDE"[n % 5]
            rows.append({
                "name_gis_geocodegroup": group, "code": f"{group}-{n}",
                "sensitivity_code_max": code, "importance_code_max": code,
                "assets_overlap_total": n, "index_owa": n * 20 - 20 if n else 0,
                # One cell far outside int32 and far above the median of its group.
                "area_m2": 3_000_000_000 if (g == 0 and n == 5) else 10_000 + n,
                "geometry": box(x, y, x + 0.009, y + 0.009),
            })
    flat = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    folder = base / "output" / "geoparquet"
    folder.mkdir(parents=True)
    flat.to_parquet(folder / "tbl_flat.parquet", write_covering_bbox=False)
    (base / "config.ini").write_text(
        "[DEFAULT]\nmesa_version = 5.8.0\n[A]\ncategory_colour = #010203\ndescription = Very high\n", encoding="utf-8")
    return flat


def _documents(folder: Path) -> dict[str, dict]:
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.mapx")}


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    base = tmp_path_factory.mktemp("project")
    flat = _project(base)
    messages: list[str] = []
    folder = arcgis_export.build_arcgis_export(base, log=messages.append)
    assert folder == base / "output" / "arcgis", messages
    return base, flat, folder


def test_every_group_becomes_a_feature_class_with_all_rows_and_columns(export) -> None:
    _, flat, folder = export
    gdb = folder / "mesa_results.gdb"
    assert sorted(name for name, _ in pyogrio.list_layers(gdb)) == ["H3_R08", "basic_mosaic", "g_2019_wards"]
    back = pyogrio.read_dataframe(gdb, layer="basic_mosaic").sort_values("code")
    assert list(back.code) == [f"basic_mosaic-{n}" for n in range(6)]
    assert set(flat.columns) - {"geometry"} <= set(back.columns)
    assert back.area_m2.max() == 3_000_000_000  # too large for 32 bits: kept exactly, as a double
    assert str(pyogrio.read_info(gdb, layer="H3_R08")["dtypes"][list(
        pyogrio.read_info(gdb, layer="H3_R08")["fields"]).index("assets_overlap_total")]) == "int32"


def test_the_map_files_point_only_to_data_and_fields_that_exist(export) -> None:
    _, _, folder = export
    gdb = folder / "mesa_results.gdb"
    fields = {name: set(pyogrio.read_info(gdb, layer=name)["fields"]) for name, _ in pyogrio.list_layers(gdb)}
    documents = _documents(folder)
    assert sorted(documents) == ["mesa_results_3d_asset_overlap.mapx", "mesa_results_3d_sensitivity.mapx",
                                 "mesa_results_map.mapx"]
    for name, document in documents.items():
        layers = document["layerDefinitions"]
        assert document["mapDefinition"]["layers"] == [layer["uRI"] for layer in layers]
        assert len({layer["uRI"] for layer in layers}) == len(layers), name
        assert [layer["visibility"] for layer in layers].count(True) == 1
        assert layers[0]["visibility"] and layers[0]["name"].startswith("basic_mosaic")
        for layer in layers:
            connection = layer["featureTable"]["dataConnection"]
            assert connection["workspaceConnectionString"] == "DATABASE=.\\mesa_results.gdb"
            used = set(layer["renderer"].get("fields", []))
            used |= {layer["renderer"]["field"]} if "field" in layer["renderer"] else set()
            used |= set(re.findall(r"\$feature\.(\w+)", json.dumps(layer.get("extrusion", {}))))
            assert used <= fields[connection["dataset"]], (name, layer["name"], used)
        ground = document["elevationSurfaceLayerDefinitions"][0]["uRI"]
        assert document["mapDefinition"]["groundElevationSurfaceLayer"] == ground
        assert {layer["layerElevation"]["elevationSurfaceLayerURI"] for layer in layers} == {ground}
        assert document["mapDefinition"]["spatialReference"]["wkid"] == 32632


def test_the_scenes_extrude_by_the_same_heights_as_the_qgis_views(export) -> None:
    base, _, folder = export
    _, _, geo_metadata, stats = qrp._scan_flat(base / "output" / "geoparquet" / "tbl_flat.parquet")
    _, extent = qrp._scene_spatial_context(geo_metadata)
    latitude = qrp._centre_lonlat(geo_metadata)[1]
    top, threshold = qrp._group_landscape("basic_mosaic", extent, latitude, stats["basic_mosaic"])
    documents = _documents(folder)
    for name in ("mesa_results_3d_sensitivity.mapx", "mesa_results_3d_asset_overlap.mapx"):
        scene = documents[name]
        assert scene["mapDefinition"]["mapType"] == "Scene"
        assert scene["mapDefinition"]["defaultViewingMode"] == "SceneLocal"
        layer = scene["layerDefinitions"][0]
        assert layer["featureTable"]["definitionExpression"] == "assets_overlap_total > 0"
        assert layer["extrusion"]["extrusionType"] == "Base"
        expression = layer["extrusion"]["extrusionExpressionInfo"]["expression"]
        assert expression.startswith(f"if ($feature.area_m2 > {threshold:.1f}) "
                                     f"{{ return {top * qrp._OUTSIZED_HEIGHT_RATIO:.3f}; }}")
        assert f"{top:.3f}" in expression
    sensitivity = documents["mesa_results_3d_sensitivity.mapx"]["layerDefinitions"][0]
    colour = sensitivity["renderer"]["groups"][0]["classes"][0]["symbol"]["symbol"]["symbolLayers"][0]["color"]
    assert colour["values"] == [1, 2, 3, 100]  # the project's own colour for A


def test_running_again_replaces_the_folder(export) -> None:
    base, _, folder = export
    (folder / "left_over.txt").write_text("old", encoding="utf-8")
    assert arcgis_export.build_arcgis_export(base) == folder
    assert not (folder / "left_over.txt").exists()
    assert sorted(p.name for p in (base / "output").iterdir()) == ["arcgis", "geoparquet"]


def test_without_results_nothing_is_written_and_nothing_raises(tmp_path: Path) -> None:
    messages: list[str] = []
    assert arcgis_export.build_arcgis_export(tmp_path, log=messages.append) is None
    assert messages and "Skipped" in messages[0]
    assert not (tmp_path / "output").exists()


def test_a_layer_too_large_is_left_out_and_said_so(tmp_path: Path, monkeypatch) -> None:
    _project(tmp_path, groups=("basic_mosaic",))
    monkeypatch.setattr(arcgis_export, "MAX_CELLS_PER_GROUP", 2)
    messages: list[str] = []
    assert arcgis_export.build_arcgis_export(tmp_path, log=messages.append) is None
    assert any("left out" in m for m in messages)


def test_names_the_geodatabase_cannot_hold_are_changed_and_stay_apart() -> None:
    names = arcgis_export._feature_class_names(["2019 wards", "2019-wards", "gdb_x", "Ærø", "H3_R08"])
    assert names["H3_R08"] == "H3_R08"
    assert len({n.lower() for n in names.values()}) == len(names)
    assert all(re.fullmatch(r"[A-Za-z][0-9A-Za-z_]*", n) for n in names.values())
    assert not any(n.lower().startswith("gdb_") for n in names.values())


def test_a_backup_leaves_the_second_copy_of_the_results_out(tmp_path: Path) -> None:
    import mesa

    output = tmp_path / "output"
    assert mesa._classify_output_file(output / "arcgis" / "mesa_results.gdb" / "a.gdbtable", output) is None
    assert mesa._classify_output_file(output / "geoparquet" / "tbl_flat.parquet", output) == "databases"
