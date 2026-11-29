"""Write output/arcgis: the results for ArcGIS Pro, as a file geodatabase and map files.

mesa_results.gdb holds one feature class per geocode group with every column of
tbl_flat. Three map files point into it: a 2D map (sensitivity, importance, overlap
index) and two local scenes matching the QGIS project's 3D landscapes, sensitivity
and asset overlap, with the same colours and column heights.

The map files (.mapx) follow Esri's published CIM specification
(github.com/Esri/cim-spec) and map files saved by ArcGIS Pro 3. They have not been
opened in ArcGIS. Best-effort by contract: a failure is logged and None returned.
See learning.md "ArcGIS files written without ArcGIS".
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Callable

import qgis_results_project as qrp

FOLDER_NAME = "arcgis"
GDB_NAME = "mesa_results.gdb"
MAP_2D = "mesa_results_map.mapx"
SCENE_SENSITIVITY = "mesa_results_3d_sensitivity.mapx"
SCENE_OVERLAP = "mesa_results_3d_asset_overlap.mapx"
# The version a map file states is the oldest ArcGIS Pro that will open it.
MAPX_VERSION, MAPX_BUILD = "3.0.0", 36056
# A larger layer would make the stage take long and the folder very big.
MAX_CELLS_PER_GROUP = 2_000_000
BATCH_ROWS = 50_000

_GROUP_COLUMN = "name_gis_geocodegroup"
_METRES = {"uwkid": 9001}
_GROUND = "CIMPATH=map/ground.json"
# The direction the key light of the QGIS 3D views comes from.
_SUN_AZIMUTH, _SUN_ALTITUDE = 38.0, 55.0
_OWA_UPPER = (20, 40, 60, 80, 100)


def _feature_class_names(groups: list[str]) -> dict[str, str]:
    """A geodatabase name for each geocode group: letters, digits and _, starting with a letter."""
    names: dict[str, str] = {}
    taken: set[str] = set()
    for group in groups:
        name = re.sub(r"[^0-9A-Za-z_]", "_", str(group)).strip("_") or "layer"
        if not name[0].isalpha() or name.lower().startswith(("gdb_", "sde_", "delta_")):
            name = "g_" + name
        name = base = name[:60]
        number = 1
        while name.lower() in taken:
            number += 1
            name = f"{base}_{number}"
        taken.add(name.lower())
        names[group] = name
    return names


def _integer_types(data) -> dict[str, str]:
    """Int32 where every value fits, else double: ArcGIS before 3.2 has no 64 bit integer."""
    import pyarrow as pa
    import pyarrow.compute as pc

    kinds = {}
    for field in data.schema:
        if pa.types.is_integer(field.type):
            limits = pc.min_max(data.to_table(columns=[field.name])[field.name]).as_py()
            fits = all(v is None or -2**31 <= v < 2**31 for v in limits.values())
            kinds[field.name] = "Int32" if fits else "float64"
    return kinds


def _write_geodatabase(flat: Path, gdb: Path, names: dict[str, str], geo_metadata: dict) -> dict[str, int]:
    """Copy tbl_flat into one feature class per group, a batch at a time. Returns rows per group."""
    import geopandas as gpd
    import pyarrow.dataset as ds
    import pyogrio
    import shapely
    from pyproj import CRS

    data = ds.dataset(flat, format="parquet")
    geometry_column = geo_metadata.get("primary_column") or "geometry"
    column = (geo_metadata.get("columns") or {}).get(geometry_column) or {}
    crs = CRS.from_json_dict(column["crs"]) if column.get("crs") else CRS.from_epsg(4326)
    integers = _integer_types(data)
    written: dict[str, int] = {}
    for batch in data.to_batches(batch_size=BATCH_ROWS):
        frame = batch.to_pandas()
        if frame.empty:
            continue
        frame = frame.reset_index(drop=True)
        geometry = shapely.from_wkb(frame.pop(geometry_column).to_numpy())
        polygons = (shapely.get_type_id(geometry) == 3) | (shapely.get_type_id(geometry) == 6)
        polygons &= ~shapely.is_empty(geometry)
        for name, kind in integers.items():
            frame[name] = frame[name].astype(kind)
        for group, rows in frame.groupby(_GROUP_COLUMN, observed=True).indices.items():
            if group not in names:
                continue
            rows = rows[polygons[rows]]
            if not len(rows):
                continue
            part = gpd.GeoDataFrame(frame.iloc[rows], geometry=geometry[rows], crs=crs)
            pyogrio.write_dataframe(part, gdb, layer=names[group], driver="OpenFileGDB",
                                    geometry_type="MultiPolygon", promote_to_multi=True,
                                    append=group in written)
            written[group] = written.get(group, 0) + len(part)
    return written


# ---------------------------------------------------------------------------
# The CIM objects of a map file
# ---------------------------------------------------------------------------
def _rgb(colour) -> list[int]:
    if isinstance(colour, str):
        text = colour.strip().lstrip("#")
        return [int(text[i:i + 2], 16) for i in (0, 2, 4)]
    return [int(v) for v in colour[:3]]


def _fill(colour) -> dict:
    return {"type": "CIMSymbolReference", "symbol": {"type": "CIMPolygonSymbol", "symbolLayers": [
        {"type": "CIMSolidFill", "enable": True,
         "color": {"type": "CIMRGBColor", "values": [*_rgb(colour), 100]}}]}}


def _codes_renderer(field: str, heading: str, classes: list[tuple[str, str, object]]) -> dict:
    """A colour for each A to E code; classes holds (code, label, colour)."""
    return {
        "type": "CIMUniqueValueRenderer", "fields": [field], "useDefaultSymbol": False,
        "defaultLabel": "<all other values>", "defaultSymbol": _fill((190, 190, 190)),
        "defaultSymbolPatch": "Default",
        "groups": [{"type": "CIMUniqueValueGroup", "heading": heading, "classes": [
            {"type": "CIMUniqueValueClass", "label": label, "patch": "Default", "visible": True,
             "symbol": _fill(colour), "values": [{"type": "CIMUniqueValue", "fieldValues": [code]}]}
            for code, label, colour in classes]}],
    }


def _overlap_index_renderer() -> dict:
    return {
        "type": "CIMClassBreaksRenderer", "field": "index_owa", "classBreakType": "GraduatedColor",
        "classificationMethod": "Manual", "minimumBreak": 0, "showInAscendingOrder": True,
        "heading": "Overlap index (OWA)", "useDefaultSymbol": False,
        "breaks": [{"type": "CIMClassBreak", "label": label, "patch": "Default", "symbol": _fill(colour),
                    "upperBound": upper}
                   for upper, (_, colour, label) in zip(_OWA_UPPER, qrp._OWA_BINS)],
    }


def _column_heights(group: dict, expression: str) -> dict:
    """Extrusion by an Arcade expression; outsized cells stay low slabs, as in QGIS."""
    if group["area_threshold"] is not None:
        expression = (f"if ($feature.area_m2 > {group['area_threshold']:.1f}) "
                      f"{{ return {group['top'] * qrp._OUTSIZED_HEIGHT_RATIO:.3f}; }}\n{expression}")
    return {"type": "CIMFeatureExtrusion", "extrusionType": "Base", "extrusionUnit": _METRES,
            "extrusionExpressionInfo": {"type": "CIMExpressionInfo", "title": "MESA column height",
                                        "expression": expression, "returnType": "Default"}}


def _sensitivity_height(group: dict) -> str:
    ratios = qrp._SENSITIVITY_HEIGHT_RATIOS
    cases = ", ".join(f"'{code}', {group['top'] * ratios[code]:.3f}" for code in "ABCD")
    return f"return Decode($feature.sensitivity_code_max, {cases}, {group['top'] * ratios['E']:.3f});"


def _overlap_height(group: dict) -> str:
    return (f"return DefaultValue($feature.assets_overlap_total, 0) / {group['maximum']} "
            f"* {group['top']:.3f};")


def _layer(uri: str, title: str, dataset: str, renderer: dict, *, visible: bool,
           definition: str | None = None, extrusion: dict | None = None) -> dict:
    table = {
        "type": "CIMFeatureTable", "displayField": "code", "editable": False,
        # Relative to the map file, so the folder can be moved or handed on.
        "dataConnection": {"type": "CIMStandardDataConnection",
                           "workspaceConnectionString": f"DATABASE=.\\{GDB_NAME}",
                           "workspaceFactory": "FileGDB", "dataset": dataset,
                           "datasetType": "esriDTFeatureClass"},
        "studyAreaSpatialRel": "esriSpatialRelUndefined", "searchOrder": "esriSearchOrderSpatial",
    }
    if definition:
        table["definitionExpression"] = definition
    layer = {
        "type": "CIMFeatureLayer", "name": title, "uRI": uri,
        "sourceModifiedTime": {"type": "TimeInstant"}, "useSourceMetadata": True,
        "layerElevation": {"type": "CIMLayerElevationSurface", "elevationSurfaceLayerURI": _GROUND},
        "expanded": False, "layerType": "Operational", "showLegends": True, "visibility": visible,
        "displayCacheType": "Permanent", "maxDisplayCacheAge": 5, "showPopups": True,
        "serviceLayerID": -1, "refreshRate": -1, "refreshRateUnit": "esriTimeUnitsSeconds",
        "blendingMode": "Alpha", "featureElevationExpression": "0", "featureTable": table,
        "htmlPopupEnabled": True, "selectable": True, "featureCacheType": "Session",
        "renderer": renderer, "scaleSymbols": True, "snappable": True,
    }
    if extrusion:
        layer["extrusion"] = extrusion
        layer["layer3DProperties"] = {
            "type": "CIM3DLayerProperties", "castShadows": False, "isLayerLit": True,
            "layerFaceCulling": "None", "maxDistance": -1, "minDistance": -1,
            "verticalExaggeration": 1, "exaggerationMode": "ScaleZ", "verticalUnit": _METRES,
            "lighting": "OneSideDataNormal",
        }
    return layer


def _document(name: str, layers: list[dict], extent: tuple, epsg: int, *, scene: bool) -> dict:
    reference = {"wkid": epsg, "latestWkid": 3857 if epsg == 3857 else epsg}
    xmin, ymin, xmax, ymax = extent
    pad = max(xmax - xmin, ymax - ymin) * 0.04
    definition = {
        "type": "CIMMap", "name": name, "uRI": "CIMPATH=map/map.json",
        "sourceModifiedTime": {"type": "TimeInstant"}, "useSourceMetadata": True,
        "layers": [layer["uRI"] for layer in layers],
        "defaultViewingMode": "SceneLocal" if scene else "Map",
        "mapType": "Scene" if scene else "Map",
        "groundElevationSurfaceLayer": _GROUND,
        "defaultExtent": {"xmin": xmin - pad, "ymin": ymin - pad, "xmax": xmax + pad, "ymax": ymax + pad,
                          "spatialReference": reference},
        "spatialReference": reference,
        "generalPlacementProperties": {"type": "CIMStandardGeneralPlacementProperties",
                                       "invertedLabelTolerance": 2},
        "colorModel": "RGB",
    }
    if scene:
        azimuth, altitude = math.radians(_SUN_AZIMUTH), math.radians(_SUN_ALTITUDE)
        definition["illumination"] = {
            "type": "CIMIlluminationProperties", "ambientLight": 50,
            "sunPositionX": math.sin(azimuth) * math.cos(altitude),
            "sunPositionY": math.cos(azimuth) * math.cos(altitude),
            "sunPositionZ": math.sin(altitude), "illuminationSource": "AbsoluteSunPosition",
            "sunAzimuth": _SUN_AZIMUTH, "sunAltitude": _SUN_ALTITUDE, "showShadows3D": False,
        }
        definition["backgroundColor"] = {"type": "CIMRGBColor", "values": [214, 228, 238, 100]}
    ground = {
        "type": "CIMElevationSurfaceLayer", "name": "Ground", "uRI": _GROUND, "useSourceMetadata": True,
        "description": "Ground", "expanded": False, "layerType": "Operational", "showLegends": False,
        "visibility": True, "displayCacheType": "Permanent", "maxDisplayCacheAge": 5, "showPopups": True,
        "serviceLayerID": -1, "refreshRate": -1, "refreshRateUnit": "esriTimeUnitsSeconds",
        "blendingMode": "Alpha", "elevationMode": "BaseGlobeSurface", "verticalExaggeration": 1,
        "color": {"type": "CIMRGBColor", "values": [255, 255, 255, 100]},
    }
    return {"type": "CIMMapDocument", "version": MAPX_VERSION, "build": MAPX_BUILD,
            "mapDefinition": definition, "layerDefinitions": layers,
            "elevationSurfaceLayerDefinitions": [ground]}


def _map_documents(base: Path, groups: list[dict], extent: tuple, epsg: int) -> dict[str, dict]:
    """The three map files. groups: name, dataset, maximum, top, area_threshold."""
    from distributable_map import _read_classes

    classes = _read_classes(base)
    seed = [(code, f"{code} {classes[code]['description']}", classes[code]["colour"]) for code in "ABCDE"]
    ramp = [(code, f"{code} {classes[code]['description']}", qrp._SENSITIVITY_3D_COLORS[code])
            for code in "ABCDE"]
    flat_layers, sensitivity, overlap = [], [], []
    for number, group in enumerate(groups):
        dataset, title = group["dataset"], group["name"]
        for kind, label, renderer, definition in (
            ("sensitivity", "Sensitivity", _codes_renderer("sensitivity_code_max", "Sensitivity", seed), None),
            ("importance", "Importance", _codes_renderer(
                "importance_code_max", "Importance",
                [(code, code, classes[code]["colour"]) for code in "ABCDE"]), None),
            ("overlap_index", "Overlap index (OWA)", _overlap_index_renderer(), "index_owa > 0"),
        ):
            flat_layers.append(_layer(
                f"CIMPATH=map/{dataset.lower()}_{kind}.json", f"{title} — {label}", dataset, renderer,
                visible=number == 0 and kind == "sensitivity", definition=definition))
        if group["maximum"] <= 0:
            continue
        for layers, label, renderer, height in (
            (sensitivity, "3D sensitivity", _codes_renderer("sensitivity_code_max", "Sensitivity", seed),
             _sensitivity_height),
            (overlap, "3D asset overlap",
             _codes_renderer("sensitivity_code_max", "Sensitivity", ramp), _overlap_height),
        ):
            layers.append(_layer(
                f"CIMPATH=map/{dataset.lower()}_3d.json", f"{title} — {label}", dataset, renderer,
                visible=not layers, definition="assets_overlap_total > 0",
                extrusion=_column_heights(group, height(group))))
    documents = {MAP_2D: _document("MESA results", flat_layers, extent, epsg, scene=False)}
    if sensitivity:
        documents[SCENE_SENSITIVITY] = _document("MESA 3D sensitivity", sensitivity, extent, epsg, scene=True)
        documents[SCENE_OVERLAP] = _document("MESA 3D asset overlap", overlap, extent, epsg, scene=True)
    return documents


_README = """MESA results for ArcGIS Pro
===========================

This is a first version. It was written from Esri's published file specification and
has not been opened in ArcGIS. If something does not open or looks wrong, please tell
us: https://github.com/ragnvald/mesa/issues

How to open (ArcGIS Pro 3.0 or newer)
1. Open or create a project.
2. On the Insert tab, choose Import Map, and pick one of the map files:
     {maps}
3. Each layer is one geocode group. Only the first is switched on; switch on others in
   the Contents pane. Add a basemap if you want one.

{gdb} holds the data, one feature class per geocode group. Keep the map files and
the geodatabase in the same folder. If a layer shows a red exclamation mark, point it
to the geodatabase again.

MESA replaces this folder when the results are processed again: save your own work in
your ArcGIS project, not here.
Written by MESA {version}.
"""


def build_arcgis_export(base_dir: str | Path, log: Callable[[str], None] | None = None) -> Path | None:
    """Write output/arcgis from tbl_flat. Returns the folder, or None. Never raises."""
    def _log(message: str) -> None:
        if log is not None:
            try:
                log(f"[ArcGIS] {message}")
            except Exception:
                pass

    base = Path(base_dir)
    flat = base / "output" / "geoparquet" / "tbl_flat.parquet"
    target = base / "output" / FOLDER_NAME
    staging = base / "output" / f"{FOLDER_NAME}.partial"
    try:
        if not flat.exists():
            _log(f"Skipped: {flat} not found (run processing first).")
            return None
        names, maxima, geo_metadata, stats = qrp._scan_flat(flat)
        context = qrp._scene_spatial_context(geo_metadata)
        if not names or context is None:
            _log("Skipped: tbl_flat has no geocode groups or no usable coordinate system.")
            return None
        crs, extent = context
        names = sorted(names, key=lambda g: (g != "basic_mosaic", g))
        too_large = [g for g in names if (stats.get(g) or {}).get("cells", 0) > MAX_CELLS_PER_GROUP]
        for group in too_large:
            _log(f"{group} left out: more than {MAX_CELLS_PER_GROUP:,} cells.")
        names = [g for g in names if g not in too_large]
        datasets = _feature_class_names(names)

        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        written = _write_geodatabase(flat, staging / GDB_NAME, datasets, geo_metadata)
        if not written:
            _log("Skipped: no polygons to write.")
            shutil.rmtree(staging, ignore_errors=True)
            return None
        centre = qrp._centre_lonlat(geo_metadata)
        latitude = centre[1] if centre is not None else 0.0
        groups = []
        for name in names:
            if name not in written:
                continue
            top, area_threshold = qrp._group_landscape(name, extent, latitude, stats.get(name) or {})
            groups.append({"name": name, "dataset": datasets[name], "maximum": maxima.get(name, 0),
                           "top": top, "area_threshold": area_threshold})
        documents = _map_documents(base, groups, extent, crs.to_epsg())
        for filename, document in documents.items():
            (staging / filename).write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8")
        from mesa_shared import config_mesa_version
        (staging / "README.txt").write_text(_README.format(
            maps="\n     ".join(documents), gdb=GDB_NAME,
            version=config_mesa_version(base / "config.ini") or "5"), encoding="utf-8")

        # The old folder is moved aside first: if ArcGIS holds it open, it stays whole.
        old = base / "output" / f"{FOLDER_NAME}.old"
        shutil.rmtree(old, ignore_errors=True)
        if target.exists():
            try:
                target.rename(old)
            except OSError as exc:
                _log(f"The folder output/{FOLDER_NAME} is in use ({exc}). Close ArcGIS Pro and run the stage again.")
                shutil.rmtree(staging, ignore_errors=True)
                return None
        staging.rename(target)
        shutil.rmtree(old, ignore_errors=True)
        _log(f"Wrote output/{FOLDER_NAME}: {len(written)} feature class(es), "
             f"{sum(written.values()):,} polygons, {len(documents)} map file(s).")
        return target
    except Exception as exc:
        _log(f"Export failed ({type(exc).__name__}: {exc}).")
        shutil.rmtree(staging, ignore_errors=True)
        return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write output/arcgis")
    parser.add_argument("--original_working_directory", default=".")
    arguments = parser.parse_args()
    build_arcgis_export(arguments.original_working_directory, log=print)
