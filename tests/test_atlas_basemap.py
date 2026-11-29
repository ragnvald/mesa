"""The atlas preview must say who it is when it asks OpenStreetMap for tiles."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import atlas_manage  # noqa: E402


def test_the_preview_basemap_is_requested_as_mesa(monkeypatch) -> None:
    asked: dict = {}
    fake = SimpleNamespace(
        add_basemap=lambda ax, **kwargs: asked.update(kwargs),
        providers=SimpleNamespace(OpenStreetMap=SimpleNamespace(Mapnik="mapnik")),
    )
    monkeypatch.setattr(atlas_manage, "ctx", fake)
    window = SimpleNamespace(
        map_ax=SimpleNamespace(set_facecolor=lambda _colour: None),
        map_gdf_plot=SimpleNamespace(crs=SimpleNamespace(to_epsg=lambda: 3857)),
        map_user_agent="MESA-Atlas/test",
    )

    atlas_manage.AtlasManagerWindow._draw_basemap(window, (0.0, 1.0), (0.0, 1.0))

    assert asked["headers"] == {"user-agent": "MESA-Atlas/test"}
