# -*- coding: utf-8 -*-
"""Shared constants for MESA helper scripts.

Centralises file names, directory paths, and other values that were
previously duplicated as magic strings across multiple helpers.  Import from
here rather than hard-coding literals so that a rename or path change only
needs to be made in one place.

Intentionally stdlib-only and side-effect-free.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Ownership and license (shown on the About tab and in the build)
# ---------------------------------------------------------------------------

COPYRIGHT_LINE = "Copyright (C) 2023-2026 Ragnvald Larsen"
LICENSE_ID = "GPL-3.0-or-later"
LICENSE_SHORT = ("MESA is free software under the GNU General Public License, version 3 or later. "
                 "It comes with no warranty.")
LICENSE_NOTICE = (
    "MESA is free software: you can redistribute it and/or modify it under the terms of the GNU "
    "General Public License as published by the Free Software Foundation, either version 3 of the "
    "License, or (at your option) any later version.\n\n"
    "MESA is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even "
    "the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU "
    "General Public License for more details."
)
SOURCE_URL = "https://github.com/ragnvald/mesa"

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

PARQUET_SUBDIR = "output/geoparquet"
"""Default sub-path (relative to project root) for GeoParquet outputs."""

# ---------------------------------------------------------------------------
# GeoParquet table file names
# ---------------------------------------------------------------------------

# Asset tables
TABLE_ASSET_GROUP       = "tbl_asset_group.parquet"
TABLE_ASSET_OBJECT      = "tbl_asset_object.parquet"
TABLE_ASSET_HIERARCHY   = "tbl_asset_hierarchy.parquet"

# Geocode tables
TABLE_GEOCODE_GROUP     = "tbl_geocode_group.parquet"
TABLE_GEOCODE_OBJECT    = "tbl_geocode_object.parquet"

# Line tables
TABLE_LINES             = "tbl_lines.parquet"
TABLE_LINES_ORIGINAL    = "tbl_lines_original.parquet"

# Atlas
TABLE_ATLAS             = "tbl_atlas.parquet"

# Processing / flat result tables
TABLE_FLAT              = "tbl_flat.parquet"
TABLE_STACKED           = "tbl_stacked.parquet"
TABLE_SEGMENT_FLAT      = "tbl_segment_flat.parquet"
TABLE_SEGMENTS          = "tbl_segments.parquet"

# Analysis tables
TABLE_ANALYSIS_POLYGONS = "tbl_analysis_polygons.parquet"
TABLE_ANALYSIS_GROUP    = "tbl_analysis_group.parquet"
TABLE_ANALYSIS_FLAT     = "tbl_analysis_flat.parquet"
TABLE_ANALYSIS_STACKED  = "tbl_analysis_stacked.parquet"

# ---------------------------------------------------------------------------
# Coordinate reference systems
# ---------------------------------------------------------------------------

DEFAULT_CRS = "EPSG:4326"
"""WGS-84 geographic CRS used throughout the project."""
