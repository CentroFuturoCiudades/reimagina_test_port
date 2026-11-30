"""Diagnostic indicators of a city's blocks, from an external per-block layer.

Two sources, each with its own columns (``SOURCES``): ``final_indicators.gpkg`` and
the ULI results (``mexicali_uli_ghsci_results.gpkg``), both with a ``manzanas``
layer of the same blocks. Their blocks are matched to the baseline's by geometry: each baseline block takes the
source block that covers most of it, when that covers at least ``min_coverage`` of
its area. Intensive values (ratios, distances, percentages) are copied as they are;
extensive ones (people, areas) are split between the baseline blocks that share a
source block, in proportion to the area each covers, so their sum is kept.

Diagnostic indicators describe the territory as it is: they are written on the
baseline only (``indicator_catalog.scope = 'diagnostic'``) and forks read them from
there.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

JOB_CODE = "diagnostic"
ELEMENT_TYPE = "block"
# Metric CRS of the source layer (Mexico ITRF2008 / UTM 11N), used for the areas.
METRIC_CRS = 6366


@dataclass(frozen=True)
class Indicator:
    column: str
    key: str
    name: str
    unit: str | None
    extensive: bool = False
    # Added to the source value: a score centred on 0 is stored centred on 100,
    # as the platform's composites (and the map paints values <= 0 as missing).
    offset: float = 0.0


# Source column -> indicator_catalog row. The duplicated areas (m2, km2) of the
# source are left out: the hectares are enough.
INDICATORS = (
    Indicator("ndvi", "diag_ndvi", "NDVI (vegetacion)", None),
    Indicator("tree_canopy_pct", "diag_tree_canopy_pct", "Cobertura arborea", "%"),
    Indicator(
        "avg_walk_dist_park_m",
        "diag_avg_walk_dist_park_m",
        "Distancia caminando a parque",
        "m",
    ),
    Indicator(
        "park_access_300m_pct",
        "diag_park_access_300m_pct",
        "Acceso a parque a 300 m",
        "%",
    ),
    Indicator(
        "major_road_length_300m",
        "diag_major_road_length_300m",
        "Vialidades primarias a 300 m",
        "m",
    ),
    Indicator(
        "pop_affected_flood",
        "diag_pop_affected_flood",
        "Poblacion en zona inundable",
        None,
        extensive=True,
    ),
    Indicator(
        "flood_area_m2", "diag_flood_area_m2", "Area inundable", "m2", extensive=True
    ),
    Indicator(
        "block_perimeter_m", "diag_block_perimeter_m", "Perimetro de manzana", "m"
    ),
    Indicator(
        "residential_area_ha",
        "diag_residential_area_ha",
        "Area residencial",
        "ha",
        extensive=True,
    ),
    Indicator(
        "commercial_area_ha",
        "diag_commercial_area_ha",
        "Area comercial",
        "ha",
        extensive=True,
    ),
    Indicator(
        "land_use_entropy", "diag_land_use_entropy", "Mezcla de usos de suelo", None
    ),
    Indicator(
        "economic_sector_diversity",
        "diag_economic_sector_diversity",
        "Diversidad de sectores economicos",
        None,
    ),
    Indicator(
        "protected_cycling_street_pct",
        "diag_protected_cycling_street_pct",
        "Calles con ciclovia protegida",
        "%",
    ),
)

# Columns of the ULI results (GHSCI) not in final_indicators. Tree canopy and flood
# are there too (ext_*), but final_indicators' are the ones loaded.
ULI_INDICATORS = (
    # Urban heat vulnerability components, 0-100: exposure and sensitivity worsen
    # with the value, adaptive capability improves.
    Indicator(
        "urban_heat_exposure_index", "diag_heat_exposure", "Exposicion al calor", None
    ),
    Indicator(
        "urban_heat_sensitivity_index",
        "diag_heat_sensitivity",
        "Sensibilidad al calor",
        None,
    ),
    Indicator(
        "urban_heat_adaptive_capability_index",
        "diag_heat_adaptive_capability",
        "Capacidad adaptativa al calor",
        None,
    ),
    # The ULI's vegetation score (from NDVI), stored centred on 100: the study
    # region's mean, as the platform's composites.
    Indicator(
        "index_uli__vegetation",
        "diag_uli_vegetation",
        "Vegetacion (puntaje ULI)",
        None,
        offset=100.0,
    ),
    Indicator(
        "avg_walk_dist_blue_space",
        "diag_avg_walk_dist_blue_space_m",
        "Distancia caminando a cuerpos de agua",
        "m",
    ),
)

SOURCES = {"final_indicators": INDICATORS, "uli": ULI_INDICATORS}
ALL_INDICATORS = INDICATORS + ULI_INDICATORS


def read_source(
    path: str, layer: str = "manzanas", indicators: tuple[Indicator, ...] = INDICATORS
) -> gpd.GeoDataFrame:
    """The source blocks with the columns of ``indicators``, in ``METRIC_CRS``."""
    source = gpd.read_file(path, layer=layer)
    if missing := sorted({i.column for i in indicators} - set(source.columns)):
        msg = f"{path}:{layer} lacks the columns {missing}"
        raise ValueError(msg)
    source = source[[i.column for i in indicators] + ["geometry"]]
    return source.to_crs(METRIC_CRS).reset_index(drop=True)


def match(
    blocks: gpd.GeoDataFrame, source: gpd.GeoDataFrame, min_coverage: float = 0.5
) -> pd.DataFrame:
    """The source block of each baseline block it covers enough.

    ``blocks`` has ``id`` and a geometry, ``source`` a geometry (both in any CRS;
    areas are taken in ``METRIC_CRS``). Returns one row per matched baseline block:
    ``id``, ``source_index`` (position in ``source``), ``area`` (of their
    intersection, m2), ``coverage`` (of the baseline block), ``iou`` and ``share``
    (of the source block's matched area that falls on this baseline block).
    """
    blocks = blocks.to_crs(METRIC_CRS)
    source = source.to_crs(METRIC_CRS)
    left, right = source.sindex.query(blocks.geometry, predicate="intersects")
    a = blocks.geometry.to_numpy()[left]
    b = source.geometry.to_numpy()[right]
    pairs = pd.DataFrame(
        {
            "id": blocks["id"].to_numpy()[left],
            "source_index": right,
            "area": shapely.area(shapely.intersection(a, b)),
            "block_area": shapely.area(a),
            "source_area": shapely.area(b),
        }
    )
    best = (
        pairs.sort_values("area", ascending=False, kind="stable")
        .drop_duplicates("id")
        .copy()
    )
    best["coverage"] = best["area"] / best["block_area"]
    best["iou"] = best["area"] / (
        best["block_area"] + best["source_area"] - best["area"]
    )
    best = best[best["coverage"] >= min_coverage]
    best["share"] = best["area"] / best.groupby("source_index")["area"].transform("sum")
    return best[["id", "source_index", "area", "coverage", "iou", "share"]].reset_index(
        drop=True
    )


def values(
    matched: pd.DataFrame,
    source: pd.DataFrame,
    indicators: tuple[Indicator, ...] = INDICATORS,
) -> pd.DataFrame:
    """Long table ``id``, ``key``, ``value`` of the matched blocks (no NaN)."""
    rows = []
    for indicator in indicators:
        value = (
            source[indicator.column].to_numpy(dtype=float)[matched["source_index"]]
            + indicator.offset
        )
        if indicator.extensive:
            value = value * matched["share"].to_numpy()
        rows.append(
            pd.DataFrame({"id": matched["id"], "key": indicator.key, "value": value})
        )
    out = pd.concat(rows, ignore_index=True)
    return out[np.isfinite(out["value"])].reset_index(drop=True)
