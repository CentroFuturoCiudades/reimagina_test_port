"""What the streets around each block are like: bike lane coverage
(uli_mexicali_calculations_notebooks, ``inidcadores_finales_export.ipynb``,
``calculate_cycling_street_proportion``), street lighting, tree and sidewalk coverage
and street connectivity.

Streets are ``right_of_way`` elements (polygons, lot front to lot front; older
baselines, lines), with their make-up as attributes (urban_fabric.md). A street's
length within a block's neighbourhood is ``street_fit.strip_length`` of its polygon
clipped to it (a line's, its length):

- ``bike_lane_coverage``: share of street length with a bike lane band
  (``bands.use`` has ``shared_lanes``, ``bike_lane`` or ``protected_bike_lane``);
  ``protected_bike_lane_coverage`` counts the protected ones alone.
- ``street_lighting_coverage``: share of street length that is lit, each street's
  ``streetlights`` (0-100, share of its length lit) weighted by its length. Streets
  without the value are left out.
- ``street_tree_coverage`` and ``sidewalk_coverage``: the same over each street's
  ``tree_coverage`` (0-100, share of its area under canopy) and ``sidewalks`` (0-100,
  share of its block faces with a sidewalk; not its ``sidewalk`` bands, which every
  street has by default).

The notebook measures the streets inside each polygon; a block has none inside
(they run around it), so a block measures the streets within ``NEIGHBOURHOOD_M`` of
it. All are 0-1, null without streets (with a value) around the block.

- ``major_road_length_500m`` (ULI "Proximity to major roads", Carl's
  ``ext_major_road_length_300m``, here within ``NEIGHBOURHOOD_M``): metres of street
  with ``major_road`` 1 (``ingestion/streets.py``: IMIP's hierarchy, or OpenStreetMap's class
  where the city has none). Null where no street around has the
  attribute.
- ``intersection_density`` (ULI "Street connectivity", over the road network with
  pandana): intersections (nodes joining three or more streets) within
  ``CONNECTIVITY_M`` along the network of the node nearest the block's
  representative point, per km² (GHSCI's walkable neighbourhood of 1 km). Null
  without block geometry.
- ``block_perimeter_m`` (ULI "Block size", ``sp_ext_block_perimeter_m``): the
  length of the block's geometry in metres, holes' outlines included
  (``geometry.length``, as ``average_block_size.ipynb`` of
  uli_mexicali_calculations_notebooks); a block in parts adds them up. Null without
  block geometry.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from reimagina_test_port.ingestion.street_fit import strip_length

if TYPE_CHECKING:
    import pandana as pdna

NEIGHBOURHOOD_M = 500.0
# ``bike_lane``: the app's (osm2streets_native baselines and edits); ``shared_lanes``:
# the pipeline's own.
BIKE_BANDS = ("shared_lanes", "bike_lane", "protected_bike_lane")
LANE_KEYS = ["bike_lane_coverage", "protected_bike_lane_coverage"]
# Coverage -> the street attribute (0-100) it averages.
SHARE_KEYS = {
    "street_lighting_coverage": "streetlights",
    "street_tree_coverage": "tree_coverage",
    "sidewalk_coverage": "sidewalks",
}
COVERAGE_KEYS = [*LANE_KEYS, *SHARE_KEYS]
MAJOR_ROAD_KEY = "major_road_length_500m"
KEYS = [
    *COVERAGE_KEYS,
    MAJOR_ROAD_KEY,
    "intersection_density",
    "block_perimeter_m",
]
CONNECTIVITY_M = 1_000
# shortcut: divides by the 1 km circle, not GHSCI's buffered network area, and does
# not consolidate intersections within 12 m; upgrade if it must match GHSCI's values.
CONNECTIVITY_KM2 = math.pi * (CONNECTIVITY_M / 1_000) ** 2
# shapely releases the GIL in its array functions: the worker's 3 vCPU share the work.
THREADS = 3


def _query(
    tree: shapely.STRtree, areas: np.ndarray, predicate: str, pool: ThreadPoolExecutor
) -> np.ndarray:
    """``tree.query(areas, predicate)``, a third of ``areas`` per thread."""
    parts = np.array_split(np.arange(len(areas)), THREADS)
    found = pool.map(lambda part: tree.query(areas[part], predicate=predicate), parts)
    return np.concatenate(
        [[part[a], s] for part, (a, s) in zip(parts, found, strict=True)], axis=1
    )


def _intersection(a: np.ndarray, b: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    """``shapely.intersection(a, b)``, a third of the pairs per thread."""
    parts = pool.map(
        shapely.intersection, np.array_split(a, THREADS), np.array_split(b, THREADS)
    )
    return np.concatenate(list(parts))


def lane_flags(bands_use: pd.Series) -> pd.DataFrame:
    """``bike_lane`` / ``protected_bike_lane``: whether each street's ``bands.use``
    has a bike lane (any of ``BIKE_BANDS``) / a protected one."""
    bands = bands_use.map(lambda value: value if isinstance(value, list) else [])
    return pd.DataFrame(
        {
            "bike_lane": bands.map(lambda b: any(use in BIKE_BANDS for use in b)),
            "protected_bike_lane": bands.map(lambda b: "protected_bike_lane" in b),
        },
        index=bands_use.index,
    ).astype(bool)


def coverage_by_block(
    blocks: gpd.GeoDataFrame, streets: gpd.GeoDataFrame, crs: str
) -> pd.DataFrame:
    """``COVERAGE_KEYS`` and ``MAJOR_ROAD_KEY`` per block, in order; lengths in ``crs``."""
    shapes = streets.geometry.to_crs(crs).to_numpy()
    # Reprojected polygons may come out slightly invalid.
    shapes = np.where(shapely.is_valid(shapes), shapes, shapely.make_valid(shapes))
    areas = shapely.buffer(blocks.geometry.to_crs(crs).to_numpy(), NEIGHBOURHOOD_M)
    tree = shapely.STRtree(shapes)
    with ThreadPoolExecutor(THREADS) as pool:
        block, street = _query(tree, areas, "intersects", pool)
        # A street wholly within the neighbourhood counts whole; only those crossing
        # its edge are clipped. In Mexicali 82% are within, and clipping them all took
        # 18 s.
        inside = pd.MultiIndex.from_arrays([block, street]).isin(
            pd.MultiIndex.from_arrays(_query(tree, areas, "contains", pool))
        )
        length = strip_length(shapes)[street]
        length[~inside] = strip_length(
            _intersection(shapes[street[~inside]], areas[block[~inside]], pool)
        )

    def per_block(weights: np.ndarray) -> np.ndarray:
        return np.bincount(block, weights, minlength=len(blocks))

    total = per_block(length)
    result = pd.DataFrame(
        {
            key: per_block(length * streets[flag].fillna(False).to_numpy(bool)[street])
            / np.where(total > 0, total, np.nan)
            for key, flag in zip(
                LANE_KEYS, ["bike_lane", "protected_bike_lane"], strict=True
            )
        }
    )
    for key, attribute in SHARE_KEYS.items():
        share = pd.to_numeric(streets[attribute]).to_numpy("float64")[street] / 100
        measured = per_block(np.where(np.isnan(share), 0.0, length))
        result[key] = per_block(
            np.where(np.isnan(share), 0.0, length * share)
        ) / np.where(measured > 0, measured, np.nan)
    # Metres of major road: the streets' ``major_road`` (1 / 0); null where none of
    # the streets around has a value (a baseline from before the attribute).
    major = (
        pd.to_numeric(streets["major_road"]).to_numpy("float64")
        if "major_road" in streets
        else np.full(len(streets), np.nan)
    )[street]
    known = per_block(np.where(np.isnan(major), 0.0, length))
    result[MAJOR_ROAD_KEY] = np.where(
        known > 0,
        per_block(np.where(np.isnan(major), 0.0, length * major)),
        np.nan,
    )
    return result


def intersections(edges: pd.DataFrame) -> pd.Index:
    """Ids of the nodes with three or more distinct neighbours."""
    pairs = pd.concat(
        [
            edges[["from", "to"]].set_axis(["node", "other"], axis=1),
            edges[["to", "from"]].set_axis(["node", "other"], axis=1),
        ]
    ).query("node != other")
    degree = pairs.drop_duplicates().groupby("node").size()
    return degree.index[degree >= 3]


def intersection_density(
    blocks: gpd.GeoDataFrame, network: pdna.Network, edges: pd.DataFrame
) -> np.ndarray:
    """Per block, in order: intersections per km² within ``CONNECTIVITY_M``."""
    # pandana (through the model) only where connectivity runs.
    from reimagina_test_port.indicators.accessibility.model import (
        check_network_coverage,
        resolve_access_crs,
    )

    result = np.full(len(blocks), np.nan)
    present = (blocks.geometry.notna() & ~blocks.geometry.is_empty).to_numpy()
    if not present.any():
        return result
    crs = resolve_access_crs(blocks)
    origins = gpd.GeoDataFrame(
        geometry=blocks.geometry[present].to_crs(crs).representative_point()
    )
    check_network_coverage(network, origins, crs)
    nodes = network.get_node_ids(origins.geometry.x, origins.geometry.y).to_numpy()
    crossings = intersections(edges)
    if not len(crossings):
        result[present] = 0.0
        return result
    network.precompute(CONNECTIVITY_M)
    network.set(pd.Series(crossings), name="intersections")
    count = network.aggregate(
        CONNECTIVITY_M, type="sum", decay="flat", name="intersections"
    ).loc[nodes]
    result[present] = count.to_numpy() / CONNECTIVITY_KM2
    return result


def block_perimeter(blocks: gpd.GeoDataFrame, crs: str) -> np.ndarray:
    """Per block, in order: its ``geometry.length`` in metres (``crs``, metric): the
    outline of every part and of its holes. Null without geometry."""
    geometry = blocks.geometry.to_crs(crs).reset_index(drop=True)
    present = geometry.notna() & ~geometry.is_empty
    length = geometry.length.where(present)
    return length.to_numpy(dtype="float64")
