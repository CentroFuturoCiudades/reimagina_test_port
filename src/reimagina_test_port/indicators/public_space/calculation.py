"""Large public green space (LPUGS) land-area shares per block, the ULI sheet's
sub-variables the ULI itself does not compute (subvariables_20261208.xlsx, rows 19,
21 and 22):

- ``land_share_near_lpugs`` (row 19, "% of total land area within 500 m pedestrian
  network distance of LPUGS"): of the block's lot area, the share in lots whose walk
  to an LPUGS (``distance_m_lpugs``, population access's) is within
  ``LPUGS_M``. A lot without a distance counts as beyond reach, as population access
  counts its residents.
- ``green_land_share`` (row 21, "% of total land area that is annual average NDVI
  >= 0.2"): of the land within ``LPUGS_M`` over the road network of the block, the
  share in green public spaces: a ``public_space`` POI with at least
  ``GREEN_CANOPY_MIN`` canopy (``tree_coverage``), the cut that best reproduces mean
  NDVI >= 0.2 over IMIP's 538 public spaces (analysis/ndvi_vs_canopy.py, 2025). NDVI
  covers any land; here only public spaces count.
- ``lpugs_land_share`` (row 22, "% of total land area that is LPUGS"): likewise,
  the share in LPUGS (poi_catalog ``lpugs``: a park of more than 1.5 ha with at
  least 15% canopy).

The land is the lots' area. Rows 21 and 22 add up areas at road network nodes, as
``streets.intersection_density`` counts intersections: each lot's area and each
public space's ``area_m2`` sit at the node nearest its representative point, and a
block adds up the nodes within ``LPUGS_M`` of the node nearest its own, divided by
the lots' area there (capped at 1: a space's node may differ from its lot's).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import pandana as pdna

LPUGS_M = 500
GREEN_CANOPY_MIN = 15.0
PUBLIC_SPACE_TYPE = "public_space"
LPUGS_TYPE = "lpugs"
NEAR_KEY = "land_share_near_lpugs"
GREEN_KEY = "green_land_share"
LPUGS_KEY = "lpugs_land_share"
KEYS = [NEAR_KEY, GREEN_KEY, LPUGS_KEY]


def present(geometry: gpd.GeoSeries) -> np.ndarray:
    """Rows with a non-empty geometry."""
    return (geometry.notna() & ~geometry.is_empty).to_numpy()


def land_near_lpugs(
    lots: gpd.GeoDataFrame,
    area: pd.Series,
    distance: pd.Series,
    block_ids: pd.Series,
) -> np.ndarray:
    """Per block, in order of ``block_ids``: share of its lots' ``area`` in lots
    within ``LPUGS_M`` (``distance``, aligned with ``lots``). Null without lot
    area."""
    near = area.where(distance.to_numpy() <= LPUGS_M, 0.0)
    sums = (
        pd.DataFrame({"area": area, "near": near})
        .groupby(lots["parent_id"].to_numpy())
        .sum(min_count=1)
        .reindex(block_ids.to_numpy())
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sums["area"] > 0, sums["near"] / sums["area"], np.nan)


def public_space_areas(pois: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One row per public space: geometry, ``green`` and ``lpugs`` areas (m²). A
    space without ``area_m2`` counts none."""
    spaces = pois[pois["poi_type"] == PUBLIC_SPACE_TYPE].drop_duplicates("id")
    lpugs = pois.loc[pois["poi_type"] == LPUGS_TYPE, "id"]
    missing = pd.Series(np.nan, index=spaces.index)
    area = pd.to_numeric(spaces.get("area_m2", missing)).fillna(0.0)
    canopy = pd.to_numeric(spaces.get("tree_coverage", missing))
    return gpd.GeoDataFrame(
        {
            "green": area.where(canopy >= GREEN_CANOPY_MIN, 0.0),
            "lpugs": area.where(spaces["id"].isin(lpugs), 0.0),
        },
        geometry=spaces.geometry,
    )


def node_sums(
    network: pdna.Network, points: gpd.GeoSeries, values: pd.DataFrame
) -> pd.DataFrame:
    """``values`` added up at the node nearest each of ``points``."""
    keep = present(points)
    if not keep.any():
        return values.iloc[:0]
    points = points[keep]
    nodes = network.get_node_ids(points.x, points.y).to_numpy()
    return values[keep].groupby(nodes).sum()


def land_shares(
    lots: gpd.GeoDataFrame,
    area: pd.Series,
    blocks: gpd.GeoDataFrame,
    spaces: gpd.GeoDataFrame,
    network: pdna.Network,
) -> dict[str, np.ndarray]:
    """``GREEN_KEY`` and ``LPUGS_KEY`` per block, in order; all geometries in the
    network's CRS. Null without block geometry or lot area within reach."""
    result = {key: np.full(len(blocks), np.nan) for key in (GREEN_KEY, LPUGS_KEY)}
    keep = present(blocks.geometry)
    if not keep.any():
        return result
    land = node_sums(
        network,
        lots.geometry.representative_point(),
        pd.DataFrame({"land": area.to_numpy()}, index=lots.index),
    )
    parks = node_sums(
        network,
        spaces.geometry.representative_point(),
        pd.DataFrame(spaces[["green", "lpugs"]]),
    )
    at_nodes = land.join(parks, how="outer").fillna(0.0)
    if at_nodes.empty:
        return result
    network.precompute(LPUGS_M)
    for column in at_nodes:
        network.set(at_nodes.index.to_series(), variable=at_nodes[column], name=column)
    sums = pd.DataFrame(
        {
            column: network.aggregate(LPUGS_M, type="sum", decay="flat", name=column)
            for column in at_nodes
        }
    )
    origins = blocks.geometry[keep].representative_point()
    reached = sums.loc[network.get_node_ids(origins.x, origins.y).to_numpy()]
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, column in ((GREEN_KEY, "green"), (LPUGS_KEY, "lpugs")):
            share = np.where(
                reached["land"] > 0,
                np.minimum(reached[column] / reached["land"], 1.0),
                np.nan,
            )
            result[key][keep] = share
    return result
