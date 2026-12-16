"""The ULI's walkability per block, in the absolute form Carl Higgs proposes
(condesa_mexicali_liveability, docs/notes/uli_0_100_scale_and_weights_en.md):
the mean of three components, each capped at 1.

- ``daily_living_300m``: how many of a fresh food store, a convenience store and
  a public transport stop are within 300 m (0-3), from population access's
  ``distance_m_<type>`` per lot (a lot without a distance has none within reach);
  a block averages its lots weighted by population. Its component is it over 3.
- ``nh_population_density`` (persons/km²): GHSCI's neighbourhood population
  density, the mean density of the 100 m cells that hold a road network node
  within ``NEIGHBOURHOOD_M`` of the node nearest the block's representative
  point. A cell's population is that of the lots whose representative point it
  holds (built form's ``population``). Its component is it over
  ``POPULATION_TARGET``.
- ``nh_intersection_density`` (per km²): likewise, with the intersections
  (nodes joining three or more streets, not consolidated within 12 m as GHSCI
  does). Its component is it over ``INTERSECTION_TARGET``.
- ``walkability`` (0-1): the mean of the three components. Null where one is.

The two density targets are the Lancet Global Health 2022 walking thresholds
Carl's note cites (still to be verified there). The ULI's published walkability
is instead the percentile rank of the sum of the components' z-scores within the
city, attenuated by daytime thermal comfort (UTCI, 30-50 °C) by up to half; the
note keeps the attenuation, which needs a UTCI the scenarios do not have, so it
is left out here.

The cell mean is taken with pandana over nodes: a node carries its cell's density
over the nodes in its cell and 1 over the same count, and a block divides the
first sum by the second within reach. A cell all of whose nodes are reached
counts once, as GHSCI's; one partly reached counts by the share of its nodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import pandana as pdna

DAILY_LIVING_TYPES = ("fresh_food", "convenience_store", "transit_stop")
DAILY_LIVING_M = 300
NEIGHBOURHOOD_M = 1_000
CELL_M = 100.0
CELL_KM2 = (CELL_M / 1_000) ** 2
POPULATION_TARGET = 5_700.0
INTERSECTION_TARGET = 100.0
DAILY_LIVING_KEY = "daily_living_300m"
POPULATION_KEY = "nh_population_density"
INTERSECTION_KEY = "nh_intersection_density"
WALKABILITY_KEY = "walkability"
KEYS = [DAILY_LIVING_KEY, POPULATION_KEY, INTERSECTION_KEY, WALKABILITY_KEY]


def daily_living(
    lots: gpd.GeoDataFrame, distances: pd.DataFrame, block_ids: pd.Series
) -> np.ndarray:
    """Per block, in order of ``block_ids``: its lots' daily living score (0-3)
    averaged by population. ``distances`` is aligned with ``lots``. Null without
    residents."""
    reached = sum(
        (
            pd.to_numeric(distances[f"distance_m_{kind}"]).to_numpy(dtype="float64")
            <= DAILY_LIVING_M
        ).astype("float64")
        for kind in DAILY_LIVING_TYPES
    )
    population = pd.to_numeric(lots["population"]).fillna(0.0).to_numpy("float64")
    sums = (
        pd.DataFrame({"weighted": population * reached, "population": population})
        .groupby(lots["parent_id"].to_numpy())
        .sum()
        .reindex(block_ids.to_numpy())
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            sums["population"] > 0, sums["weighted"] / sums["population"], np.nan
        )


def cells(x: np.ndarray, y: np.ndarray) -> pd.MultiIndex:
    """The ``CELL_M`` grid cell of each point."""
    return pd.MultiIndex.from_arrays(
        [np.floor(x / CELL_M).astype("int64"), np.floor(y / CELL_M).astype("int64")]
    )


def node_cell_values(
    network: pdna.Network,
    lots: gpd.GeoDataFrame,
    crossings: Sequence[int],
) -> pd.DataFrame:
    """Per network node: its cell's population and intersection densities (per
    km²) over the nodes in its cell, and 1 over that count."""
    nodes = network.nodes_df
    node_cell = cells(nodes["x"].to_numpy(), nodes["y"].to_numpy())
    per_cell = pd.Series(1, index=node_cell).groupby(level=[0, 1]).size()
    count = per_cell.reindex(node_cell).to_numpy("float64")
    keep = (lots.geometry.notna() & ~lots.geometry.is_empty).to_numpy()
    points = lots.geometry[keep].representative_point()
    population = (
        pd.Series(
            pd.to_numeric(lots["population"][keep]).fillna(0.0).to_numpy("float64"),
            index=cells(points.x.to_numpy(), points.y.to_numpy()),
        )
        .groupby(level=[0, 1])
        .sum()
    )
    is_crossing = nodes.index.isin(pd.Index(crossings))
    junctions = (
        pd.Series(is_crossing.astype("float64"), index=node_cell)
        .groupby(level=[0, 1])
        .sum()
    )
    density = pd.DataFrame(
        {
            "population": population.reindex(node_cell).fillna(0.0).to_numpy(),
            "intersections": junctions.reindex(node_cell).to_numpy(),
        },
        index=nodes.index,
    ).div(CELL_KM2)
    return density.div(count, axis=0).assign(cells=1.0 / count)


def neighbourhood_densities(
    network: pdna.Network,
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    crossings: Sequence[int],
) -> dict[str, np.ndarray]:
    """``POPULATION_KEY`` and ``INTERSECTION_KEY`` per block, in order; all
    geometries in the network's CRS. Null without block geometry."""
    result = {
        key: np.full(len(blocks), np.nan) for key in (POPULATION_KEY, INTERSECTION_KEY)
    }
    keep = (blocks.geometry.notna() & ~blocks.geometry.is_empty).to_numpy()
    if not keep.any():
        return result
    values = node_cell_values(network, lots, crossings)
    network.precompute(NEIGHBOURHOOD_M)
    sums = {}
    for column in values:
        network.set(values.index.to_series(), variable=values[column], name=column)
        sums[column] = network.aggregate(
            NEIGHBOURHOOD_M, type="sum", decay="flat", name=column
        )
    origins = blocks.geometry[keep].representative_point()
    nodes = network.get_node_ids(origins.x, origins.y).to_numpy()
    reached = pd.DataFrame(sums).loc[nodes]
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, column in (
            (POPULATION_KEY, "population"),
            (INTERSECTION_KEY, "intersections"),
        ):
            result[key][keep] = np.where(
                reached["cells"] > 0, reached[column] / reached["cells"], np.nan
            )
    return result


def walkability(
    daily: np.ndarray, population: np.ndarray, intersections: np.ndarray
) -> np.ndarray:
    """The mean of the three components, each over its target and capped at 1."""
    parts = np.vstack(
        [
            daily / len(DAILY_LIVING_TYPES),
            population / POPULATION_TARGET,
            intersections / INTERSECTION_TARGET,
        ]
    )
    return np.minimum(parts, 1.0).mean(axis=0)
