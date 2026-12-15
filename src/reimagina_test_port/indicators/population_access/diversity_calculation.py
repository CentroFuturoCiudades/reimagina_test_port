"""Diversity of the POIs within walking distance of each lot: the Shannon entropy of
the subcategories of the POIs reached, over its maximum,

    D = -sum(p_i ln p_i) / ln k,

where p_i is the share of the POIs reached that are of subcategory i and k is how
many subcategories the set has, fixed. A lot reaching nothing, or only one
subcategory, scores 0; one reaching as many POIs of each of the k scores 1. A POI
counts once, however many entries it has.

The POIs are counted as GHSCI does, at the nodes of the street network: a node
counts the POIs whose walk from it is within the radius, to one of the POI's entries
as in ``access_calculation``. An entry of a lot takes the counts of the two nodes of
its segment, each weighted by 1 - its share of the way to both, and scores its D; a
lot averages its entries. A block averages its lots weighted by population.

The walk from the lots' entries instead (``reached``) adds up a weight of the POIs
within the radius, such as an establishment's workers (reachable jobs).

Job diversity is the ULI's instead (uli_mexicali_calculations_notebooks,
``inidcadores_finales_export.ipynb``, ``add_economic_sector_diversity``): the same
entropy among the places in the lot, not within walking distance, with k the
categories there (``within_lots``). The notebook counts the DENUE records inside
each block's polygon by SCIAN sector; here each place counts in its lot, where
ingestion placed it, by category, and a block counts its lots' places.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from reimagina_test_port.indicators.population_access.access_calculation import (
    _MIN_WEIGHT,
    StreetNetwork,
    entries,
    lot_entries,
)

# POIs per Dijkstra call; each returns a dense row over every node.
CHUNK = 256


def reachable(
    origins: pd.DataFrame,
    destinations: pd.DataFrame,
    network: StreetNetwork,
    radius: float,
) -> Iterator[pd.DataFrame]:
    """Pairs of ``origin`` and ``destination`` owners whose walk is within
    ``radius``, for ``CHUNK`` destinations at a time: one Dijkstra per destination,
    up to ``radius``, from a node of its own joined to its entries' nodes."""
    owners = np.unique(destinations["owner"])
    source = network.nodes + np.searchsorted(owners, destinations["owner"])
    segment = destinations["segment"].to_numpy()
    seeds = (
        pd.DataFrame(
            {
                "source": np.tile(source, 2),
                "node": np.concatenate([network.start[segment], network.end[segment]]),
                "cost": np.concatenate(
                    [
                        destinations["along_start"] + destinations["offset"],
                        destinations["along_end"] + destinations["offset"],
                    ]
                ),
            }
        )
        .groupby(["source", "node"], as_index=False)["cost"]
        .min()
    )
    size = network.nodes + len(owners)
    graph = coo_matrix(
        (
            np.maximum(
                np.concatenate([network.length, network.length, seeds["cost"]]),
                _MIN_WEIGHT,
            ),
            (
                np.concatenate([network.start, network.end, seeds["source"]]),
                np.concatenate([network.end, network.start, seeds["node"]]),
            ),
        ),
        shape=(size, size),
    ).tocsr()
    # Each origin entry walks to the two nodes of its segment.
    segment = origins["segment"].to_numpy()
    ends = pd.DataFrame(
        {
            "node": np.concatenate([network.start[segment], network.end[segment]]),
            "origin": np.tile(origins["owner"].to_numpy(), 2),
            "cost": np.concatenate(
                [
                    origins["along_start"] + origins["offset"],
                    origins["along_end"] + origins["offset"],
                ]
            ),
        }
    )
    ends = (
        ends[ends["cost"] <= radius]
        .groupby(["node", "origin"], as_index=False)["cost"]
        .min()
    )
    # A POI on the same segment is reached along it, without going to a node.
    same = origins.merge(destinations, on="segment", suffixes=("", "_poi"))
    direct = (
        (same["along_start"] - same["along_start_poi"]).abs()
        + same["offset"]
        + same["offset_poi"]
    )
    same = same.loc[direct <= radius, ["owner", "owner_poi"]].set_axis(
        ["origin", "destination"], axis=1
    )
    for first in range(0, len(owners), CHUNK):
        sources = network.nodes + np.arange(first, min(first + CHUNK, len(owners)))
        walk = dijkstra(graph, directed=True, indices=sources, limit=radius)
        row, node = np.nonzero(np.isfinite(walk[:, : network.nodes]))
        near = pd.DataFrame(
            {
                "destination": owners[first + row],
                "node": node,
                "walk": walk[row, node],
            }
        ).merge(ends, on="node")
        chunk = owners[first : first + CHUNK]
        yield pd.concat(
            [
                near.loc[
                    near["walk"] + near["cost"] <= radius, ["origin", "destination"]
                ],
                same[same["destination"].isin(chunk)],
            ]
        ).drop_duplicates(ignore_index=True)


def reached(
    lots: pd.DataFrame,
    pois: gpd.GeoSeries,
    types: Sequence[str],
    network: StreetNetwork,
    crs: str,
    radius: float,
    origins: pd.DataFrame | None = None,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """POIs reached by each lot within ``radius``: ``(counts, totals, measured)``.
    ``counts`` is lots x subcategories (``types``, in order of first appearance),
    ``totals`` adds up the ``weights`` of the POIs reached (missing weights count
    0; zeros when omitted) and ``measured`` marks the lots with an entry. Rows at
    the same place are walked once. ``origins`` is ``lot_entries`` of ``lots``,
    built here when omitted."""
    if origins is None:
        origins = lot_entries(lots, network, crs)
    measured = np.zeros(len(lots), dtype=bool)
    measured[origins["owner"].unique()] = True
    kind, kinds = pd.factorize(np.asarray(types))
    counts = np.zeros((len(lots), len(kinds)))
    totals = np.zeros(len(lots))
    if len(pois) == 0:
        return counts, totals, measured
    place, places = pd.factorize(pois.to_wkb())
    rows = pd.DataFrame(
        {
            "destination": place,
            "kind": kind,
            "weight": 0.0
            if weights is None
            else pd.to_numeric(pd.Series(weights), errors="coerce")
            .fillna(0.0)
            .to_numpy(),
        }
    )
    # POIs reached by lot and type, added up a chunk of places at a time.
    for pairs in reachable(
        origins,
        entries(gpd.GeoSeries.from_wkb(places, crs=pois.crs).to_crs(crs), network),
        network,
        radius,
    ):
        found = pairs.merge(rows, on="destination")
        origin = found["origin"].to_numpy()
        counts += np.bincount(
            origin * len(kinds) + found["kind"].to_numpy(),
            minlength=counts.size,
        ).reshape(counts.shape)
        totals += np.bincount(origin, found["weight"], minlength=len(lots))
    return counts, totals, measured


def node_entries(network: StreetNetwork) -> pd.DataFrame:
    """``entries`` of the nodes with a segment, each on itself: ``owner`` is the
    node's position."""
    count = len(network.start)
    return pd.DataFrame(
        {
            "owner": np.concatenate([network.start, network.end]),
            "segment": np.tile(np.arange(count), 2),
            "along_start": np.concatenate([np.zeros(count), network.length]),
            "along_end": np.concatenate([network.length, np.zeros(count)]),
            "offset": 0.0,
        }
    ).drop_duplicates("owner", ignore_index=True)


def entropy(counts: np.ndarray, measured: np.ndarray, k: int) -> np.ndarray:
    """D per row of counts by subcategory; NaN where not measured."""
    values = np.where(measured, 0.0, np.nan)
    if counts.shape[1] < 2:
        return values
    total = counts.sum(axis=1)
    hit = total > 0
    share = counts[hit] / total[hit, None]
    # As sum(p ln 1/p), 0 where p = 0: a negated sum of zeros would give -0.0.
    surprise = np.log(np.divide(1, share, where=share > 0, out=np.ones_like(share)))
    values[hit] = (share * surprise).sum(axis=1) / np.log(k)
    return values


def poi_diversity(
    lots: gpd.GeoDataFrame,
    pois: gpd.GeoSeries,
    types: Sequence[str],
    network: StreetNetwork,
    crs: str,
    radius: float,
    k: int,
    origins: pd.DataFrame | None = None,
) -> np.ndarray:
    """D per lot, in order; NaN without geometry. ``pois`` has one row per POI,
    ``types`` its subcategory, ``radius`` is in metres and ``k`` is how many
    subcategories the set has. Rows at the same place are walked once.
    ``origins`` is ``lot_entries`` of ``lots``, built here when omitted."""
    if origins is None:
        origins = lot_entries(lots, network, crs)
    if len(pd.unique(np.asarray(types))) < 2:
        # Nothing to walk to: every measured lot scores 0.
        pois, types = pois.iloc[:0], []
    counts, _, _ = reached(
        pd.DataFrame(index=range(network.nodes)),
        pois,
        types,
        network,
        crs,
        radius,
        node_entries(network),
    )
    segment = origins["segment"].to_numpy()
    along = origins[["along_start", "along_end"]].to_numpy()
    length = along.sum(axis=1)
    # The start node's weight; half each on a segment without length.
    start = np.divide(
        along[:, 1], length, where=length > 0, out=np.full(len(length), 0.5)
    )[:, None]
    blend = (
        start * counts[network.start[segment]]
        + (1 - start) * counts[network.end[segment]]
    )
    by_entry = pd.Series(entropy(blend, np.ones(len(blend), dtype=bool), k))
    by_lot = by_entry.groupby(origins["owner"].to_numpy()).mean()
    return by_lot.reindex(range(len(lots))).to_numpy()


def diversity(
    lots: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame, values: np.ndarray
) -> dict[str, np.ndarray]:
    """By lot and by block, in order. ``values`` is ``poi_diversity`` of ``lots``.
    A block averages its lots weighted by population, over lots with a value;
    blocks without residents stay null."""
    population = pd.to_numeric(lots["population"]).astype("float64")
    by_lot = pd.Series(values, index=lots.index)
    weighted = (by_lot * population).groupby(lots["parent_id"]).sum()
    weights = population.where(by_lot.notna()).groupby(lots["parent_id"]).sum()
    by_block = (weighted / weights).reindex(blocks["id"])
    return {"lots": by_lot.to_numpy(), "blocks": by_block.to_numpy()}


def evenness(owners: pd.Series, categories: pd.Series) -> pd.Series:
    """D with k the categories present, by owner, over the owners with a place;
    places without owner or category do not count."""
    counts = (
        pd.DataFrame({"owner": owners.to_numpy(), "category": categories.to_numpy()})
        .dropna()
        .groupby(["owner", "category"])
        .size()
    )
    share = counts / counts.groupby(level="owner").transform("sum")
    entropy = -(share * np.log(share)).groupby(level="owner").sum()
    present = counts.groupby(level="owner").size()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (entropy / np.log(present)).where(present > 1, 0.0)


def within_lots(
    lots: pd.DataFrame,
    blocks: pd.DataFrame,
    parents: pd.Series,
    categories: pd.Series,
) -> dict[str, np.ndarray]:
    """By lot and by block, in order: ``evenness`` of the places of the lot, and of
    the block's lots. ``parents`` is each place's lot id and ``categories`` its
    category. A lot or block without places scores 0; a block without lots is
    null."""
    lot_ids = lots["id"].astype("string")
    block_ids = blocks["id"].astype("string")
    parents = pd.Series(parents.to_numpy(), dtype="string")
    block_of = pd.Series(lots["parent_id"].astype("string").to_numpy(), index=lot_ids)
    by_lot = evenness(parents, categories).reindex(lot_ids).fillna(0.0)
    by_block = (
        evenness(parents.map(block_of), categories).reindex(block_ids).fillna(0.0)
    )
    with_lots = block_ids.isin(block_of.dropna()).to_numpy()
    return {
        "lots": by_lot.to_numpy(),
        "blocks": by_block.where(with_lots).to_numpy(),
    }
