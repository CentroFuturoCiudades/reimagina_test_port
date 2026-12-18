"""A scenario's road network, built from its streets (``right_of_way`` elements).

Each street carries ``network``: its edges of the city's street network and its nodes'
coordinates (``ingestion.streets.network_attribute``). A scenario's network is:

- the ``network`` edges of every present street whose axis is the baseline's, exact as
  the baseline's H5 holds them;
- plus the axes of the streets a fork added or moved (an ``axis`` value of its own),
  sewn to that network by geometry: an end within ``SNAP_M`` of a node is that node,
  else it hangs on the nearest edge within ``SPLIT_M`` (the edge is split there), and
  the lines are noded where they cross. It is ``ingestion.network.merge_streets``
  with nothing cut, so a street drawn in the app joins the network as a street of a
  city loaded from OpenStreetMap does.

A street without ``network`` and without an axis (an older baseline) has no edges. The
street's polygon is never used: only its axis.
"""

import json
import logging
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import shapely.ops
from pyproj import Transformer

from reimagina_test_port.ingestion import network as sewing
from reimagina_test_port.ingestion.cities import NetworkParams

logger = logging.getLogger(__name__)

# A street drawn in the app ends exactly on another's end or edge when the editor
# snaps it, so the tolerance is small: a bigger one would join streets that only pass
# near each other. The city's own are the ingestion's (15 m, 60 m).
SNAP_M = 2.0
SPLIT_M = 5.0
PARAMS = NetworkParams(snap_m=SNAP_M, split_max_m=SPLIT_M, connector_max_m=SPLIT_M)


def metric_crs(lon: np.ndarray, lat: np.ndarray) -> str:
    """ACCESS_CRS if set (as the accessibility model), else the UTM zone of the
    network."""
    if crs := os.getenv("ACCESS_CRS"):
        return crs
    points = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326)
    return points.estimate_utm_crs().to_string()


def build(
    streets: list[tuple[str, str | None, str | None, bool | None]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """``streets``: ``source.read_street_network``'s rows, ``(element_id, network JSON,
    axis JSON, whether the axis is the fork's own)``. Returns ``(nodes, edges, report)``, in the tables ``reimagina_road_network`` returns:
    nodes ``id, x, y``; edges ``from, to, distance, two_way``. ``report`` counts the
    streets whose edges are kept (``stored``), sewn (``sewn``), without edges
    (``empty``) and the pieces sewn."""
    stored_edges, stored_nodes, sewn = [], {}, []
    report = {"stored": 0, "sewn": 0, "empty": 0}
    for _, network, axis, own_axis in streets:
        if own_axis or network is None:
            if axis is None:
                report["empty"] += 1
                continue
            sewn.append(shapely.geometry.shape(json.loads(axis)))
            report["sewn"] += 1
            continue
        value = json.loads(network)
        stored_edges += value["edges"]
        stored_nodes.update({int(i): (lon, lat) for i, lon, lat in value["nodes"]})
        report["stored"] += 1
    if not stored_nodes and not sewn:
        node_table, edge_table = _tables(
            pd.DataFrame({"x": [], "y": []}, index=pd.Index([], name="id")),
            pd.DataFrame(),
        )
        return node_table, edge_table, report | {"pieces": 0}
    ids = np.array(list(stored_nodes), dtype="int64")
    lonlat = np.array([stored_nodes[i] for i in ids]).reshape(-1, 2)
    crs = metric_crs(
        lonlat[:, 0] if len(ids) else np.array([s.centroid.x for s in sewn]),
        lonlat[:, 1] if len(ids) else np.array([s.centroid.y for s in sewn]),
    )
    to_metric = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = to_metric.transform(lonlat[:, 0], lonlat[:, 1]) if len(ids) else ([], [])
    nodes = pd.DataFrame({"x": x, "y": y}, index=pd.Index(ids, name="id"))
    edges = (
        pd.DataFrame(stored_edges, columns=["from", "to", "length"])
        .astype({"from": "int64", "to": "int64", "length": "float64"})
        .sort_values("length")
        .assign(
            _a=lambda f: np.minimum(f["from"], f["to"]),
            _b=lambda f: np.maximum(f["from"], f["to"]),
        )
        .drop_duplicates(["_a", "_b"])
        .drop(columns=["_a", "_b"])
        .reset_index(drop=True)
    )
    pieces = 0
    if sewn:
        lines = gpd.GeoSeries(
            [shapely.ops.transform(to_metric.transform, g) for g in sewn], crs=crs
        )
        before = len(edges)
        nodes, edges, merged = sewing.merge_streets(
            nodes, edges, lines, PARAMS, zone=shapely.Polygon()
        )
        pieces = merged["new_pieces"]
        logger.info(
            "Road network: %d streets sewn (%d pieces, %d edges added): %s",
            len(sewn),
            pieces,
            len(edges) - before,
            merged,
        )
    node_table, edge_table = _tables(nodes, edges)
    return node_table, edge_table, report | {"pieces": pieces}


def _tables(
    nodes: pd.DataFrame, edges: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tables ``reimagina_road_network`` returns."""
    node_table = pd.DataFrame(
        {
            "id": nodes.index.astype("int64"),
            "x": nodes["x"].astype("float64").to_numpy(),
            "y": nodes["y"].astype("float64").to_numpy(),
        }
    )
    edge_table = pd.DataFrame(
        {
            "from": edges["from"].astype("int64").to_numpy() if len(edges) else [],
            "to": edges["to"].astype("int64").to_numpy() if len(edges) else [],
            "distance": edges["length"].astype("float64").to_numpy()
            if len(edges)
            else [],
            "two_way": True,
        }
    )
    return node_table, edge_table
