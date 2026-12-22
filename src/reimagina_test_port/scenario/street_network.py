"""A scenario's road network, built from its streets (``right_of_way`` elements).

Each street carries ``network``: its edges of the city's street network and its nodes'
coordinates (``ingestion.streets.network_attribute``). A scenario's network is:

- the ``network`` edges of every present street whose axis is the baseline's, exact as
  the baseline's H5 holds them;
- plus the axes of the streets a fork added or moved (an ``axis`` value of its own,
  more than ``AXIS_MOVED_M`` from the baseline's),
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
# An access joins the streets within this radius, one on each side of it.
GATE_RADIUS_M = 50.0
# The two streets an access joins are at least this far apart.
GATE_MIN_SEPARATION_M = 10.0
# A street that stops at the wall is preferred to a nearer one inside, if it is within
# this distance more than the nearest.
GATE_DEAD_END_M = 15.0
# A fork's own axis this close to its baseline's (Hausdorff) is the same street: its
# stored edges are kept.
AXIS_MOVED_M = 0.5
PARAMS = NetworkParams(snap_m=SNAP_M, split_max_m=SPLIT_M, connector_max_m=SPLIT_M)


def metric_crs(lon: np.ndarray, lat: np.ndarray) -> str:
    """ACCESS_CRS if set (as the accessibility model), else the UTM zone of the
    network."""
    if crs := os.getenv("ACCESS_CRS"):
        return crs
    points = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326)
    return points.estimate_utm_crs().to_string()


def moved(axis: str, baseline_axis: str | None) -> bool:
    """Whether a fork's own axis (GeoJSON, EPSG:4326) is more than ``AXIS_MOVED_M``
    from its baseline's anywhere (Hausdorff distance): an axis the app sent back
    rounded, or with a vertex added on the line, is the same street."""
    if baseline_axis is None:
        return True
    a = shapely.geometry.shape(json.loads(axis))
    b = shapely.geometry.shape(json.loads(baseline_axis))
    # Metres about the axis, as an equirectangular projection: exact enough within
    # a street's length for a tolerance of centimetres.
    lon0, lat0 = a.coords[0]
    kx = 111_320.0 * np.cos(np.radians(lat0))
    ky = 110_540.0

    def metric(g):
        return shapely.transform(g, lambda c: (c - (lon0, lat0)) * (kx, ky))

    return shapely.hausdorff_distance(metric(a), metric(b)) > AXIS_MOVED_M


def build(
    streets: list[tuple[str, str | None, str | None, bool | None, str | None]],
    gates: list[tuple[str, float, float, str | None]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """``streets``: ``source.read_street_network``'s rows, ``(element_id, network JSON,
    axis JSON, whether the axis is the fork's own, the baseline's axis JSON)``.
    Returns ``(nodes, edges, report)``, in the tables ``reimagina_road_network``
    returns: nodes ``id, x, y``; edges ``from, to, distance, two_way``. ``report``
    counts the streets whose edges are kept (``stored``; ``unmoved`` of them with an
    axis of the fork's own within ``AXIS_MOVED_M`` of the baseline's), sewn
    (``sewn``), without edges (``empty``) and the pieces sewn. ``gates``: the
    accesses the fork added or moved, ``(id, lon, lat, outline)``, the outline being
    its fraccionamiento's (GeoJSON); each joins a street inside it and one outside
    (``gates``, ``gates_unmatched`` in the report). Without an outline, it joins
    nothing."""
    stored_edges, stored_nodes, sewn = [], {}, []
    report = {"stored": 0, "unmoved": 0, "sewn": 0, "empty": 0}
    for _, network, axis, own_axis, baseline_axis in streets:
        if own_axis and network is not None and not moved(axis, baseline_axis):
            report["unmoved"] += 1
            own_axis = False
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
    metric_lines = [shapely.ops.transform(to_metric.transform, g) for g in sewn]
    if gates and len(ids):
        connectors = _gate_connectors(nodes, edges, gates, to_metric)
        metric_lines += connectors
        report["gates"] = len(connectors)
        report["gates_unmatched"] = len(gates) - len(connectors)
    if metric_lines:
        lines = gpd.GeoSeries(metric_lines, crs=crs)
        before = len(edges)
        nodes, edges, merged = sewing.merge_streets(
            nodes, edges, lines, PARAMS, zone=shapely.Polygon()
        )
        pieces = merged["new_pieces"]
        logger.info(
            "Road network: %d streets sewn (%d pieces, %d edges added): %s",
            len(metric_lines),
            pieces,
            len(edges) - before,
            merged,
        )
    node_table, edge_table = _tables(nodes, edges)
    return node_table, edge_table, report | {"pieces": pieces}


def _gate_connectors(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    gates: list[tuple[str, float, float, str | None]],
    to_metric: Transformer,
) -> list[shapely.geometry.LineString]:
    """For each access, a line ``street A -> gate -> street B`` in metric coordinates:
    A inside the outline of the gate's fraccionamiento, B outside it, each the nearest
    within ``GATE_RADIUS_M``, except that a dead end inside (a street that stops at
    the wall) within ``GATE_DEAD_END_M`` of the nearest one is preferred. Sewn like a
    drawn street, it joins both through the gate. A gate without an outline, or with
    no street within reach on either side, joins nothing."""
    xy = nodes[["x", "y"]]
    start = xy.loc[edges["from"]].to_numpy()
    end = xy.loc[edges["to"]].to_numpy()
    segments = shapely.linestrings(np.stack([start, end], axis=1))
    degree = pd.concat([edges["from"], edges["to"]]).value_counts()
    dead_end = (
        degree.reindex(edges["from"]).to_numpy() == 1,
        degree.reindex(edges["to"]).to_numpy() == 1,
    )
    midpoints = shapely.line_interpolate_point(segments, 0.5, normalized=True)
    tree = shapely.STRtree(segments)
    connectors = []
    for _, lon, lat, outline in gates:
        if outline is None:
            continue
        inside = shapely.ops.transform(
            to_metric.transform, shapely.geometry.shape(json.loads(outline))
        )
        shapely.prepare(inside)
        gx, gy = to_metric.transform(lon, lat)
        gate = shapely.Point(gx, gy)
        inner, outer = [], []
        for i in tree.query(gate.buffer(GATE_RADIUS_M)):
            point = shapely.ops.nearest_points(gate, segments[i])[1]
            candidate = (
                gate.distance(segments[i]),
                point,
                bool(
                    (dead_end[0][i] and point.distance(shapely.Point(start[i])) < 0.5)
                    or (dead_end[1][i] and point.distance(shapely.Point(end[i])) < 0.5)
                ),
            )
            (inner if inside.contains(midpoints[i]) else outer).append(candidate)
        if not inner or not outer:
            continue
        inner.sort(key=lambda t: t[0])
        near = [c for c in inner if c[0] <= inner[0][0] + GATE_DEAD_END_M]
        a = next((c[1] for c in near if c[2]), inner[0][1])
        b = min(outer, key=lambda t: t[0])[1]
        if a.distance(b) >= GATE_MIN_SEPARATION_M:
            connectors.append(shapely.geometry.LineString([a, gate, b]))
    return connectors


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
