"""A scenario's road network, built from its streets (``right_of_way`` elements).

Each street carries ``network``: its edges of the city's street network and its nodes'
coordinates (``ingestion.streets.network_attribute``). A scenario's network is:

- the ``network`` edges of every present street whose axis is the baseline's, exact as
  the baseline's H5 holds them;
- plus the axes of the streets a fork added or moved (an ``axis`` value of its own,
  more than ``AXIS_MOVED_M`` from the baseline's),
  sewn to that network by geometry: an end within ``SNAP_M`` of a node is that node,
  else it hangs on the nearest edge within ``SPLIT_M`` (the edge is split there), and
  the lines are noded where they cross, each other and the network (``_join_drawn``).
  An edge is followed along its street's axis, not straight from node to node: the
  app joins a street to the axis it shows, which on a curve or a divided road can be
  far from that straight line.
  Then ``ingestion.network.merge_streets`` with nothing cut. A split edge keeps its
  length along the way, in proportion.

A street a fork added or moved goes through a fraccionamiento's wall only at an
entrance: an access (``gate``) within ``OPENING_M``, or where the moved street's
baseline axis already went through. Elsewhere it is cut there. The city's own
streets are left as they are.

A street without ``network`` and without an axis (an older baseline) has no edges. The
street's polygon is never used: only its axis.
"""

import json
import logging
import os

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import shapely.ops
from pyproj import Transformer

from reimagina_test_port.common.vocabulary import ADDED_NODE_ID_FLOOR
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
# Two streets nearer than this at an access are often already joined through the wall:
# the access joins them only if going from one to the other along the network is
# longer than GATE_JOINED_M.
GATE_MIN_SEPARATION_M = 10.0
GATE_JOINED_M = 50.0
# A street that stops at the wall is preferred to a nearer one inside, if it is within
# this distance more than the nearest.
GATE_DEAD_END_M = 15.0
# A drawn street may cross a wall this close to an entrance.
OPENING_M = 15.0
# How far from a wall a drawn street cut there stops: more than SPLIT_M, so neither
# end is hung on the other side.
WALL_GAP_M = SPLIT_M + 1.0
# A fork's own axis this close to its baseline's (Hausdorff) is the same street: its
# stored edges are kept.
AXIS_MOVED_M = 0.5
# An edge followed along its street's axis is as long as the edge, within the larger of
# these: the axis stops short of the crossings and is drawn anew.
AXIS_LENGTH_M = 20.0
AXIS_LENGTH_SHARE = 0.25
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
    walls: tuple[list[str], list[tuple[float, float]]] | None = None,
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
    (``gates``, ``gates_unmatched`` in the report; ``gates_joined``, those whose
    streets were joined already). Without an outline, it joins nothing. ``walls``: the scenario's fraccionamientos' outlines (GeoJSON) and its
    accesses ``(lon, lat)``; without them no street is cut. ``walls_blocked`` in the
    report counts the crossings without an entrance."""
    stored_edges, stored_nodes, sewn = [], {}, []
    # The axis of each stored edge's street, by position in ``stored_axes``.
    stored_axes: list[str | None] = []
    # Which of ``sewn`` the fork drew or moved, and the moved ones' baseline axes.
    own, baseline_lines = [], []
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
            own.append(bool(own_axis))
            if own_axis and baseline_axis is not None:
                baseline_lines.append(shapely.geometry.shape(json.loads(baseline_axis)))
            report["sewn"] += 1
            continue
        value = json.loads(network)
        stored_edges += [[*edge, len(stored_axes)] for edge in value["edges"]]
        stored_axes.append(axis)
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
        pd.DataFrame(stored_edges, columns=["from", "to", "length", "street"])
        .astype(
            {"from": "int64", "to": "int64", "length": "float64", "street": "int64"}
        )
        .sort_values("length")
        .assign(
            _a=lambda f: np.minimum(f["from"], f["to"]),
            _b=lambda f: np.maximum(f["from"], f["to"]),
        )
        .drop_duplicates(["_a", "_b"])
        .drop(columns=["_a", "_b"])
        .reset_index(drop=True)
    )
    edge_axes = [stored_axes[i] for i in edges.pop("street")]
    pieces = 0
    metric_lines = [shapely.ops.transform(to_metric.transform, g) for g in sewn]
    boundary, openings = None, []
    if walls is not None and walls[0] and any(own):
        boundary, openings = _walls(walls, baseline_lines, to_metric)
        report["walls_blocked"] = 0
        open_lines = []
        for line, is_own in zip(metric_lines, own, strict=True):
            parts = [line]
            if is_own:
                parts, blocked = _cut_at_walls(line, boundary, openings)
                report["walls_blocked"] += blocked
            open_lines += parts
        metric_lines = open_lines
    if metric_lines and len(ids):
        nodes, edges, metric_lines = _join_drawn(
            nodes, edges, metric_lines, edge_axes, to_metric
        )
    # After the drawn streets: an access's connector joins two streets, no other, and
    # reaches the edges as the drawn streets left them.
    if gates and len(ids):
        connectors, joined_already = _gate_connectors(nodes, edges, gates, to_metric)
        metric_lines += connectors
        report["gates"] = len(connectors)
        report["gates_joined"] = joined_already
        report["gates_unmatched"] = len(gates) - len(connectors) - joined_already
    if metric_lines:
        lines = gpd.GeoSeries(metric_lines, crs=crs)
        before = len(edges)
        edges = edges.assign(stored=True)
        nodes, edges, merged = sewing.merge_streets(
            nodes, edges, lines, PARAMS, zone=shapely.Polygon()
        )
        pieces = merged["new_pieces"]
        if boundary is not None:
            # A hung end or a bridge can still reach across a wall.
            nodes, edges = _drop_through_walls(nodes, edges, boundary, openings)
        logger.info(
            "Road network: %d streets sewn (%d pieces, %d edges added): %s",
            len(metric_lines),
            pieces,
            len(edges) - before,
            merged,
        )
    node_table, edge_table = _tables(*_mark_added(nodes, edges, stored_nodes))
    return node_table, edge_table, report | {"pieces": pieces}


def _mark_added(
    nodes: pd.DataFrame, edges: pd.DataFrame, stored: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give the nodes the city does not have (not ``stored``) ids from
    ``ADDED_NODE_ID_FLOOR``."""
    added = nodes.index[~nodes.index.isin(list(stored))]
    ids = dict(zip(added, range(ADDED_NODE_ID_FLOOR, ADDED_NODE_ID_FLOOR + len(added))))
    return nodes.rename(index=ids), edges.replace({"from": ids, "to": ids})


def _walls(
    walls: tuple[list[str], list[tuple[float, float]]],
    baseline_lines: list[shapely.geometry.LineString],
    to_metric: Transformer,
) -> tuple[shapely.Geometry, list[shapely.Point]]:
    """The walls (every outline's boundary) and their entrances, in metric
    coordinates: the accesses, and where the moved streets' baseline axes cross."""
    outlines, gates = walls

    def metric(g: shapely.Geometry) -> shapely.Geometry:
        return shapely.ops.transform(to_metric.transform, g)

    boundary = shapely.union_all(
        [metric(shapely.geometry.shape(json.loads(o))).boundary for o in outlines]
    )
    shapely.prepare(boundary)
    openings = [shapely.Point(to_metric.transform(*gate)) for gate in gates]
    for line in baseline_lines:
        openings += _crossings(metric(line), boundary)
    return boundary, openings


def _crossings(
    line: shapely.Geometry, boundary: shapely.Geometry
) -> list[shapely.Point]:
    return list(shapely.points(shapely.get_coordinates(line.intersection(boundary))))


def _blocked(
    line: shapely.Geometry,
    boundary: shapely.Geometry,
    openings: list[shapely.Point],
) -> list[shapely.Point]:
    """Where ``line`` crosses a wall with no entrance near."""
    return [
        point
        for point in _crossings(line, boundary)
        if not any(point.distance(o) <= OPENING_M for o in openings)
    ]


def _cut_at_walls(
    line: shapely.geometry.LineString,
    boundary: shapely.Geometry,
    openings: list[shapely.Point],
) -> tuple[list[shapely.geometry.LineString], int]:
    """``line`` without ``WALL_GAP_M`` around each crossing that has no entrance,
    and how many those are."""
    blocked = _blocked(line, boundary, openings)
    if not blocked:
        return [line], 0
    rest = line.difference(shapely.union_all(blocked).buffer(WALL_GAP_M))
    return [p for p in shapely.get_parts(rest) if p.length > 0], len(blocked)


def _drop_through_walls(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    boundary: shapely.Geometry,
    openings: list[shapely.Point],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the added edges that cross a wall with no entrance, and the nodes they
    leave alone. The city's own (``stored``) stay."""
    new = edges.loc[edges["stored"].ne(True)]
    if new.empty:
        return nodes, edges
    start = nodes.loc[new["from"], ["x", "y"]].to_numpy()
    end = nodes.loc[new["to"], ["x", "y"]].to_numpy()
    shapes = shapely.linestrings(np.stack([start, end], axis=1))
    if "geometry" in new.columns:
        drawn = new["geometry"].to_numpy()
        shapes = np.where(pd.notna(drawn), drawn, shapes)
    across = [
        index
        for index, shape in zip(new.index, shapes, strict=True)
        if boundary.intersects(shape) and _blocked(shape, boundary, openings)
    ]
    if not across:
        return nodes, edges
    dropped = edges.loc[across]
    edges = edges.drop(index=across)
    alone = (set(dropped["from"]) | set(dropped["to"])) - (
        set(edges["from"]) | set(edges["to"])
    )
    return nodes.drop(index=list(alone)), edges.reset_index(drop=True)


def _along_axes(
    segments: np.ndarray,
    lengths: np.ndarray,
    lines: list[shapely.geometry.LineString],
    axes: list[str | None],
    to_metric: Transformer,
) -> tuple[np.ndarray, np.ndarray]:
    """``segments`` (each edge straight between its nodes) with the ones ``lines`` can
    reach redrawn along their street's axis: from a node to the axis, the stretch of
    it between both nodes, and to the other node. Also which ones were redrawn. An
    edge whose drawing is not about as long as the edge stays straight: the axis is
    not its own."""
    shapes = segments.copy()
    redrawn = np.zeros(len(segments), dtype=bool)
    # No point of an edge is further from its straight line than half its length.
    reach = lengths / 2 + SPLIT_M
    near = np.zeros(len(segments), dtype=bool)
    for line in lines:
        near |= shapely.distance(segments, line) <= reach
    for i in np.flatnonzero(near):
        if axes[i] is None:
            continue
        axis = shapely.ops.transform(
            to_metric.transform, shapely.geometry.shape(json.loads(axes[i]))
        )
        a, b = (shapely.Point(c) for c in segments[i].coords)
        at_a, at_b = axis.project(a), axis.project(b)
        if abs(at_a - at_b) < SNAP_M:
            continue
        between = shapely.ops.substring(axis, at_a, at_b)
        shape = shapely.LineString(
            [a.coords[0], *(c[:2] for c in between.coords), b.coords[0]]
        )
        if abs(shape.length - lengths[i]) > max(
            AXIS_LENGTH_M, AXIS_LENGTH_SHARE * lengths[i]
        ):
            continue
        shapes[i] = shape
        redrawn[i] = True
    return shapes, redrawn


def _join_drawn(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    lines: list[shapely.geometry.LineString],
    axes: list[str | None],
    to_metric: Transformer,
) -> tuple[pd.DataFrame, pd.DataFrame, list[shapely.geometry.LineString]]:
    """Make the drawn ``lines`` (metric) share a point with what they meet, which
    ``merge_streets`` alone does not: it nodes the lines only among themselves and
    hangs only their loose ends on the network.

    - An end within ``SPLIT_M`` of another drawn line, and no nearer to the network,
      is moved onto it, and the line gets a vertex there: a point snapped onto a
      segment by the editor is not exactly on it, so noding would miss it.
    - The network's edges are split where a line crosses them, or has an end or a
      vertex within ``SNAP_M``; a line passing within ``SNAP_M`` of a node goes
      through it. The lines are cut at those points.
    - Edges are followed along ``axes``, their streets' (``_along_axes``), and a
      line's end within ``SPLIT_M`` of one redrawn so is moved onto it.

    Returns the nodes, the edges (split ones keep their ``detour``) and the lines."""
    nodes = nodes.copy()
    start = nodes.loc[edges["from"], ["x", "y"]].to_numpy()
    end = nodes.loc[edges["to"], ["x", "y"]].to_numpy()
    segments, redrawn = _along_axes(
        shapely.linestrings(np.stack([start, end], axis=1)),
        edges["length"].to_numpy(),
        lines,
        axes,
        to_metric,
    )
    # Along the edge as followed: positions on it, not on the straight line.
    chord = shapely.length(segments)
    detour = np.divide(
        edges["length"].to_numpy(), chord, out=np.ones(len(edges)), where=chord > 0
    )
    edges = edges.assign(detour=detour)
    tree = shapely.STRtree(segments)
    lines = _join_ends(list(lines), tree, segments)
    lines = [_ends_on_axes(line, tree, segments, redrawn) for line in lines]

    node_ids = nodes.index.to_numpy()
    node_xy = nodes[["x", "y"]].to_numpy()
    # Per line, the points it must go through: an existing node's id, or a cut
    # ``(edge, position along it)`` that becomes a node below.
    met: list[list] = [[] for _ in lines]
    cuts: dict[int, list[float]] = {}
    for k, line in enumerate(lines):
        vertices = shapely.points(shapely.get_coordinates(line))
        for i in tree.query(line, predicate="dwithin", distance=SNAP_M):
            # Where they cross (or run along each other: the stretch's ends), and the
            # line's vertices on the edge or within SNAP_M of it.
            points = list(vertices[shapely.distance(vertices, segments[i]) <= SNAP_M])
            for part in shapely.get_parts(line.intersection(segments[i])):
                coords = shapely.get_coordinates(part)
                if len(coords):
                    points += list(shapely.points(coords[[0, -1]]))
            for point in points:
                at = float(segments[i].project(point))
                if at < SNAP_M:
                    met[k].append(int(edges["from"].iat[i]))
                elif at > chord[i] - SNAP_M:
                    met[k].append(int(edges["to"].iat[i]))
                else:
                    cuts.setdefault(int(i), []).append(at)
                    met[k].append((int(i), at))
        xmin, ymin, xmax, ymax = shapely.buffer(line, SNAP_M).bounds
        near = np.flatnonzero(
            (node_xy[:, 0] >= xmin)
            & (node_xy[:, 0] <= xmax)
            & (node_xy[:, 1] >= ymin)
            & (node_xy[:, 1] <= ymax)
        )
        passed = shapely.distance(line, shapely.points(node_xy[near])) <= SNAP_M
        met[k] += [int(n) for n in node_ids[near[passed]]]

    # Split the crossed edges; cuts within SNAP_M of each other are one node, and so
    # is the same place on two edges: a divided road's sides, both along its axis.
    placed: dict[tuple[float, float], int] = {}
    next_id = max(sewing.NODE_ID_FLOOR, int(node_ids.max()) + 1)
    cut_node: dict[tuple[int, float], int] = {}
    rows = []
    for i, positions in cuts.items():
        # Not ``edges.iloc[i]``: a row of ints and floats is all floats, and the
        # city's ids can be past 2**53, where a float is another id.
        previous, previous_at, last = int(edges["from"].iat[i]), 0.0, None
        for at in sorted(set(positions)):
            if last is None or at - previous_at >= SNAP_M:
                point = segments[i].interpolate(at)
                place = (round(point.x, 1), round(point.y, 1))
                node = placed.setdefault(place, next_id)
                if node == next_id:
                    nodes.loc[next_id] = [point.x, point.y]
                    next_id += 1
                rows.append(
                    {
                        "from": previous,
                        "to": node,
                        "length": (at - previous_at) * detour[i],
                        "detour": detour[i],
                        "stored": True,
                    }
                )
                previous, previous_at, last = node, at, node
            cut_node[(i, at)] = last
        rows.append(
            {
                "from": previous,
                "to": int(edges["to"].iat[i]),
                "length": (chord[i] - previous_at) * detour[i],
                "detour": detour[i],
                "stored": True,
            }
        )
    if rows:
        edges = pd.concat(
            [edges.drop(index=edges.index[list(cuts)]), pd.DataFrame(rows)],
            ignore_index=True,
        )
    cut_lines = []
    for line, points in zip(lines, met, strict=True):
        ids = {p if isinstance(p, int) else cut_node[p] for p in points}
        through = [tuple(nodes.loc[n, ["x", "y"]].to_numpy(float)) for n in ids]
        cut_lines += _cut_line(line, through)
    return nodes, edges, cut_lines


def _ends_on_axes(
    line: shapely.geometry.LineString,
    tree: shapely.STRtree,
    segments: np.ndarray,
    redrawn: np.ndarray,
) -> shapely.geometry.LineString:
    """``line`` with each end within ``SPLIT_M`` of an edge followed along its axis
    moved onto it: ``merge_streets`` would look for it on the straight line."""
    coords = [tuple(c[:2]) for c in line.coords]
    for end in (0, -1):
        point = shapely.Point(coords[end])
        i = int(tree.nearest(point))
        if redrawn[i] and point.distance(segments[i]) <= SPLIT_M:
            on = segments[i].interpolate(segments[i].project(point))
            coords[end] = (on.x, on.y)
    moved_line = shapely.LineString(coords)
    return moved_line if moved_line.length > 0 else line


def _join_ends(
    lines: list[shapely.geometry.LineString],
    tree: shapely.STRtree,
    segments: np.ndarray,
) -> list[shapely.geometry.LineString]:
    """Move each line's end that reaches another drawn line onto it (see
    ``_join_drawn``), inserting that point as a vertex of the other line."""
    coords = [[tuple(c[:2]) for c in line.coords] for line in lines]
    for k in range(len(coords)):
        for end in (0, -1):
            point = shapely.Point(coords[k][end])
            others = [
                (point.distance(shapely.LineString(c)), j)
                for j, c in enumerate(coords)
                if j != k
            ]
            if not others:
                continue
            distance, j = min(others)
            network = tree.query_nearest(point, return_distance=True)[1]
            if distance > SPLIT_M or (len(network) and network.min() < distance):
                continue
            other = shapely.LineString(coords[j])
            at = other.project(point)
            along = [other.project(shapely.Point(c)) for c in coords[j]]
            vertex = int(np.argmin(np.abs(np.array(along) - at)))
            if abs(along[vertex] - at) < SNAP_M:
                coords[k][end] = coords[j][vertex]
                continue
            on = other.interpolate(at)
            coords[j].insert(int(np.searchsorted(along, at)), (on.x, on.y))
            coords[k][end] = (on.x, on.y)
    return [shapely.LineString(c) for c in coords]


def _cut_line(
    line: shapely.geometry.LineString, through: list[tuple[float, float]]
) -> list[shapely.geometry.LineString]:
    """``line`` in pieces that end exactly on each of the ``through`` points it
    passes; an end within ``SNAP_M`` of one moves onto it."""
    coords = [tuple(c[:2]) for c in line.coords]
    stops = sorted((line.project(shapely.Point(p)), p) for p in through)
    first, last = coords[0], coords[-1]
    middle = []
    for at, point in stops:
        if at <= SNAP_M:
            first = point
        elif at >= line.length - SNAP_M:
            last = point
        else:
            middle.append((at, point))
    along = [line.project(shapely.Point(c)) for c in coords]
    pieces, current, done = [], [first], 0.0
    for at, point in [*middle, (line.length, last)]:
        current += [
            c
            for c, s in zip(coords[1:-1], along[1:-1], strict=True)
            if done + SNAP_M < s < at - SNAP_M
        ]
        current.append(point)
        pieces.append(shapely.LineString(current))
        current, done = [point], at
    return [p for p in pieces if p.length > 0]


def _gate_connectors(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    gates: list[tuple[str, float, float, str | None]],
    to_metric: Transformer,
) -> tuple[list[shapely.geometry.LineString], int]:
    """For each access, a line ``street A -> gate -> street B`` in metric coordinates:
    A inside the outline of the gate's fraccionamiento, B outside it, each the nearest
    within ``GATE_RADIUS_M``, except that a dead end inside (a street that stops at
    the wall) within ``GATE_DEAD_END_M`` of the nearest one is preferred. Sewn like a
    drawn street, it joins both through the gate. A gate without an outline, or with
    no street within reach on either side, joins nothing. Neither does one whose
    streets are already joined there (``GATE_MIN_SEPARATION_M``): how many those are
    is returned too."""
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
    lengths = edges["length"].to_numpy()
    ends = edges[["from", "to"]].to_numpy()
    connectors, joined = [], 0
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
                int(i),
            )
            (inner if inside.contains(midpoints[i]) else outer).append(candidate)
        if not inner or not outer:
            continue
        inner.sort(key=lambda t: t[0])
        near = [c for c in inner if c[0] <= inner[0][0] + GATE_DEAD_END_M]
        _, a, _, edge_a = next((c for c in near if c[2]), inner[0])
        _, b, _, edge_b = min(outer, key=lambda t: t[0])
        if a.distance(b) < GATE_MIN_SEPARATION_M:
            around = tree.query(a.buffer(GATE_JOINED_M))
            if _joined_nearby(
                segments, ends, lengths, around, (edge_a, a), (edge_b, b)
            ):
                joined += 1
                continue
        connector = shapely.geometry.LineString([a, gate, b])
        if connector.length > 0:
            connectors.append(connector)
    return connectors, joined


def _joined_nearby(
    segments: np.ndarray,
    ends: np.ndarray,
    lengths: np.ndarray,
    around: np.ndarray,
    a: tuple[int, shapely.Point],
    b: tuple[int, shapely.Point],
) -> bool:
    """Whether the point ``a`` (its edge's position, the point) reaches ``b`` within
    ``GATE_JOINED_M`` along the edges ``around``."""
    graph = nx.Graph()
    for i in around:
        graph.add_edge(int(ends[i][0]), int(ends[i][1]), weight=lengths[i])
    for name, (i, point) in (("a", a), ("b", b)):
        at = segments[i].project(point, normalized=True) * lengths[i]
        graph.add_edge(name, int(ends[i][0]), weight=at)
        graph.add_edge(name, int(ends[i][1]), weight=lengths[i] - at)
    return "b" in nx.single_source_dijkstra_path_length(
        graph, "a", cutoff=GATE_JOINED_M
    )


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
