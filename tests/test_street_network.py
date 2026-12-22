"""A scenario's road network from its streets (scenario/street_network.py)."""

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from reimagina_test_port.common.vocabulary import ADDED_NODE_ID_FLOOR
from reimagina_test_port.ingestion import streets
from reimagina_test_port.scenario import street_network

CRS = "EPSG:32611"
ORIGIN = np.array([650_000.0, 3_610_000.0])
# An L of three streets: 1 (0,0) - 2 (200,0) - 3 (200,200) - 4 (0,200).
NODES = pd.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "x": ORIGIN[0] + np.array([0.0, 200.0, 200.0, 0.0]),
        "y": ORIGIN[1] + np.array([0.0, 0.0, 200.0, 200.0]),
    }
)
EDGES = pd.DataFrame(
    {"from": [1, 2, 3], "to": [2, 3, 4], "distance": [200.0, 200.0, 200.0]}
)
KEYS = ["1-2", "2-3", "3-4"]
TO_LONLAT = Transformer.from_crs(CRS, 4326, always_xy=True)


def stored() -> list[tuple]:
    """The L's streets as the database holds them."""
    network = streets.network_attribute(pd.Series(KEYS), NODES, EDGES, CRS)
    return [(f"s{i}", network[i], None, False, None) for i in range(3)]


def axis(*points: tuple[float, float]) -> str:
    """A GeoJSON LineString (EPSG:4326) through metres from the L's origin."""
    lon, lat = TO_LONLAT.transform(
        [ORIGIN[0] + x for x, _ in points], [ORIGIN[1] + y for _, y in points]
    )
    return json.dumps({"type": "LineString", "coordinates": list(zip(lon, lat))})


def distance(nodes: pd.DataFrame, edges: pd.DataFrame, a: int, b: int) -> float:
    graph = nx.Graph()
    graph.add_weighted_edges_from(zip(edges["from"], edges["to"], edges["distance"]))
    return nx.shortest_path_length(graph, a, b, weight="weight")


def test_stored_edges_are_the_network_as_they_are():
    nodes, edges, report = street_network.build(stored())
    assert report == {"stored": 3, "unmoved": 0, "sewn": 0, "empty": 0, "pieces": 0}
    assert sorted(nodes["id"]) == [1, 2, 3, 4]
    assert sorted(edges["distance"]) == [200.0] * 3
    assert edges["two_way"].all()
    # Metres: the nodes are 200 m apart, not degrees.
    xy = nodes.set_index("id")
    assert np.hypot(*(xy.loc[2] - xy.loc[1]).to_numpy()) == pytest.approx(200, abs=0.1)
    assert distance(nodes, edges, 1, 4) == pytest.approx(600)


def test_a_street_ending_at_nodes_joins_them():
    rows = [*stored(), ("new", None, axis((0.5, 0.0), (0.0, 200.0)), True, None)]
    nodes, edges, report = street_network.build(rows)
    assert report["sewn"] == 1
    assert len(nodes) == 4  # no new nodes: both ends are the L's
    assert distance(nodes, edges, 1, 4) == pytest.approx(200, abs=1)


def test_a_street_ending_on_an_edge_splits_it():
    rows = [*stored(), ("new", None, axis((0.0, 0.0), (100.0, 197.0)), True, None)]
    nodes, edges, _ = street_network.build(rows)
    assert len(nodes) == 6  # the street's end and the point it splits the edge at
    # Down the new street (221 m), its 3 m to the edge and along it (100 m): not 600 m.
    assert distance(nodes, edges, 1, 4) == pytest.approx(
        np.hypot(100, 197) + 3 + 100, abs=3
    )


def node_at(nodes: pd.DataFrame, x: float, y: float) -> int:
    d = np.hypot(nodes["x"] - ORIGIN[0] - x, nodes["y"] - ORIGIN[1] - y)
    assert d.min() < 0.5, f"no node at {(x, y)}"
    return int(nodes["id"].iloc[int(d.argmin())])


def drawn(name: str, *points: tuple[float, float]) -> tuple:
    return (name, None, axis(*points), True, None)


def test_a_street_crossing_another_mid_block_joins_it():
    # Across street 1 (y = 0) at x = 100, both ends far from everything.
    rows = [*stored(), drawn("new", (100.0, -50.0), (100.0, 100.0))]
    nodes, edges, _ = street_network.build(rows)
    south = node_at(nodes, 100, -50)
    assert distance(nodes, edges, south, 1) == pytest.approx(150, abs=0.5)
    assert distance(nodes, edges, south, 2) == pytest.approx(150, abs=0.5)


def test_a_street_joins_a_city_whose_ids_do_not_fit_a_float():
    # Mexicali's node ids: past 2**53, a float rounds them to another id.
    big = {i: 2**60 + i for i in (1, 2, 3, 4)}
    rows = []
    for name, network, *rest in stored():
        value = json.loads(network)
        value["edges"] = [[big[a], big[b], d] for a, b, d in value["edges"]]
        value["nodes"] = [[big[i], *xy] for i, *xy in value["nodes"]]
        rows.append((name, json.dumps(value), *rest))
    rows.append(drawn("new", (100.0, -50.0), (100.0, 100.0)))
    nodes, edges, _ = street_network.build(rows)
    assert set(edges["from"]) | set(edges["to"]) == set(nodes["id"])
    south = node_at(nodes, 100, -50)
    assert distance(nodes, edges, south, big[1]) == pytest.approx(150, abs=0.5)
    assert distance(nodes, edges, south, big[2]) == pytest.approx(150, abs=0.5)
    # The city's keep their ids, below the added ones'.
    added = nodes["id"] >= ADDED_NODE_ID_FLOOR
    assert set(nodes.loc[~added, "id"]) == set(big.values())
    assert added.sum() == 3


def test_a_street_passing_through_a_node_joins_it():
    rows = [*stored(), drawn("new", (-50.0, -50.0), (50.0, 50.0))]
    nodes, edges, _ = street_network.build(rows)
    south = node_at(nodes, -50, -50)
    assert distance(nodes, edges, south, 1) == pytest.approx(np.hypot(50, 50), abs=0.5)


@pytest.mark.parametrize("step", range(1, 20, 3))
def test_an_end_on_the_middle_of_another_drawn_street_joins_it(step):
    # The point is computed on the segment: not exactly on it, as the editor's snap.
    a, b = np.array([3.0, 40.0]), np.array([197.0, 63.7])
    q = a + step / 23 * (b - a)
    rows = [
        *stored(),
        drawn("long", (0.0, 0.0), tuple(a), tuple(b), (200.0, 0.0)),
        drawn("short", (100.0, 130.0), tuple(q)),
    ]
    nodes, edges, _ = street_network.build(rows)
    top = node_at(nodes, 100, 130)
    end = node_at(nodes, *q)
    assert distance(nodes, edges, top, end) == pytest.approx(
        np.hypot(*(q - (100, 130))), abs=0.5
    )


def test_two_streets_meeting_on_the_middle_of_an_edge_both_join_it():
    rows = [
        *stored(),
        drawn("a", (50.0, 100.0), (100.0, 0.0)),
        drawn("b", (100.0, 0.0), (150.0, 100.0)),
    ]
    nodes, edges, _ = street_network.build(rows)
    top = node_at(nodes, 50, 100)
    assert distance(nodes, edges, top, 1) == pytest.approx(
        np.hypot(50, 100) + 100, abs=0.5
    )


@pytest.mark.parametrize("end_y", [-50.0, 3.0])
def test_splitting_a_curved_street_keeps_its_length(end_y):
    # Street 1 is 300 m along the way, 200 m in a straight line: crossed (-50) or
    # hung on (3 m short) at its middle, each half is 150 m.
    rows = stored()
    network = json.loads(rows[0][1])
    network["edges"] = [[1, 2, 300.0]]
    rows[0] = ("s0", json.dumps(network), None, False, None)
    rows.append(drawn("new", (100.0, 100.0), (100.0, end_y)))
    nodes, edges, _ = street_network.build(rows)
    middle = node_at(nodes, 100, 0)
    assert distance(nodes, edges, middle, 1) == pytest.approx(150, abs=0.5)
    assert distance(nodes, edges, middle, 2) == pytest.approx(150, abs=0.5)


def curved(length: float = 260.0) -> list[tuple]:
    """The L with street 1 bulging 60 m south of the straight line between its nodes:
    its axis, short of both crossings."""
    rows = stored()
    network = json.loads(rows[0][1])
    network["edges"] = [[1, 2, length]]
    line = axis((4.0, -4.0), (50.0, -60.0), (150.0, -60.0), (196.0, -4.0))
    rows[0] = ("s0", json.dumps(network), line, False, line)
    return rows


@pytest.mark.parametrize("end_y", [-60.0, -63.0])
def test_a_street_ending_on_the_axis_of_a_curved_street_joins_it_there(end_y):
    # From the south to the middle of the curve, or 3 m short of it: 60 m from the
    # straight line between the nodes.
    rows = [*curved(), drawn("new", (100.0, -160.0), (100.0, end_y))]
    nodes, edges, _ = street_network.build(rows)
    south = node_at(nodes, 100, -160)
    middle = node_at(nodes, 100, -60)
    assert distance(nodes, edges, south, middle) == pytest.approx(100, abs=0.5)
    assert distance(nodes, edges, middle, 1) == pytest.approx(130, abs=0.5)
    assert distance(nodes, edges, middle, 2) == pytest.approx(130, abs=0.5)


def test_a_street_inside_a_curve_joins_the_curve_and_not_the_straight_line():
    # From inside the block across the straight line to the curve: no shortcut at y = 0.
    rows = [*curved(), drawn("new", (100.0, 100.0), (100.0, -60.0))]
    nodes, edges, _ = street_network.build(rows)
    inside = node_at(nodes, 100, 100)
    assert distance(nodes, edges, inside, 1) == pytest.approx(160 + 130, abs=0.5)


def test_a_street_on_the_axis_of_a_divided_road_joins_it():
    # Two carriageways 24 m apart drawn as one street: its axis is 12 m from both.
    road = rows(
        {1: (0, -12), 2: (200, -12), 3: (0, 12), 4: (200, 12)}, [(1, 2), (3, 4)]
    )
    network = [json.loads(r[1]) for r in road]
    both = {k: network[0][k] + network[1][k] for k in ("edges", "nodes")}
    line = axis((4.0, 0.0), (196.0, 0.0))
    dual = ("dual", json.dumps(both), line, False, line)
    nodes, edges, _ = street_network.build(
        [dual, drawn("new", (100.0, -1.0), (180.0, -5.0), (181.0, -6.0))]
    )
    end = node_at(nodes, 100, 0)
    assert distance(nodes, edges, end, 1) == pytest.approx(100, abs=1)
    assert distance(nodes, edges, end, 3) == pytest.approx(100, abs=1)


def test_an_axis_that_is_not_the_edges_own_is_not_followed():
    # The axis goes 60 m away but the edge is 200 m, straight: they do not match.
    rows = [*curved(length=200.0), drawn("new", (100.0, 100.0), (100.0, 0.0))]
    nodes, edges, _ = street_network.build(rows)
    assert distance(nodes, edges, node_at(nodes, 100, 0), 1) == pytest.approx(
        100, abs=0.5
    )


def test_a_gate_joins_an_edge_a_drawn_street_split_on_its_curve():
    # The gate joins a street inside (y = 40) and the curve, already split by a street.
    inside = rows({5: (100, 40), 6: (100, 100)}, [(5, 6)])
    streets_in = [*curved(), *[(f"in{r[0]}", *r[1:]) for r in inside]]
    streets_in.append(drawn("new", (100.0, -160.0), (100.0, -60.0)))
    gate = ("g", *lonlat(100, 20), outline(0, 20, 200, 300))
    nodes, edges, report = street_network.build(streets_in, [gate])
    assert report["gates"] == 1
    assert joined(nodes, edges, 5, 1)


def test_a_street_further_than_the_tolerance_stays_apart():
    rows = [*stored(), ("new", None, axis((0.0, 0.0), (100.0, 190.0)), True, None)]
    nodes, edges, _ = street_network.build(rows)
    assert distance(nodes, edges, 1, 4) == pytest.approx(600)  # end 10 m off the edge


def test_a_moved_street_drops_its_stored_edges():
    # Street s2 (3-4) moved: its axis is the fork's own, so its stored edge is not used.
    rows = stored()
    rows[2] = (
        "s2",
        rows[2][1],
        axis((200.0, 200.0), (0.0, 400.0)),
        True,
        axis((200.0, 200.0), (0.0, 200.0)),
    )
    _nodes, edges, report = street_network.build(rows)
    assert report["stored"] == 2 and report["sewn"] == 1
    assert not edges[["from", "to"]].isin([4]).any(axis=None)


def test_an_axis_sent_back_rounded_keeps_the_stored_edges():
    # Street s2 (3-4): the fork's own axis is the baseline's off by 20 cm, with a
    # vertex added on the line: the same street, not sewn again.
    rows = stored()
    base = axis((200.0, 200.0), (0.0, 200.0))
    rows[2] = (
        "s2",
        rows[2][1],
        axis((200.0, 200.2), (100, 200), (0.0, 199.8)),
        True,
        base,
    )
    nodes, edges, report = street_network.build(rows)
    assert report["stored"] == 3 and report["unmoved"] == 1 and report["sewn"] == 0
    assert len(nodes) == 4 and len(edges) == 3
    # A metre off is a moved street.
    assert street_network.moved(axis((200.0, 201.0), (0.0, 201.0)), base)
    assert not street_network.moved(base, base)
    assert street_network.moved(base, None)


def test_a_street_with_neither_network_nor_axis_has_no_edges():
    rows = [*stored(), ("old", None, None, None, None)]
    _, edges, report = street_network.build(rows)
    assert report["empty"] == 1 and len(edges) == 3


def test_no_streets_is_an_empty_network():
    nodes, edges, _ = street_network.build([])
    assert nodes.empty and edges.empty


def outline(x0: float, y0: float, x1: float, y1: float) -> str:
    """A fraccionamiento's outline (GeoJSON), in metres from the L's origin."""
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    lon, lat = TO_LONLAT.transform(
        [ORIGIN[0] + x for x, _ in ring], [ORIGIN[1] + y for _, y in ring]
    )
    return json.dumps({"type": "Polygon", "coordinates": [list(zip(lon, lat))]})


def lonlat(x: float, y: float) -> tuple[float, float]:
    return TO_LONLAT.transform(ORIGIN[0] + x, ORIGIN[1] + y)


def rows(nodes: dict[int, tuple[float, float]], pairs: list[tuple[int, int]]):
    """Streets as the database holds them, one per ``(from, to)`` pair."""
    table = pd.DataFrame(
        {
            "id": list(nodes),
            "x": [ORIGIN[0] + x for x, _ in nodes.values()],
            "y": [ORIGIN[1] + y for _, y in nodes.values()],
        }
    )
    edges = pd.DataFrame(
        {
            "from": [a for a, _ in pairs],
            "to": [b for _, b in pairs],
            "distance": [
                float(np.hypot(*np.subtract(nodes[a], nodes[b]))) for a, b in pairs
            ],
        }
    )
    keys = pd.Series([f"{min(p)}-{max(p)}" for p in pairs])
    network = streets.network_attribute(keys, table, edges, CRS)
    return [(f"s{i}", n, None, False, None) for i, n in enumerate(network)]


def test_a_gate_joins_the_streets_inside_and_outside_its_outline(monkeypatch):
    monkeypatch.setattr(street_network, "GATE_RADIUS_M", 150.0)
    lon, lat = lonlat(100, 110)
    gate = ("g1", lon, lat, outline(-50, -50, 150, 120))
    base_nodes, base_edges, _ = street_network.build(stored())
    nodes, edges, report = street_network.build(stored(), [gate])
    assert report["gates"] == 1
    assert report["gates_unmatched"] == 0
    # 1 -> (100, 0) -> gate -> (100, 200) -> 4 is 400 m; round the U it was 600 m.
    assert distance(base_nodes, base_edges, 1, 4) == pytest.approx(600)
    assert distance(nodes, edges, 1, 4) == pytest.approx(400, abs=2)


def test_a_gate_does_not_join_two_streets_on_the_same_side(monkeypatch):
    """Inside the outline are two streets, the outside is too far: nothing is joined."""
    monkeypatch.setattr(street_network, "GATE_RADIUS_M", 150.0)
    lon, lat = lonlat(100, 110)
    gate = ("g1", lon, lat, outline(-50, -50, 400, 300))
    _nodes, edges, report = street_network.build(stored(), [gate])
    assert report["gates"] == 0
    assert report["gates_unmatched"] == 1
    assert len(edges) == 3


def test_a_gate_without_a_fraccionamiento_joins_nothing(monkeypatch):
    monkeypatch.setattr(street_network, "GATE_RADIUS_M", 150.0)
    lon, lat = lonlat(100, 110)
    _nodes, edges, report = street_network.build(stored(), [("g1", lon, lat, None)])
    assert report["gates"] == 0
    assert report["gates_unmatched"] == 1
    assert len(edges) == 3


def test_a_gate_prefers_the_dead_end_of_a_street_that_stops_at_the_wall():
    # Inside: a street 5 m under the gate (1-2) and a stub (4-5) ending 15 m under it,
    # not joined to it. Outside: a street 30 m above.
    nodes = {
        1: (0, 95),
        2: (200, 95),
        4: (100, 0),
        5: (100, 85),
        6: (0, 130),
        7: (200, 130),
    }
    network = rows(nodes, [(1, 2), (4, 5), (6, 7)])
    lon, lat = lonlat(100, 100)
    gate = ("g1", lon, lat, outline(-50, -50, 250, 112))
    out, edges, report = street_network.build(network, [gate])
    assert report["gates"] == 1
    # 5 -> gate (15) -> (100, 130) (30) -> 6 (100); the street under the gate would
    # have left the stub apart.
    assert distance(out, edges, 5, 6) == pytest.approx(145, abs=2)


def test_a_gate_between_two_near_streets_joins_them():
    # The street inside (1-2) and the one outside (3-4) are 8 m apart, joined only
    # by going round by x = 0 (300 m away).
    nodes = {1: (0, 0), 2: (400, 0), 3: (0, 8), 4: (400, 8)}
    network = rows(nodes, [(1, 2), (3, 4), (1, 3)])
    lon, lat = lonlat(300, 4)
    gate = ("g1", lon, lat, outline(-50, -50, 450, 4))
    out, edges, report = street_network.build(network, [gate])
    assert (report["gates"], report["gates_joined"]) == (1, 0)
    assert distance(out, edges, 2, 4) == pytest.approx(208, abs=1)


def test_a_gate_on_a_street_that_already_goes_through_joins_nothing():
    # 1-2 goes out through the wall (y = 10) at the gate, to the street outside.
    nodes = {1: (100, 0), 2: (100, 15), 3: (0, 15), 4: (200, 15)}
    network = rows(nodes, [(1, 2), (3, 2), (2, 4)])
    lon, lat = lonlat(100, 10)
    gate = ("g1", lon, lat, outline(-50, -50, 250, 10))
    _nodes, edges, report = street_network.build(network, [gate])
    assert (report["gates"], report["gates_joined"]) == (0, 1)
    assert report["gates_unmatched"] == 0
    assert len(edges) == 3


def test_a_gate_with_a_single_street_in_reach_joins_nothing():
    lon, lat = lonlat(100, 20)
    gate = ("g1", lon, lat, outline(-50, -50, 250, 120))
    _nodes, edges, report = street_network.build(stored(), [gate])
    assert report["gates"] == 0
    assert report["gates_unmatched"] == 1
    assert len(edges) == 3


# A fraccionamiento north of street 1: its south wall is y = 50, and one of its
# streets (5-6) runs inside, along y = 100.
INSIDE = {5: (50.0, 100.0), 6: (150.0, 100.0)}
WALL = outline(20.0, 50.0, 180.0, 150.0)


def entrance_streets(*new: tuple) -> list[tuple]:
    return [
        *stored(),
        *rows(INSIDE, [(5, 6)]),
        *new,
    ]


def walled(gate_x: float | None = None) -> tuple:
    gates = [] if gate_x is None else [lonlat(gate_x, 50.0)]
    return ([WALL], gates)


def joined(nodes: pd.DataFrame, edges: pd.DataFrame, a: int, b: int) -> bool:
    graph = nx.Graph(zip(edges["from"], edges["to"]))
    return a in graph and b in graph and nx.has_path(graph, a, b)


def test_a_drawn_street_does_not_cross_a_wall_without_an_entrance():
    streets_ = entrance_streets(drawn("new", (100.0, 0.0), (100.0, 100.0)))
    nodes, edges, report = street_network.build(streets_, walls=walled())
    assert report["walls_blocked"] == 1
    assert not joined(nodes, edges, 1, 5)
    # Each side keeps its part of the street.
    assert joined(nodes, edges, 1, node_at(nodes, 100, 0))
    assert joined(nodes, edges, 5, node_at(nodes, 100, 100))
    # Without walls, it joins.
    nodes, edges, _ = street_network.build(streets_)
    assert joined(nodes, edges, 1, 5)


@pytest.mark.parametrize(
    "gate_x, through", [(100.0, True), (110.0, True), (140, False)]
)
def test_a_drawn_street_crosses_a_wall_at_an_access(gate_x, through):
    streets_ = entrance_streets(drawn("new", (100.0, 0.0), (100.0, 100.0)))
    nodes, edges, _ = street_network.build(streets_, walls=walled(gate_x))
    assert joined(nodes, edges, 1, 5) is through


def test_an_end_short_of_the_wall_is_not_joined_across_it():
    # The inner street runs 2 m from the wall: the drawn one stops 1 m short of the
    # wall, within reach of it.
    streets_ = [
        *stored(),
        *rows({5: (50.0, 52.0), 6: (150.0, 52.0)}, [(5, 6)]),
        drawn("new", (100.0, 0.0), (100.0, 49.0)),
    ]
    nodes, edges, _ = street_network.build(streets_, walls=walled())
    assert not joined(nodes, edges, 1, 5)


def test_a_street_of_the_city_through_a_wall_stays():
    streets_ = [
        *stored(),
        *rows({5: (100.0, 30.0), 6: (100.0, 100.0)}, [(5, 6)]),
        drawn("new", (0.0, 0.0), (100.0, 30.0)),
    ]
    nodes, edges, report = street_network.build(streets_, walls=walled())
    assert report["walls_blocked"] == 0
    assert joined(nodes, edges, 1, 6)


def test_a_moved_street_keeps_the_entrance_its_baseline_had():
    moved_street = (
        "s9",
        None,
        axis((110.0, 0.0), (100.0, 100.0)),
        True,
        axis((100.0, 0.0), (100.0, 100.0)),
    )
    nodes, edges, _ = street_network.build(
        entrance_streets(moved_street), walls=walled()
    )
    assert joined(nodes, edges, 1, 5)
