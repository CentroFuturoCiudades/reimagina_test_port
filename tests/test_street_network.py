"""A scenario's road network from its streets (scenario/street_network.py)."""

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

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
    rows = [*stored(), ("new", None, axis((0.0, 0.0), (100.0, 198.0)), True, None)]
    nodes, edges, _ = street_network.build(rows)
    assert len(nodes) == 6  # the street's end and the point it splits the edge at
    # Down the new street (222 m), its 2 m to the edge and along it (100 m): not 600 m.
    assert distance(nodes, edges, 1, 4) == pytest.approx(
        np.hypot(100, 198) + 2 + 100, abs=3
    )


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


def test_a_gate_joins_the_streets_on_both_sides_of_it(monkeypatch):
    monkeypatch.setattr(street_network, "GATE_RADIUS_M", 150.0)
    lon, lat = TO_LONLAT.transform(ORIGIN[0] + 100, ORIGIN[1] + 100)
    base_nodes, base_edges, _ = street_network.build(stored())
    nodes, edges, report = street_network.build(stored(), [("g1", lon, lat)])
    assert report["gates"] == 1
    assert report["gates_unmatched"] == 0
    # 1 -> (100, 0) -> gate -> (100, 200) -> 4 is 400 m; round the U it was 600 m.
    assert distance(base_nodes, base_edges, 1, 4) == pytest.approx(600)
    assert distance(nodes, edges, 1, 4) == pytest.approx(400, abs=2)


def test_a_gate_with_a_single_street_in_reach_joins_nothing():
    lon, lat = TO_LONLAT.transform(ORIGIN[0] + 100, ORIGIN[1] + 20)
    _nodes, edges, report = street_network.build(stored(), [("g1", lon, lat)])
    assert report["gates"] == 0
    assert report["gates_unmatched"] == 1
    assert len(edges) == 3
