"""Revisions by group of scenario data: each node of the scenario graph takes
exactly the revisions of the groups it reads, itself or through its inputs, so
that Lyra computes again only what depends on a group that changed."""

import pandas as pd
import pytest

from reimagina_test_port import plugin
from reimagina_test_port.scenario import revisions

READERS = {
    "reimagina_scenario_lot_geometry": {"lots"},
    "reimagina_scenario_lot_attributes": {"lot_attributes"},
    "reimagina_scenario_blocks": {"blocks"},
    "reimagina_scenario_pois": {"pois"},
    "reimagina_scenario_rights_of_way": {"rights_of_way"},
    "reimagina_road_network": {"network", "rights_of_way", "accesses"},
}
INGESTION = ("reimagina_baseline", "reimagina_street_network")


def scenario_graph() -> dict:
    """Each node of the scenario graph: its producers and revision fields."""
    graph = {}
    for manifest in plugin.create_plugin().node_manifests:
        if manifest.name.startswith(INGESTION):
            continue
        fields = set(manifest.parameters_schema.get("properties", {}))
        graph[manifest.name] = (
            {dependency.producer for dependency in manifest.inputs.values()},
            {f for f in fields if f.endswith("_revision")},
        )
    return graph


def test_each_node_takes_the_revisions_of_what_it_reads():
    graph = scenario_graph()
    groups: dict[str, set[str]] = {}

    def reads(name: str) -> set[str]:
        if name not in groups:
            producers, _ = graph[name]
            groups[name] = set(READERS.get(name, set())).union(
                *(reads(producer) for producer in producers)
            )
        return groups[name]

    for name, (_, fields) in graph.items():
        if name == "reimagina_scenario_revisions":
            assert fields == set()
        else:
            assert fields == set(revisions.fields_of(reads(name))), name


def test_a_lot_attribute_leaves_distances_and_streets_alone():
    graph = scenario_graph()
    depends = {name: fields for name, (_, fields) in graph.items()}
    attributes = revisions.field("lot_attributes")
    # What an edit of a lot's attributes computes again, and what it reuses.
    assert attributes in depends["reimagina_built_form"]
    assert attributes in depends["reimagina_composite_index"]
    for reused in (
        "reimagina_lot_entries",
        "reimagina_nearest_poi_distance",
        "reimagina_streets",
        "reimagina_composite_pedestrian_infrastructure",
    ):
        assert attributes not in depends[reused], reused


def test_revisions_change_only_with_their_group():
    states = [
        ("lot", "f", 1, "2026-12-01", 0, "2026-11-01"),
        ("lot", "b", 10, "2026-12-01", 0, "2026-11-01"),
        ("block", "b", 2, "2026-12-01", 0, "2026-11-01"),
        ("amenity", "b", 3, "2026-12-01", 0, "2026-11-01"),
    ]
    values = [("lot", "f", 8, "2026-12-01"), ("lot", "b", 80, "2026-12-01")]
    catalog = (5, "2026-12-01", 5)

    def changed(**edits):
        args = {
            "scenario_id": "f", "baseline_id": "b", "states": states,
            "values": values, "catalog": catalog, "network_uri": "az://n.h5",
        }  # fmt: skip
        before = revisions.revisions_from(**args)
        after = revisions.revisions_from(**(args | edits))
        return {k for k in before if before[k] != after[k]}

    before = revisions.revisions_from("f", "b", states, values, catalog, "az://n.h5")
    assert set(before) == set(revisions.fields_of(revisions.GROUPS))
    # The fork's own lot values, the baseline's, a poi_catalog rule.
    assert changed(values=[("lot", "f", 9, "2026-12-02"), values[1]]) == {
        "lot_attributes_revision"
    }
    assert changed(values=[values[0], ("lot", "b", 81, "2026-12-02")]) == {
        "lot_attributes_revision"
    }
    assert changed(catalog=(5, "2026-12-02", 4)) == {"pois_revision"}
    assert changed(network_uri="az://m.h5") == {"network_revision"}
    # An access, or the neighborhood it belongs to, changes the road network.
    for element_type in ("gate", "neighborhood"):
        added = (element_type, "f", 1, "2026-12-02", 0, "2026-12-02")
        assert changed(states=[*states, added]) == {"accesses_revision"}


def test_revisions_table_round_trips():
    table = pd.DataFrame(
        {"parameter": ["lots_revision", "pois_revision"], "revision": ["a", "b"]}
    )
    assert revisions.as_parameters(table) == {
        "lots_revision": "a",
        "pois_revision": "b",
    }


def test_unknown_node_needs_groups():
    with pytest.raises(KeyError, match="NODE_GROUPS"):
        revisions.groups_of("reimagina_unknown")
