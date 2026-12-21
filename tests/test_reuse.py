"""Lyra reuses a metric's result when nothing it declares has changed. A metric that
reads live data or writes the database must never be reused: a job that "finishes" from
the cache would not have written anything."""

import os
import subprocess
import sys

import pandera.pandas as pa
import pytest
from lyra.contracts.plugins import PluginInfo
from lyra.runtime.local import LocalRunner
from lyra.sdk import MetricParameters, Origin, PluginDefinition, metric

from reimagina_test_port import plugin
from reimagina_test_port.common.nodes import table_schema

# Nodes that write the database (or the lake) from inside the metric.
WRITERS = {
    "reimagina_baseline_write",
    "reimagina_baseline_append",
    "reimagina_street_network_write",
    "reimagina_scenario_write",
    "reimagina_scenario_composite_calibration_write",
    "reimagina_baseline_load",
    "reimagina_child_load",
}
# Nodes that read live data: Postgres, the lake or local files. The scenario's
# readers are not here: they are reused while their data's revision is the same
# (``SCENARIO_READERS``).
SOURCES = {
    "reimagina_scenario_revisions",
    "reimagina_baseline",
    "reimagina_baseline_streets",
    "reimagina_baseline_transit_stops",
    "reimagina_street_network",
    "reimagina_prepared_snapshot",
    "reimagina_prepared_accessibility",
    "reimagina_load_plan",
}

SCENARIO_READERS = {
    "reimagina_scenario_lot_geometry": "lots_revision",
    "reimagina_scenario_lot_attributes": "lot_attributes_revision",
    "reimagina_scenario_blocks": "blocks_revision",
    "reimagina_scenario_pois": "pois_revision",
    "reimagina_road_network": "network_revision",
    "reimagina_scenario_rights_of_way": "rights_of_way_revision",
}


def manifest_nodes(definition: PluginDefinition) -> dict[str, dict]:
    manifest = definition.manifest(
        plugin=PluginInfo(name="reimagina-test-port", version="0.1.0"),
        factory="reimagina_test_port.plugin:create_plugin",
    ).model_dump(mode="json")
    return {node["name"]: node for node in manifest["nodes"]}


@pytest.fixture(
    scope="module",
    params=["production", "snapshot"],
)
def nodes(request):
    make = {
        "production": plugin.create_plugin,
        "snapshot": plugin.create_snapshot_plugin,
    }[request.param]
    return manifest_nodes(make())


def test_every_metric_declares_its_code_revision(nodes):
    assert nodes
    assert {n for n, node in nodes.items() if node["code_revision"] is None} == set()
    assert {node["code_revision"] for node in nodes.values()} == {"1"}


def unversioned(name: str, nodes: dict[str, dict]) -> bool:
    """Whether ``name`` or a node it reads declares an origin with no revision: Lyra
    then runs it again in every job."""
    node = nodes[name]
    if any(origin["revision"] is None for origin in node["origins"]):
        return True
    producers = {i["producer"] for i in node["inputs"].values() if i.get("producer")}
    return any(unversioned(p, nodes) for p in producers if p in nodes)


def test_live_sources_and_writers_are_never_reused(nodes):
    for name in SOURCES & set(nodes):
        origins = nodes[name]["origins"]
        assert origins, f"{name} declares no origin: Lyra would reuse its result"
        assert any(origin["revision"] is None for origin in origins), name
    for name in WRITERS & set(nodes):
        assert unversioned(name, nodes), f"Lyra would reuse {name}: it would not write"


def test_scenario_readers_are_versioned_by_their_revision():
    """Each reader takes its group's revision. It is optional, for callers that do
    not know it, and has no fixed default, which Lyra would reuse forever."""
    nodes = manifest_nodes(plugin.create_plugin())
    for name, field in SCENARIO_READERS.items():
        schema = nodes[name]["parameters_schema"]
        assert field in schema["properties"], name
        assert field not in schema.get("required", []), name
        assert "default" not in schema["properties"][field], name


def test_only_an_unversioned_origin_makes_a_metric_run_every_time():
    """The mechanism the declarations above rely on: run twice, a metric whose origin
    has no revision writes both times; one with a revision, or with no origins, is
    reused the second time."""
    written = []

    class Parameters(MetricParameters):
        pass

    def writer(name, origins):
        @metric(
            name=name,
            code_revision="1",
            origins=origins,
            description="Appends to a list, as a metric that writes a database does.",
            outputs={
                f"{name}_out": table_schema(
                    columns=[
                        pa.Column(
                            "int64",
                            name="n",
                            description="Calls so far.",
                            metadata={"unit": None},
                        )
                    ]
                )
            },
        )
        def handler(parameters: Parameters):
            import pandas as pd

            written.append(name)
            return pd.DataFrame({"n": [len(written)]})

        return handler

    definition = PluginDefinition(
        metrics=[
            writer("unversioned_write", (Origin(id="db"),)),
            writer("versioned_write", (Origin(id="db", revision="1"),)),
            writer("no_origins_write", ()),
        ]
    )
    runner = LocalRunner.from_definitions({"reuse": definition})
    for _ in range(2):
        for name in ("unversioned_write", "versioned_write", "no_origins_write"):
            runner.run(name, parameters={})
    # The unversioned origin writes both times; the others are reused the second.
    assert written.count("unversioned_write") == 2
    assert written.count("versioned_write") == 1
    assert written.count("no_origins_write") == 1


def test_the_manifest_does_not_depend_on_the_hash_seed():
    """Lyra keeps a node's origins in a set: with two the manifest came out in another
    order on each run and its freshness test failed at random."""
    code = (
        "import json;"
        "from lyra.contracts.plugins import PluginInfo;"
        "from reimagina_test_port import plugin;"
        "m=plugin.create_plugin().manifest(plugin=PluginInfo(name='x',version='0'),"
        "factory='a:b').model_dump(mode='json');"
        "print(json.dumps(m))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3", "4")
    }
    assert len(outputs) == 1
