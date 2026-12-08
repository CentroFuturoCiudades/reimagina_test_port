"""Exercise Lyra's public result encoding of the plugin's outputs, offline.

Lyra's Python client now fetches Arrow tables from a running API; its submission,
polling and downloads are Lyra's to test. Here: the outputs' public JSON (WGS84
GeoJSON) decodes back to the same tables, and the manifest keeps their units."""

import json

import geopandas as gpd
import pytest
from geopandas.testing import assert_geodataframe_equal
from lyra.contracts.plugins import MetricManifest, PluginInfo
from lyra.data.results import serialize_outputs

from reimagina_test_port.local import run_snapshot
from reimagina_test_port.plugin import create_snapshot_plugin


@pytest.mark.parametrize("empty", [False, True])
def test_public_encoding_round_trip(empty):
    metric = "reimagina_built_form"
    tables = run_snapshot("synthetic")
    if empty:
        tables = {key: table.iloc[:0] for key, table in tables.items()}
    outputs = json.loads(json.dumps(serialize_outputs(metric, tables)))
    assert outputs.keys() == tables.keys()
    for name, collection in outputs.items():
        assert collection["type"] == "FeatureCollection"
        expected = tables[name].to_crs(4326).reset_index(drop=True)
        decoded = gpd.GeoDataFrame.from_features(collection["features"], crs=4326)
        assert len(decoded) == len(expected)
        if empty:
            continue
        assert decoded.id.tolist() == expected.id.tolist()
        types = {key: expected[key].dtype for key in expected if key != "geometry"}
        assert_geodataframe_equal(
            decoded[expected.columns].astype(types),
            expected,
            check_dtype=False,
            check_less_precise=True,
        )
    manifest = create_snapshot_plugin().manifest(
        plugin=PluginInfo(name="reimagina-test-port", version="0.1.0"),
        factory="reimagina_test_port.plugin:create_snapshot_plugin",
    )
    contract = next(node for node in manifest.nodes if node.name == metric)
    assert isinstance(contract, MetricManifest)
    for output in contract.outputs.values():
        density = next(column for column in output.columns if column.name == "density")
        assert density.unit is None
        assert "viv/ha" in density.description
