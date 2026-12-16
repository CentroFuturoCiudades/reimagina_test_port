"""Composite indicators: the normalisation math, the tree as Lyra nodes, and the
tree run over the synthetic snapshot's accessibility and built-form indicators.

The tree tests use their own small tree (composite_test_config.yaml), so they do
not change with the bundled one; the bundled tree is checked to load and to be
wired into the production graph."""

import copy
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from lyra.runtime.local import LocalRunner
from lyra.sdk import PluginDefinition
from shapely.geometry import box

from reimagina_test_port import plugin, snapshot
from reimagina_test_port.common.nodes import geometry_crs
from reimagina_test_port.common.vocabulary import DESTINATION_COVERAGE_M
from reimagina_test_port.indicators.accessibility.nodes import accessibility_metric
from reimagina_test_port.indicators.built_form.nodes import built_form_metrics
from reimagina_test_port.indicators.composites import composite_metric as nodes
from reimagina_test_port.indicators.composites.composite import (
    build_composite,
    normalize_indicators,
    soft_threshold,
    stepped_score,
)
from reimagina_test_port.indicators.population_access.nodes import (
    population_access_metrics,
)
from reimagina_test_port.local import run_snapshot


def test_normalisation():
    """0-100 against fixed goalposts, held within them (the ULI's AMPI)."""
    x = pd.Series([0.25, 0.5, 0.75, 1.5, np.nan])
    goalposts = {"goalposts": {"min": 0, "max": 1}}
    assert normalize_indicators(x, **goalposts).tolist()[:4] == [25, 50, 75, 100]
    assert normalize_indicators(x, polarity="negative", **goalposts).tolist()[:4] == [
        75,
        50,
        25,
        0,
    ]
    assert np.isnan(normalize_indicators(x, **goalposts).iloc[4])
    # A goalpost other than 0: a count from 400 to 2,000 (block perimeter).
    perimeter = {"goalposts": {"min": 400, "max": 2000}, "polarity": "negative"}
    assert normalize_indicators(pd.Series([300.0, 1200.0]), **perimeter).tolist() == [
        100,
        50,
    ]
    with pytest.raises(ValueError, match="needs goalposts"):
        normalize_indicators(x)
    with pytest.raises(ValueError, match="max > min"):
        normalize_indicators(x, goalposts={"min": 1, "max": 1})
    # Closer is better: half at the threshold; not measured stays missing.
    near = soft_threshold(pd.Series([10.0, 0.0, np.nan]), 10)
    assert near.iloc[0] == 0.5 and near.iloc[1] > 0.99 and np.isnan(near.iloc[2])
    steps = stepped_score(pd.Series([3.0, 8.0, 20.0, np.nan]), [[5, 1.0], [10, 0.5]])
    assert steps.tolist()[:3] == [1.0, 0.5, 0.0] and np.isnan(steps.iloc[3])


def test_mazziotta_pareto():
    a, b = pd.Series([40.0, 50.0, np.nan]), pd.Series([60.0, 50.0, 30.0])
    out = build_composite([a, b])
    # mean 50, SD 10: on 0-100 the penalty is 0.6 × 10² / (70 + 0.6 × 50), the
    # 70-130 one (6² / 100) relabelled.
    assert out["penalty"].iloc[0] == pytest.approx(0.6)
    assert out["index"].iloc[0] == pytest.approx(49.4)
    assert out["index"].iloc[1] == 50  # balanced: no penalty
    assert np.isnan(out["index"].iloc[2])  # a child missing, all required
    assert build_composite([a, b], phenomenon="negative")["index"].iloc[0] == (
        pytest.approx(50.6)
    )
    assert build_composite([a, b], min_valid=1)["index"].iloc[2] == 30
    weighted = build_composite([a, b], weights=[3, 1])
    assert weighted["mean"].iloc[0] == pytest.approx(45)
    # A weight of 0 leaves a child out.
    alone = build_composite([a, b], weights=[0, 1])
    assert alone["index"].iloc[0] == 60 and alone["penalty"].iloc[0] == 0


TEST_CONFIG = Path(__file__).with_name("composite_test_config.yaml")
PARAMS = {"snapshot": "synthetic"}


def tree():
    return copy.deepcopy(nodes.load_config(TEST_CONFIG))


def composite_manifests(config):
    return {
        m.name: m
        for m in PluginDefinition(
            metrics=nodes.composite_metrics(snapshot.SnapshotParameters, config)
        ).node_manifests
        if m.name.startswith("reimagina_composite_")
    }


def test_one_node_per_composite_wired_as_the_tree():
    manifests = composite_manifests(tree())
    inputs = {
        name: {k: v.output for k, v in m.inputs.items()}
        for name, m in manifests.items()
    }
    # The tree names no boundary: composites read every block.
    assert inputs == {
        "reimagina_composite_health": {
            "population_access": "reimagina_population_access_blocks",
            "accessibility": "reimagina_accessibility_blocks",
        },
        "reimagina_composite_proximity": {
            "health": "reimagina_composite_health_blocks",
            "population_access": "reimagina_population_access_blocks",
        },
        "reimagina_composite_urban_form": {"built_form": "reimagina_built_form_blocks"},
        "reimagina_composite_index": {
            "proximity": "reimagina_composite_proximity_blocks",
            "urban_form": "reimagina_composite_urban_form_blocks",
        },
    }
    columns = [c.name for c in manifests["reimagina_composite_health"].outputs[
        "reimagina_composite_health_blocks"].columns]  # fmt: skip
    assert columns[3:] == [
        "health_facilities",
        "health_minutes",
        "index",
        "mean",
        "penalty",
        "n",
        "geometry",
    ]


def test_the_bundled_tree_is_in_both_graphs():
    _, names = nodes.composite_outputs()
    expected = {f"reimagina_composite_{name}" for name in names}
    assert expected <= {m.name for m in plugin.create_plugin().node_manifests}
    # The snapshot has no land use, streets, LPUGS land or walkability: the
    # composites of only those go.
    _, kept = nodes.composite_outputs(
        nodes.without_sources(
            nodes.load_config(),
            ("land_use", "streets", "lpugs_land", "walkability_uli"),
        )
    )
    snapshot_names = {m.name for m in plugin.create_snapshot_plugin().node_manifests}
    assert {f"reimagina_composite_{name}" for name in kept} <= snapshot_names
    assert "reimagina_composite_cycling_infrastructure" not in snapshot_names
    # Safety keeps police and fire stations, from population access.
    assert "reimagina_composite_safety" in snapshot_names
    assert "reimagina_composite_index" in snapshot_names


def test_without_sources_prunes_leaves_composites_and_refs():
    config = {
        "element": "blocks",
        "trees": [{
            "name": "index", "min_valid": 2,
            "children": [
                # The ref comes before the composite it reuses.
                {"ref": "streets_only"},
                {"name": "mixed", "min_valid": 2, "children": [
                    leaf("density", "built_form"), leaf("mix", "land_use"),
                ]},
                {"name": "streets_only", "children": [leaf("lit", "streets")]},
            ],
        }],
    }  # fmt: skip
    pruned = nodes.without_sources(config, ("land_use", "streets"))
    index = pruned["trees"][0]
    assert [nodes.child_name(c) for c in index["children"]] == ["mixed"]
    assert index["min_valid"] == 1
    assert index["children"][0]["min_valid"] == 1
    assert [c["name"] for c in index["children"][0]["children"]] == ["density"]
    # The config itself is untouched.
    assert len(config["trees"][0]["children"]) == 3


def leaf(name: str, source: str) -> dict:
    return {"name": name, "source": source}


def test_the_bundled_tree_over_the_synthetic_indicators():
    index = run_snapshot("synthetic", "reimagina_composite_index")[
        "reimagina_composite_index_blocks"
    ]
    assert index["index"].notna().any()


def test_the_tree_over_the_synthetic_indicators():
    runner = snapshot_runner(tree())

    def run(name):
        return (
            runner.run(name, parameters=PARAMS).tables[f"{name}_blocks"].set_index("id")
        )

    index = run("reimagina_composite_index")
    proximity = run("reimagina_composite_proximity")
    health = run("reimagina_composite_health")
    access = run("reimagina_population_access")
    # A leaf: the indicator, transformed and normalised as the tree says.
    clinic = normalize_indicators(
        access["distance_m_health"].reindex(health.index),
        transform={"soft_threshold": 300},
        goalposts={"min": 0, "max": 1},
    )
    assert health["health_facilities"].tolist() == pytest.approx(
        clinic.tolist(), nan_ok=True
    )
    # A parent reads its child composite's index.
    assert proximity["health"].tolist() == pytest.approx(
        health["index"].tolist(), nan_ok=True
    )
    expected = build_composite([index["proximity"], index["urban_form"]], min_valid=1)[
        "index"
    ]
    assert index["index"].tolist() == pytest.approx(expected.tolist(), nan_ok=True)
    # A block without residents has no distances and no homes: no index.
    empty = index.loc["block-empty"]
    assert np.isnan(empty["urban_form"]) and np.isnan(empty["proximity"])
    assert empty["n"] == 0 and np.isnan(empty["index"])
    assert index["index"].dropna().between(0, 100).all()


def test_the_user_weighs_the_domains():
    """domain_weights weigh the index's children (0-3, 1 by default; 0 leaves
    one out); the other composites don't take them."""
    runner = snapshot_runner(tree())

    def index(**weights):
        parameters = PARAMS | ({"domain_weights": weights} if weights else {})
        return (
            runner.run("reimagina_composite_index", parameters=parameters)
            .tables["reimagina_composite_index_blocks"]
            .set_index("id")
        )

    equal = index()
    both = equal[["proximity", "urban_form"]].dropna()
    assert len(both)
    assert index(proximity=1, urban_form=1)["index"].tolist() == pytest.approx(
        equal["index"].tolist(), nan_ok=True
    )
    # Only the ratios matter.
    assert index(proximity=3, urban_form=3)["index"].tolist() == pytest.approx(
        equal["index"].tolist(), nan_ok=True
    )
    off = index(proximity=0)
    assert off.loc[both.index, "index"].tolist() == pytest.approx(
        both["urban_form"].tolist()
    )
    doubled = index(urban_form=2).loc[both.index]
    expected = build_composite(
        [both["proximity"], both["urban_form"]], weights=[1, 2], min_valid=1
    )["index"]
    assert doubled["index"].tolist() == pytest.approx(expected.tolist())
    for wrong in ({"proximity": 4}, {"proximity": -1}, {"health": 1},
                  {"proximity": 0, "urban_form": 0}):  # fmt: skip
        with pytest.raises(Exception, match="domain_weights"):
            runner.run(
                "reimagina_composite_index",
                parameters=PARAMS | {"domain_weights": wrong},
            )
    manifests = composite_manifests(tree())
    schema = manifests["reimagina_composite_index"].parameters_schema
    assert "domain_weights" in str(schema)
    assert "domain_weights" not in str(
        manifests["reimagina_composite_health"].parameters_schema
    )


def health(config):
    return config["trees"][0]["children"][0]["children"][0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(element="streets"), "element must be one of"),
        (lambda c: health(c)["children"][0].update(source="osm"), "source must be one of"),
        (lambda c: health(c)["children"][1].update(variable="lighting_score"),
         "accessibility has no column 'lighting_score'"),
        (lambda c: health(c)["children"][0].pop("goalposts"), "needs goalposts"),
        (lambda c: health(c)["children"][0].update(transform={"radius": 5}),
         "transform needs"),
        (lambda c: health(c)["children"][1].update(name="health_facilities"), "name repeated"),
        (lambda c: health(c)["children"][1].update(name="mean"), "name reserved"),
        (lambda c: health(c)["children"][0].update(polarty="negative"),
         r"unknown keys \['polarty'\]"),
        (lambda c: health(c).update(min_valid=3), "min_valid must be"),
        (lambda c: health(c).update(children=[]), "a composite needs children"),
        (lambda c: health(c).update(phenomenon="neutral"), "phenomenon must be"),
        (lambda c: health(c)["children"][0].update(reference=0.5),
         r"unknown keys \['reference'\]"),
        (lambda c: health(c)["children"][0].update(polarity="up"),
         "polarity must be"),
    ],
)  # fmt: skip
def test_config_errors_name_the_node(change, message):
    config = tree()
    change(config)
    with pytest.raises(nodes.CompositeConfigError, match=message):
        nodes.composite_metrics(snapshot.SnapshotParameters, config)


# ---------------------------------------------------------------- a DAG of composites

LEAF = {"source": "accessibility", "transform": {"soft_threshold": 15},
        "goalposts": {"min": 0, "max": 1}}  # fmt: skip


def dag():
    """The test tree, and a second index reusing its health composite."""
    config = tree()
    config["trees"].append(
        {"name": "care", "children": [
            {"ref": "health", "weight": 2},
            {"name": "school", "variable": "distance_to_primary_education", **LEAF},
        ]}
    )  # fmt: skip
    return config


def test_a_composite_reused_by_two_indices():
    config = dag()
    _, order, _ = nodes.check_tree(config)
    names = [n["name"] for n in order]
    assert names.count("health") == 1  # computed once
    assert names.index("health") < names.index("care")
    assert names.index("health") < names.index("proximity")
    manifests = {
        m.name: m for m in PluginDefinition(
            metrics=nodes.composite_metrics(snapshot.SnapshotParameters, config)
        ).node_manifests
    }  # fmt: skip
    care = {
        k: v.output for k, v in manifests["reimagina_composite_care"].inputs.items()
    }
    assert care == {
        "health": "reimagina_composite_health_blocks",
        "accessibility": "reimagina_accessibility_blocks",
    }
    runner = snapshot_runner(config)
    params = PARAMS
    out = runner.run("reimagina_composite_care", parameters=params).tables[
        "reimagina_composite_care_blocks"
    ]
    health_index = (
        runner.run("reimagina_composite_health", parameters=params)
        .tables["reimagina_composite_health_blocks"]
        .set_index("id")["index"]
    )
    out = out.set_index("id")
    assert out["health"].tolist() == pytest.approx(
        health_index.reindex(out.index).tolist(), nan_ok=True
    )
    expected = build_composite([out["health"], out["school"]], weights=[2, 1])["index"]
    assert out["index"].tolist() == pytest.approx(expected.tolist(), nan_ok=True)


def test_a_flattened_composite_combines_its_childrens_leaves():
    config = dag()
    config["trees"][1]["flatten"] = True  # care: ref health (weight 2), school
    runner = snapshot_runner(config)
    care = (
        runner.run("reimagina_composite_care", parameters=PARAMS)
        .tables["reimagina_composite_care_blocks"]
        .set_index("id")
    )
    health_table = (
        runner.run("reimagina_composite_health", parameters=PARAMS)
        .tables["reimagina_composite_health_blocks"]
        .set_index("id")
        .reindex(care.index)
    )
    # The child's column is still its index, to show it.
    assert care["health"].tolist() == pytest.approx(
        health_table["index"].tolist(), nan_ok=True
    )
    # The index: health's leaves, sharing its weight 2 as their own weights say,
    # and school, with one penalty over them all.
    leaves = health(config)["children"]
    total = sum(float(leaf.get("weight", 1)) for leaf in leaves)
    expected = build_composite(
        [health_table[leaf["name"]] for leaf in leaves] + [care["school"]],
        weights=[2 * float(leaf.get("weight", 1)) / total for leaf in leaves] + [1],
    )
    assert care["index"].tolist() == pytest.approx(
        expected["index"].tolist(), nan_ok=True
    )
    assert care["n"].max() == len(leaves) + 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["trees"][1]["children"][0].update(ref="welfare"),
         "no composite named 'welfare'"),
        (lambda c: c["trees"][1]["children"][0].update(phenomenon="negative"),
         "a ref only takes a weight"),
        (lambda c: c["trees"][1]["children"].append({"ref": "health"}), "a child appears twice"),
        (lambda c: c["trees"][1].update(weight=2), "a tree's root has no parent"),
        (lambda c: health(c)["children"].append({"ref": "care"}),
         "health > care > health: a cycle"),
        (lambda c: c.update(name="index"), r"unknown keys \['name'\]"),
        (lambda c: c.update(trees=[]), "trees must list"),
        (lambda c: c["trees"].append({"name": "lone", "source": "accessibility"}),
         "a tree's root must be a composite"),
        (lambda c: c["trees"][1].update(flatten="yes"), "flatten must be true or false"),
        (lambda c: c["trees"][0].update(flatten=True),
         "index > proximity: a flattened composite's children must have only leaves"),
    ],
)  # fmt: skip
def test_dag_errors(change, message):
    config = dag()
    change(config)
    with pytest.raises(nodes.CompositeConfigError, match=message):
        nodes.check_tree(config)


def test_errors_say_where():
    config = tree()
    health(config)["children"][0].update(source="osm")
    with pytest.raises(
        nodes.CompositeConfigError,
        match="index > proximity > health > health_facilities",
    ):
        nodes.check_tree(config)


# ---------------------------------------------------------------- boundary


def snapshot_runner(config):
    """The snapshot graph with the composites of ``config``."""
    with geometry_crs(snapshot.CRS):
        definition = PluginDefinition(
            metrics=[
                snapshot.prepared_snapshot,
                snapshot.prepared_accessibility,
                *built_form_metrics(
                    snapshot.SnapshotParameters, "reimagina_prepared_lots",
                    "reimagina_prepared_blocks",
                ),
                accessibility_metric(
                    snapshot.SnapshotParameters, "reimagina_prepared_pois",
                    "reimagina_prepared_network_nodes", "reimagina_prepared_network_edges",
                ),
                *population_access_metrics(
                    snapshot.SnapshotParameters, "reimagina_prepared_lots",
                    "reimagina_prepared_pois", "reimagina_prepared_network_nodes",
                    "reimagina_prepared_network_edges", lambda: DESTINATION_COVERAGE_M,
                ),
                *nodes.composite_metrics(snapshot.SnapshotParameters, config),
            ]
        )  # fmt: skip
    return LocalRunner.from_definitions({"composites": definition})


def test_a_boundary_keeps_the_blocks_inside_it(tmp_path):
    # Two polygons in UTM, the synthetic blocks' CRS: z and a inside, block-empty
    # (y >= 3,610,200) out. Merged and read with the file's own CRS.
    path = tmp_path / "city.parquet"
    gpd.GeoDataFrame(
        geometry=[
            box(639900, 3609900, 640500, 3610095),
            box(639900, 3610095, 640500, 3610195),
        ],
        crs=32611,
    ).to_parquet(path)
    config = tree() | {"boundary": str(path)}
    runner = snapshot_runner(config)
    index = runner.run(
        "reimagina_composite_index", parameters={"snapshot": "synthetic"}
    ).tables
    assert sorted(index["reimagina_composite_index_blocks"]["id"]) == [
        "block-a",
        "block-z",
    ]
    manifests = {
        m.name: m for m in PluginDefinition(
            metrics=nodes.composite_metrics(snapshot.SnapshotParameters, config)
        ).node_manifests
    }  # fmt: skip
    for name, manifest in manifests.items():
        if name != nodes.BOUNDARY:
            assert manifest.inputs["boundary"].output == nodes.BOUNDARY
    boundary = nodes.read_boundary(str(path))
    assert len(boundary) == 1 and boundary.crs == "EPSG:4326"


def test_a_boundary_that_cannot_be_read(tmp_path):
    pd.DataFrame({"geometry": [box(0, 0, 1, 1).wkb]}).to_parquet(
        tmp_path / "plain.parquet"
    )
    for uri in (str(tmp_path / "plain.parquet"), str(tmp_path / "missing.parquet")):
        runner = snapshot_runner(tree() | {"boundary": uri})
        with pytest.raises(Exception, match="reimagina_composite_boundary"):
            runner.run(
                "reimagina_composite_index", parameters={"snapshot": "synthetic"}
            )
    with pytest.raises(nodes.CompositeConfigError, match="boundary must be"):
        nodes.check_tree(tree() | {"boundary": 3})


# ---------------------------------------------------------------- writing


def test_composites_written_as_one_value_per_element():
    from reimagina_test_port.scenario import nodes as scenario_nodes
    from reimagina_test_port.scenario.writer import long_values

    health = pd.DataFrame(
        {"id": ["a", "b"], "parent_id": None, "index": [101.5, 98.25]}
    )
    index = pd.DataFrame({"id": ["b", "c"], "parent_id": None, "index": [97.0, np.nan]})
    table = scenario_nodes.composite_values({"health": health, "index": index})
    assert list(table["id"]) == ["a", "b", "c"]
    assert table["composite_health"].tolist()[:2] == [101.5, 98.25]
    assert np.isnan(table["composite_health"].iloc[2])
    assert table["composite_index"].tolist()[1] == 97.0
    keys = {"composite_health": "number", "composite_index": "number"}
    values = long_values(table, "block", keys)
    # Every element and key, missing ones as None so stale values are cleared.
    assert len(values) == 6 and set(values["element_type"]) == {"block"}


def test_the_write_reads_every_composite():
    manifests = {m.name: m for m in plugin.create_plugin().node_manifests}
    write = manifests["reimagina_scenario_composites"].inputs
    _, names = nodes.composite_outputs()
    assert {k: v.output for k, v in write.items()} == {
        f"composite_{name}": f"reimagina_composite_{name}_blocks" for name in names
    }
    assert "composites" in manifests["reimagina_scenario_write"].inputs


def test_a_baseline_registers_the_composite_keys():
    from reimagina_test_port.ingestion import catalogs

    rows = {(row[0], row[1]): row for row in catalogs.indicator_rows()}
    _, names = nodes.composite_outputs()
    for name in names:
        *_, unit, value_type, job = rows[("block", f"composite_{name}")]
        assert (unit, value_type, job) == ("score", "number", "composites")
    assert ("lot", "composite_index") not in rows  # the tree's element only


def test_catalog_rows_and_inputs_come_from_the_tree():
    from reimagina_test_port.indicators.composites import catalog

    config = tree()
    health(config)["label"] = "Salud"
    health(config)["children"].append(
        {"name": "clinic_pct", "source": "population_access",
         "variable": "share_with_access_health",
         "goalposts": {"min": 0, "max": 1}}
    )  # fmt: skip
    rows = {row[1]: row for row in catalog.catalog_rows(config)}
    assert rows["composite_health"] == (
        "block", "composite_health", "Salud", "score", "number", "composites"
    )  # fmt: skip
    assert rows["composite_index"][2] == "Indice compuesto index"
    inputs = catalog.input_pairs(config)
    health_inputs = [
        key for _, composite, key in inputs if composite == "composite_health"
    ]
    # A share reads its count and the residents; a composite reads its children.
    assert health_inputs == [
        "distance_m_health", "distance_to_health",
        "population_with_access_health", "population",
    ]  # fmt: skip
    assert ("block", "composite_index", "composite_proximity") in inputs
    assert len(inputs) == len(set(inputs))


def test_the_bundled_tree_has_a_label_per_composite():
    from reimagina_test_port.indicators.composites import catalog

    assert all(
        not row[2].startswith("Indice compuesto") for row in catalog.catalog_rows()
    )
