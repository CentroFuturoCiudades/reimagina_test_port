"""Scenario datasets and the indicator writer against PostGIS (minimal EAV schema).

REIMAGINA_TEST_DSN points to a server where the user may create databases; each
test creates and drops its own. See docs/verification.md for the container.
"""

import importlib.util
import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import geopandas as gpd
import numpy as np
import pandas as pd
import psycopg
import pytest
from lyra.contracts.errors import MetricInputError
from lyra.runtime.execution import GraphExecutionError
from lyra.runtime.invocation import BoundPlugin
from lyra.runtime.local import LocalRunner
from package_fixtures import added_uuid, write_manifest
from psycopg import conninfo, sql
from shapely.geometry import LineString, Point, box
from test_catalogs import build as build_package
from test_catalogs import changes_folder

from reimagina_test_port import plugin
from reimagina_test_port.catalogs import lyra_adapter, package_cache
from reimagina_test_port.catalogs.apply import apply_changes
from reimagina_test_port.catalogs.changes import ChangeError
from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.catalogs.ids import element_uuid
from reimagina_test_port.catalogs.package import read_package
from reimagina_test_port.common import lake, schema
from reimagina_test_port.common.rules import LAND_USES
from reimagina_test_port.indicators.accessibility import model as accessibility
from reimagina_test_port.indicators.accessibility import nodes as accessibility_nodes
from reimagina_test_port.indicators.composites import catalog as composite_catalog
from reimagina_test_port.indicators.land_use import calculation as land_use_calculation
from reimagina_test_port.indicators.population_access import (
    nodes as population_access_nodes,
)
from reimagina_test_port.indicators.public_space import (
    calculation as public_space_calculation,
)
from reimagina_test_port.indicators.streets import calculation as streets_calculation
from reimagina_test_port.indicators.walkability import (
    calculation as walkability_calculation,
)
from reimagina_test_port.ingestion import (
    baseline_writer,
    catalogs,
    child_writer,
    load_job,
)
from reimagina_test_port.ingestion import nodes as ingestion_nodes
from reimagina_test_port.scenario import contract, revisions, writer
from reimagina_test_port.scenario import nodes as scenario_nodes
from reimagina_test_port.scenario import source as scenario
from reimagina_test_port.scenario.revisions import revision_parameters

pytestmark = pytest.mark.postgis
ROOT = Path(__file__).resolve().parents[1]

BASELINE = "10000000-0000-0000-0000-000000000000"
FORK = "20000000-0000-0000-0000-000000000000"
PROJECT = "30000000-0000-0000-0000-000000000000"
BLOCK = "a0000000-0000-0000-0000-000000000001"
BLOCK_2 = "a0000000-0000-0000-0000-000000000002"
HOUSE = "b0000000-0000-0000-0000-000000000001"
SHOP = "b0000000-0000-0000-0000-000000000002"
FLATS = "b0000000-0000-0000-0000-000000000003"
NEW = "b0000000-0000-0000-0000-000000000004"
GONE = "b0000000-0000-0000-0000-000000000005"
CLINIC = "f0000000-0000-0000-0000-000000000001"
PHARMACY = "f0000000-0000-0000-0000-000000000002"
PARK = "f0000000-0000-0000-0000-000000000003"
GROCERY = "f0000000-0000-0000-0000-000000000004"
GROCERY_2 = "f0000000-0000-0000-0000-000000000005"
BAKERY = "f0000000-0000-0000-0000-000000000006"
SQUARE = "POLYGON((0 0, 0 0.001, 0.001 0.001, 0.001 0, 0 0))"
SMALL = "POLYGON((0 0, 0 0.0001, 0.0001 0.0001, 0.0001 0, 0 0))"

# Columns the dataset reads, with the API's types (alembic, dev).
SCHEMA_DDL = """
CREATE EXTENSION postgis;
CREATE SCHEMA reimagina_urbano;
SET search_path = reimagina_urbano, public;
CREATE TYPE element_type AS ENUM (
    'block', 'lot', 'building', 'tree', 'amenity', 'establishment', 'right_of_way',
    'bus_stop', 'station'
);
CREATE TYPE attribute_value_type AS ENUM ('number', 'integer', 'text', 'enum', 'json');
CREATE TABLE projects (id uuid PRIMARY KEY, road_network_uri text);
CREATE TABLE scenarios (
    id uuid PRIMARY KEY,
    project_id uuid REFERENCES projects (id),
    parent_scenario_id uuid REFERENCES scenarios (id),
    deleted_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT '2000-01-01'
);
CREATE TABLE elements (
    id uuid PRIMARY KEY,
    parent_element_id uuid REFERENCES elements (id),
    type element_type NOT NULL,
    origin_scenario_id uuid,
    source_record_ref text,
    deleted_at timestamptz,
    created_at timestamptz DEFAULT now(),
    updated_at timestamptz DEFAULT now()
);
CREATE TABLE element_state (
    scenario_id uuid NOT NULL REFERENCES scenarios (id),
    element_id uuid NOT NULL REFERENCES elements (id),
    parent_element_id uuid REFERENCES elements (id),
    geometry geometry(Geometry, 4326) NOT NULL,
    deleted_at timestamptz,
    created_at timestamptz DEFAULT now(),
    updated_at timestamptz DEFAULT now(),
    PRIMARY KEY (scenario_id, element_id)
);
CREATE TABLE intervention (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    scenario_id uuid NOT NULL REFERENCES scenarios (id) ON DELETE CASCADE,
    element_id uuid NOT NULL REFERENCES elements (id) ON DELETE CASCADE,
    operation text NOT NULL,
    attribute_delta jsonb DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT NOW(),
    updated_at timestamptz NOT NULL DEFAULT NOW(),
    deleted_at timestamptz
);
CREATE TABLE attribute_catalog (
    id serial PRIMARY KEY,
    element_type element_type NOT NULL,
    key text NOT NULL,
    value_type attribute_value_type NOT NULL,
    enum_values text[],
    unit text,
    applies_when jsonb,
    status text NOT NULL DEFAULT 'active',
    UNIQUE (element_type, key)
);
CREATE TABLE element_state_attribute_value (
    scenario_id uuid NOT NULL,
    element_id uuid NOT NULL,
    attribute_id integer NOT NULL REFERENCES attribute_catalog (id),
    value_num double precision,
    value_text text,
    value_json jsonb,
    created_at timestamptz DEFAULT now(),
    updated_at timestamptz DEFAULT now(),
    PRIMARY KEY (scenario_id, element_id, attribute_id),
    FOREIGN KEY (scenario_id, element_id)
        REFERENCES element_state (scenario_id, element_id)
);
CREATE TYPE indicator_catalog_status AS ENUM ('active', 'deprecated', 'suspended');
CREATE TYPE indicator_scope AS ENUM ('diagnostic', 'scenario');
CREATE TABLE job_run (
    id uuid PRIMARY KEY,
    scenario_id uuid,
    execution_name text,
    job_name text,
    status text,
    start_time timestamptz,
    end_time timestamptz,
    deleted_at timestamptz
);
CREATE TABLE indicator_catalog (
    id serial PRIMARY KEY,
    element_type element_type NOT NULL,
    key text NOT NULL,
    name text NOT NULL,
    unit text,
    value_type attribute_value_type NOT NULL,
    scope indicator_scope NOT NULL,
    job_code text,
    status indicator_catalog_status NOT NULL DEFAULT 'active',
    UNIQUE (element_type, key)
);
CREATE TABLE indicator_input (
    id serial PRIMARY KEY,
    indicator_id integer NOT NULL REFERENCES indicator_catalog (id),
    input_attribute_id integer,
    input_indicator_id integer REFERENCES indicator_catalog (id),
    external_source text
);
CREATE TABLE element_state_indicator_value (
    scenario_id uuid NOT NULL REFERENCES scenarios (id),
    element_id uuid NOT NULL REFERENCES elements (id),
    indicator_id integer NOT NULL REFERENCES indicator_catalog (id),
    value_num double precision,
    value_text text,
    job_run_id uuid REFERENCES job_run (id),
    computed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT NOW(),
    updated_at timestamptz NOT NULL DEFAULT NOW(),
    PRIMARY KEY (scenario_id, element_id, indicator_id)
);
CREATE TABLE scenario_file (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    scenario_id uuid NOT NULL REFERENCES scenarios (id) ON DELETE CASCADE,
    kind text NOT NULL,
    uri text NOT NULL,
    content_hash text,
    job_run_id uuid REFERENCES job_run (id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT NOW(),
    updated_at timestamptz NOT NULL DEFAULT NOW(),
    UNIQUE (scenario_id, kind)
);
INSERT INTO attribute_catalog (element_type, key, value_type) VALUES
    ('lot', 'land_use', 'enum'), ('lot', 'cos', 'number'),
    ('lot', 'num_levels', 'integer'), ('lot', 'area', 'number'),
    ('lot', 'housing.unit_size_m2', 'number'),
    ('lot', 'housing.people_per_household', 'number'),
    ('lot', 'occupancy_rate', 'number'),
    ('lot', 'commerce_type', 'text'), ('block', 'vivtot', 'number'),
    ('block', 'housing.people_per_household', 'number'),
    ('amenity', 'category', 'enum'), ('amenity', 'scian_code', 'text'),
    ('establishment', 'category', 'enum'), ('establishment', 'scian_code', 'text'),
    ('right_of_way', 'major_road', 'number');
-- As dev's tr_update_element_state*: an update stamps updated_at.
CREATE FUNCTION fn_update_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN NEW.updated_at = clock_timestamp(); RETURN NEW; END $$;
CREATE TRIGGER tr_update_element_state BEFORE UPDATE ON element_state
    FOR EACH ROW EXECUTE FUNCTION fn_update_at();
CREATE TRIGGER tr_update_element_state_attribute_value
    BEFORE UPDATE ON element_state_attribute_value
    FOR EACH ROW EXECUTE FUNCTION fn_update_at();
CREATE TABLE poi_catalog (
    poi_type text PRIMARY KEY,
    rule_criteria jsonb NOT NULL,
    params jsonb NOT NULL DEFAULT '{}',
    status text NOT NULL DEFAULT 'active',
    updated_at timestamptz DEFAULT now()
);
-- Rules as the API's poi_catalog by category; "park" is active but has no
-- accessibility outputs, "care" is inactive.
INSERT INTO poi_catalog (poi_type, rule_criteria, status) VALUES
    ('health', '{"any": [{"type": "amenity", "category": {"in": ["health_center",
        "clinic", "hospital"]}},
        {"type": "establishment", "category": "pharmacy"}]}', 'active'),
    ('establishment', '{"type": "establishment"}', 'active'),
    ('public_space', '{"type": "amenity", "category": "park"}', 'active'),
    ('convenience_store', '{"type": "establishment", "category":
        "convenience_store"}', 'active'),
    ('park', '{"type": "amenity", "category": "park"}', 'active'),
    ('care', '{"type": "amenity", "category": "daycare"}', 'inactive');
UPDATE attribute_catalog SET enum_values = ARRAY[
    'single_family', 'multifamily', 'mixed_use', 'amenity', 'commerce', 'office',
    'industrial'
] WHERE key = 'land_use';
"""

HOUSE_ATTRS = {
    "land_use": "single_family",
    "area": 200,
    "cos": 0.5,
    "num_levels": 2,
    "housing.people_per_household": 3.5,
    "occupancy_rate": 0.9,
}
SHOP_ATTRS = {"land_use": "commerce", "area": 100, "cos": 1, "num_levels": 1}
FLATS_ATTRS = {
    "land_use": "multifamily",
    "area": 1000,
    "cos": 0.6,
    "num_levels": 4,
    "housing.unit_size_m2": 80,
    "housing.people_per_household": 3,
}


@pytest.fixture
def network_uri(tmp_path) -> str:
    """A 20 m grid H5 over the test geometries, in their UTM zone."""
    corner = gpd.GeoSeries([box(-0.0005, -0.0005, 0.0015, 0.0015)], crs=4326)
    xmin, ymin, xmax, ymax = corner.to_crs(corner.estimate_utm_crs()).total_bounds
    xs, ys = np.arange(xmin, xmax, 20), np.arange(ymin, ymax, 20)
    ids = np.arange(len(xs) * len(ys))
    side = len(xs)
    right = ids[(ids % side) < side - 1]
    up = ids[ids < side * (len(ys) - 1)]
    nodes = pd.DataFrame({"id": ids, "x": xs[ids % side], "y": ys[ids // side]})
    edges = pd.DataFrame(
        {
            "from": np.concatenate([right, up]),
            "to": np.concatenate([right + 1, up + side]),
            "distance": 20.0,
            "two_way": True,
        }
    )
    path = tmp_path / "net.h5"
    accessibility.build_network(nodes, edges).save_hdf5(str(path))
    return str(path)


@pytest.fixture
def dsn(monkeypatch, network_uri, tmp_path) -> Iterator[str]:
    admin_dsn = os.environ.get("REIMAGINA_TEST_DSN")
    if not admin_dsn:
        pytest.skip("REIMAGINA_TEST_DSN is not set")
    name = f"reimagina_test_{uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    test_dsn = conninfo.make_conninfo(admin_dsn, dbname=name, sslmode="disable")
    try:
        with psycopg.connect(test_dsn) as conn:
            conn.execute(SCHEMA_DDL)
            seed(conn, network_uri)
            seed_catalog(conn)
        monkeypatch.setenv(scenario.DSN_ENV_VAR, test_dsn)
        yield test_dsn
    finally:
        with psycopg.connect(admin_dsn, autocommit=True) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                    sql.Identifier(name)
                )
            )


def add_state(conn, scenario_id, element_id, wkt=SQUARE, parent=None, deleted=False):
    conn.execute(
        "INSERT INTO element_state VALUES "
        "(%s, %s, %s, ST_GeomFromText(%s, 4326), CASE WHEN %s THEN NOW() END)",
        (scenario_id, element_id, parent, wkt, deleted),
    )


def set_attrs(conn, scenario_id, element_id, attrs):
    for key, value in attrs.items():
        text = value if isinstance(value, str) else None
        num = None if isinstance(value, str) else value
        conn.execute(
            "INSERT INTO element_state_attribute_value "
            "(scenario_id, element_id, attribute_id, value_num, value_text) "
            "SELECT %s, %s, c.id, %s, %s FROM attribute_catalog c "
            "JOIN elements e ON e.id = %s AND e.type::text = c.element_type::text "
            "WHERE c.key = %s",
            (scenario_id, element_id, num, text, element_id, key),
        )


def add_point(conn, scenario_id, element_id, element_type, lot, attrs):
    conn.execute(
        "INSERT INTO elements VALUES (%s, %s, %s, NULL, NULL, NULL)",
        (element_id, lot, element_type),
    )
    add_state(conn, scenario_id, element_id, parent=lot)
    set_attrs(conn, scenario_id, element_id, attrs)


BASELINE_STREET = "c0000000-0000-0000-0000-0000000000f0"
STREET_LINE = "LINESTRING(0 0.002, 0.001 0.002)"


def add_street(conn, scenario_id, element_id, major_road):
    conn.execute(
        "INSERT INTO elements VALUES (%s, NULL, 'right_of_way', NULL, NULL, NULL)",
        (element_id,),
    )
    add_state(conn, scenario_id, element_id, wkt=STREET_LINE)
    set_attrs(conn, scenario_id, element_id, {"major_road": major_road})


def seed(conn, network_uri: str) -> None:
    """Baseline with two blocks and four lots; a fork that edits it."""
    conn.execute("SET search_path = reimagina_urbano, public")
    conn.execute("INSERT INTO projects VALUES (%s, %s)", (PROJECT, network_uri))
    conn.execute(
        "INSERT INTO scenarios VALUES (%s, %s, NULL, NULL)", (BASELINE, PROJECT)
    )
    conn.execute(
        "INSERT INTO scenarios VALUES (%s, %s, %s, NULL)", (FORK, PROJECT, BASELINE)
    )
    for block in (BLOCK, BLOCK_2):
        conn.execute(
            "INSERT INTO elements VALUES (%s, NULL, 'block', NULL, %s, NULL)",
            (block, f"cvegeo:{block[-1]}"),
        )
        add_state(conn, BASELINE, block)
    for lot, block, attrs in (
        (HOUSE, BLOCK, HOUSE_ATTRS),
        (SHOP, BLOCK, SHOP_ATTRS),
        (FLATS, BLOCK, FLATS_ATTRS),
        (GONE, BLOCK_2, SHOP_ATTRS),
    ):
        conn.execute(
            "INSERT INTO elements VALUES (%s, %s, 'lot', NULL, %s, NULL)",
            (lot, block, f"lot:{lot[-1]}"),
        )
        add_state(conn, BASELINE, lot)
        set_attrs(conn, BASELINE, lot, attrs)
    # A street by the first block, not a major road: the index needs the blocks'
    # metres of major road (``major_road_length_500m``), which need a street with
    # the attribute around.
    add_street(conn, BASELINE, BASELINE_STREET, 0)
    # Contents: the flats hold a clinic (an amenity), GONE a pharmacy (an
    # establishment).
    clinic = {"category": "health_center", "scian_code": "621112"}
    add_point(conn, BASELINE, CLINIC, "amenity", FLATS, clinic)
    pharmacy = {"category": "pharmacy", "scian_code": "464111"}
    add_point(conn, BASELINE, PHARMACY, "establishment", GONE, pharmacy)
    # Fork: the shop becomes a house; the flats get an all-NULL unit size row; the
    # house moves to the second block with a new geometry; GONE is deleted; NEW is
    # a lot that exists only in the fork.
    add_state(conn, FORK, SHOP)
    set_attrs(conn, FORK, SHOP, {"land_use": "single_family", "num_levels": 2})
    add_point(conn, FORK, PARK, "amenity", SHOP, {"category": "park"})
    add_state(conn, FORK, FLATS)
    set_attrs(conn, FORK, FLATS, {"housing.unit_size_m2": None})
    add_state(conn, FORK, CLINIC, parent=FLATS)
    set_attrs(conn, FORK, CLINIC, {"category": None, "scian_code": None})
    add_state(conn, FORK, HOUSE, wkt=SMALL, parent=BLOCK_2)
    add_state(conn, FORK, GONE, deleted=True)
    add_state(conn, FORK, PHARMACY, parent=GONE, deleted=True)
    conn.execute(
        "INSERT INTO elements VALUES (%s, %s, 'lot', NULL, NULL, NULL)", (NEW, BLOCK_2)
    )
    add_state(conn, FORK, NEW)
    set_attrs(conn, FORK, NEW, SHOP_ATTRS)


def seed_catalog(conn) -> None:
    keys = [
        *schema.UNITS,
        "minutes",
        *accessibility_nodes.DISTANCE_KEYS,
        *accessibility_nodes.SCORE_KEYS,
        *population_access_nodes.KEYS,
        *population_access_nodes.DIVERSITY_KEYS,
        population_access_nodes.REACHABLE_JOBS_KEY,
        *land_use_calculation.KEYS,
        *streets_calculation.KEYS,
        *public_space_calculation.KEYS,
        *walkability_calculation.KEYS,
    ]
    for element_type in ("lot", "block"):
        for key in keys:
            conn.execute(
                "INSERT INTO reimagina_urbano.indicator_catalog "
                "(element_type, key, name, value_type, scope) "
                "VALUES (%s, %s, %s, 'number', 'scenario')",
                (element_type, key, key),
            )
        conn.execute(
            "INSERT INTO reimagina_urbano.indicator_catalog "
            "(element_type, key, name, value_type, scope) "
            "VALUES (%s, 'farthest_amenity', 'farthest_amenity', 'text', 'scenario')",
            (element_type,),
        )


def run(scenario_id: str):
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    return runner.run(
        "reimagina_built_form",
        parameters=revision_parameters(scenario_id, "reimagina_built_form"),
    ).tables


def by_id(table):
    return {row["id"]: row for row in table.to_dict("records")}


def test_baseline_tables(dsn):
    tables = scenario_nodes.read_scenario(BASELINE)
    lots = tables["reimagina_scenario_lots"]
    blocks = tables["reimagina_scenario_blocks"]
    assert lots.id.tolist() == [HOUSE, SHOP, FLATS, GONE]
    assert blocks.id.tolist() == [BLOCK, BLOCK_2]
    assert lots.crs == "EPSG:4326"
    assert lots.parent_id.tolist() == [BLOCK, BLOCK, BLOCK, BLOCK_2]
    assert lots.source_record_ref.tolist() == ["lot:1", "lot:2", "lot:3", "lot:5"]
    house = by_id(lots)[HOUSE]
    assert house["land_use"] == "single_family"
    assert house["occupancy_rate"] == pytest.approx(0.9)
    assert house["geometry"].bounds == pytest.approx((0, 0, 0.001, 0.001))
    assert lots[schema.NUMERIC_ATTRIBUTES].dtypes.eq("float64").all()


def test_baseline_built_form(dsn):
    results = run(BASELINE)
    lots = by_id(results["reimagina_built_form_lots"])
    # 1 home on 200 m2: 50 viv/ha, as indicator_catalog.
    assert lots[HOUSE]["num_housing_units"] == 1
    assert lots[HOUSE]["population"] == 3
    assert lots[HOUSE]["density"] == pytest.approx(50)
    assert lots[SHOP]["num_housing_units"] == 0
    # round(0.6 * 4 * 1000 / 80) = 30 homes on 1000 m2.
    assert lots[FLATS]["num_housing_units"] == 30
    assert lots[FLATS]["density"] == pytest.approx(300)
    blocks = by_id(results["reimagina_built_form_blocks"])
    assert blocks[BLOCK]["num_housing_units"] == 31
    assert blocks[BLOCK]["area"] == pytest.approx(1300)
    assert blocks[BLOCK_2]["num_housing_units"] == 0


def test_fork_falls_back_to_baseline(dsn):
    tables = scenario_nodes.read_scenario(FORK)
    lots = by_id(tables["reimagina_scenario_lots"])
    # Deleted in the fork: absent; only in the fork: present.
    assert set(lots) == {HOUSE, SHOP, FLATS, NEW}
    assert lots[NEW]["land_use"] == "commerce"
    # Scenario value wins; untouched keys come from the baseline.
    assert lots[SHOP]["land_use"] == "single_family"
    assert lots[SHOP]["num_levels"] == 2
    assert lots[SHOP]["area"] == 100
    # An all-NULL scenario row hides the baseline value.
    assert pd.isna(lots[FLATS]["housing.unit_size_m2"])
    # Geometry and parent from the fork's own state row.
    assert lots[HOUSE]["parent_id"] == BLOCK_2
    assert lots[HOUSE]["geometry"].bounds == pytest.approx((0, 0, 0.0001, 0.0001))
    assert lots[HOUSE]["area"] == 200

    results = run(FORK)
    computed = by_id(results["reimagina_built_form_lots"])
    assert computed[SHOP]["num_housing_units"] == 1
    assert pd.isna(computed[FLATS]["num_housing_units"])
    blocks = by_id(results["reimagina_built_form_blocks"])
    # SHOP (now 1 home) and FLATS (no unit size) in BLOCK; HOUSE and NEW in BLOCK_2.
    assert blocks[BLOCK]["num_housing_units"] == 1
    assert blocks[BLOCK_2]["num_housing_units"] == 1


def test_baseline_is_not_modified_by_fork(dsn):
    assert (
        by_id(scenario_nodes.read_scenario(BASELINE)["reimagina_scenario_lots"])[SHOP][
            "land_use"
        ]
        == "commerce"
    )


def test_unknown_scenario(dsn):
    unknown = str(uuid4())
    with pytest.raises(scenario.ScenarioNotFoundError):
        revision_parameters(unknown)
    # Given revisions anyway, the readers say so.
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    with pytest.raises(GraphExecutionError) as failure:
        runner.run(
            "reimagina_built_form",
            parameters={
                "scenario_id": unknown,
                **{
                    name: "x"
                    for name in revisions.fields_of(
                        revisions.groups_of("reimagina_built_form")
                    )
                },
            },
        )
    assert isinstance(failure.value.__cause__, MetricInputError)
    assert failure.value.node.startswith("reimagina_scenario")


def test_missing_dsn(monkeypatch):
    monkeypatch.delenv(scenario.DSN_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=scenario.DSN_ENV_VAR):
        scenario.resolve_dsn()


@pytest.mark.parametrize(
    ("dsn_value", "expected"),
    [
        ("postgresql://h/db", "postgresql://h/db?sslmode=require"),
        ("postgresql://h/db?a=1", "postgresql://h/db?a=1&sslmode=require"),
        ("postgresql://h/db?sslmode=disable", "postgresql://h/db?sslmode=disable"),
    ],
)
def test_dsn_requires_tls_by_default(monkeypatch, dsn_value, expected):
    monkeypatch.setenv(scenario.DSN_ENV_VAR, dsn_value)
    assert scenario.resolve_dsn() == expected


def test_pois_fall_back_to_baseline(dsn):
    baseline = scenario.read_pois(BASELINE)
    # One row per poi_catalog type whose rule the element meets.
    assert list(zip(baseline["id"], baseline["poi_type"], strict=True)) == [
        (CLINIC, "health"),
        (PHARMACY, "establishment"),
        (PHARMACY, "health"),
    ]
    # Each row carries its element's category.
    assert baseline["category"].tolist() == ["health_center", "pharmacy", "pharmacy"]
    # And its type; the seed has no num_workers, so they are missing.
    assert baseline["element_type"].tolist() == [
        "amenity",
        "establishment",
        "establishment",
    ]
    assert baseline["num_workers"].isna().all()
    # And its lot.
    assert baseline["parent_id"].tolist() == [FLATS, GONE, GONE]
    assert baseline.crs == "EPSG:4326"
    # Fork: SHOP gains a park, the clinic is hidden by all-NULL rows and the
    # pharmacy is deleted. "park" (no outputs) and inactive types are ignored.
    fork = scenario.read_pois(FORK).set_index("id")
    assert fork["poi_type"].to_dict() == {PARK: "public_space"}
    assert fork["capacity"].isna().all()
    assert fork["category"].tolist() == ["park"]
    assert fork["parent_id"].tolist() == [SHOP]


def test_road_network_uri(dsn, network_uri):
    assert scenario.read_road_network_uri(FORK) == network_uri
    with psycopg.connect(dsn) as conn:
        conn.execute("UPDATE reimagina_urbano.projects SET road_network_uri = ''")
    assert scenario.read_road_network_uri(BASELINE) is None
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    with pytest.raises(GraphExecutionError) as failure:
        runner.run(
            "reimagina_accessibility",
            parameters=revision_parameters(BASELINE, "reimagina_accessibility"),
        )
    assert isinstance(failure.value.__cause__, MetricInputError)
    assert failure.value.node == "reimagina_road_network"


def test_fork_accessibility(dsn):
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    results = runner.run(
        "reimagina_accessibility",
        parameters=revision_parameters(FORK, "reimagina_accessibility"),
    ).tables
    blocks = by_id(results["reimagina_accessibility_blocks"])
    lots = by_id(results["reimagina_accessibility_lots"])
    assert set(blocks) == {BLOCK, BLOCK_2}
    for block in blocks.values():
        # Only the fork's park is a destination.
        assert block["farthest_amenity"] == "public_space"
        assert block["minutes"] == block["distance_to_public_space"]
        assert pd.isna(block["distance_to_health"])
        assert pd.isna(block["distance_to_establishment"])
    assert lots[HOUSE]["parent_id"] == BLOCK_2
    assert (
        lots[HOUSE]["distance_to_public_space"]
        == blocks[BLOCK_2]["distance_to_public_space"]
    )
    assert (
        lots[SHOP]["distance_to_public_space"]
        == blocks[BLOCK]["distance_to_public_space"]
    )


def run_metric(name: str, scenario_id: str, **options) -> dict:
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    result = runner.run(
        name, parameters=revision_parameters(scenario_id, name, **options)
    ).tables
    return result[name].iloc[0].to_dict()


def write(scenario_id: str, **options) -> dict:
    result = run_metric("reimagina_scenario_write", scenario_id, **options)
    # Sending only what may have changed leaves what sending everything would.
    check = run_metric("reimagina_scenario_write", scenario_id, full=True, dry_run=True)
    if not result["dry_run"]:
        assert (check["values_written"], check["values_cleared"]) == (0, 0)
    return result


def stored(dsn: str, scenario_id: str) -> dict:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT v.element_id::text, c.key, v.value_num, v.value_text, "
            "v.job_run_id::text, v.computed_at "
            "FROM reimagina_urbano.element_state_indicator_value v "
            "JOIN reimagina_urbano.indicator_catalog c ON c.id = v.indicator_id "
            "WHERE v.scenario_id = %s",
            (scenario_id,),
        ).fetchall()
    return {(e, k): (num, text, job, at) for e, k, num, text, job, at in rows}


def test_write_baseline_is_idempotent(dsn):
    first = write(BASELINE)
    assert first["elements"] == 6
    assert first["values_written"] > 0
    assert first["values_cleared"] == 0
    values = stored(dsn, BASELINE)
    assert values[(HOUSE, "density")][0] == pytest.approx(50)
    assert values[(BLOCK, "num_housing_units")][0] == 31
    # Baseline POIs: a clinic and a pharmacy.
    assert values[(BLOCK, "farthest_amenity")][1] in {"health", "establishment"}
    assert values[(BLOCK, "distance_to_health")][0] > 0
    # No POI: never written.
    assert (BLOCK, "distance_to_public_space") not in values
    # Composites: each one's index, on blocks, on the ULI's 0-100 scale.
    assert 0 <= values[(BLOCK, "composite_index")][0] <= 100
    assert values[(BLOCK, "composite_social_infrastructure")][0] > 0
    assert not any(e == HOUSE and k.startswith("composite_") for e, k in values)
    # Accessibility is stored on blocks only; a lot shows its block's.
    assert not any(
        element == HOUSE and key in accessibility_nodes.ACCESSIBILITY_KEYS
        for element, key in values
    )
    # Null values are not stored in a baseline: the shop has no unit size.
    assert (SHOP, "unit_size_m2") not in values
    again = write(BASELINE)
    assert (again["values_written"], again["values_cleared"]) == (0, 0)
    assert stored(dsn, BASELINE) == values


def test_write_fork_stores_only_differences(dsn):
    write(BASELINE)
    baseline = stored(dsn, BASELINE)
    first = write(FORK)
    fork = stored(dsn, FORK)
    assert first["values_written"] == len(fork)
    for key, (num, text, _, _) in fork.items():
        if key in baseline:
            assert (num, text) != baseline[key][:2]
    # The house kept its attributes: no built-form override.
    assert (HOUSE, "density") not in fork
    # The shop became a house: overridden.
    assert fork[(SHOP, "num_housing_units")][0] == 1
    # The flats lost their unit size: a NULL row hides the baseline value.
    assert fork[(FLATS, "num_housing_units")][:2] == (None, None)
    # GONE is not in the fork: no rows.
    assert not any(element == GONE for element, _ in fork)
    again = write(FORK)
    assert (again["values_written"], again["values_cleared"]) == (0, 0)
    assert stored(dsn, FORK) == fork


def test_write_registers_missing_indicator_keys(dsn):
    # A key new to the plugin, missing from the catalog until the next baseline.
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DELETE FROM reimagina_urbano.indicator_catalog "
            "WHERE key IN ('distance_m_health', 'reachable_jobs')"
        )
    write(BASELINE)
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT element_type::text, key, job_code, status::text "
            "FROM reimagina_urbano.indicator_catalog "
            "WHERE key IN ('distance_m_health', 'reachable_jobs') ORDER BY 1, 2"
        ).fetchall()
    assert rows == [
        ("block", "distance_m_health", "population_access", "active"),
        ("block", "reachable_jobs", "diversity", "active"),
    ]
    # Its values are written with the rest.
    assert stored(dsn, BASELINE)[(BLOCK, "distance_m_health")][0] == 0


def test_register_indicators_counts_the_rows_added(dsn):
    keys, types = ["distance_m_health", "population", "unknown"], ["lot", "block"]
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM reimagina_urbano.indicator_catalog "
            "WHERE key = 'distance_m_health'"
        )
        # Sent together: only the two missing rows count; unknown keys are skipped.
        assert catalogs.register_indicators(cur, keys, types) == 2
        assert catalogs.register_indicators(cur, keys, types) == 0
        assert catalogs.register_indicators(cur, [], types) == 0


def test_write_population_access(dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.poi_catalog SET params = '{\"coverage_m\": 300}' "
            "WHERE poi_type IN ('health', 'establishment')"
        )
    write(BASELINE)
    values = stored(dsn, BASELINE)
    assert values[(BLOCK, "population_with_access_health")][0] == 93
    assert values[(BLOCK, "distance_m_health")][0] == 0
    # Only blocks are written.
    assert (HOUSE, "distance_m_health") not in values
    # No POIs of the type: no distance.
    assert (BLOCK, "distance_m_public_space") not in values
    # A partial run keeps the values of the other types.
    run_metric(
        "reimagina_scenario_population_access", BASELINE, poi_types=["establishment"]
    )
    assert stored(dsn, BASELINE) == values


def test_population_access_without_coverage_uses_the_default(dsn, caplog):
    # The seeded poi_catalog has no coverage_m.
    with caplog.at_level(logging.WARNING):
        write(BASELINE)
    assert "without coverage_m" in caplog.text
    access = stored(dsn, BASELINE)[(BLOCK, "population_with_access_health")]
    assert access[0] == 93


def test_write_diversity(dsn, monkeypatch):
    # A set over the seeded categories: the clinic's, the pharmacy's and one absent.
    subcategories = {
        "clinic": ("health_center",),
        "pharmacy": ("pharmacy",),
        "other": ("financial",),
    }
    monkeypatch.setitem(
        population_access_nodes.DIVERSITY_SETS, "fresh_food", subcategories
    )
    write(BASELINE)
    values = stored(dsn, BASELINE)
    # One of each: the pharmacy counts once, though of two poi_types; k = 3.
    expected = np.log(2) / np.log(3)
    key = "diversity_fresh_food"
    assert values[(BLOCK, key)][0] == pytest.approx(expected, abs=1e-4)
    # Only blocks are written.
    assert (HOUSE, key) not in values
    # The fork keeps only the park, in no subcategory: 0 where the house now is.
    write(FORK)
    assert stored(dsn, FORK)[(BLOCK_2, key)][0] == 0


def test_write_diversity_jobs(dsn):
    # The house also holds two groceries and a bakery: its block has them and the
    # clinic, an amenity, which does not count.
    with psycopg.connect(dsn) as conn:
        conn.execute("SET search_path = reimagina_urbano, public")
        for element_id, category in (
            (GROCERY, "grocery"),
            (GROCERY_2, "grocery"),
            (BAKERY, "bakery"),
        ):
            add_point(
                conn,
                BASELINE,
                element_id,
                "establishment",
                HOUSE,
                {"category": category},
            )
    write(BASELINE)
    values = stored(dsn, BASELINE)
    key = population_access_nodes.JOBS_KEY
    # Two groceries and a bakery, k = 2 categories there.
    share = np.array([2, 1]) / 3
    expected = -(share * np.log(share)).sum() / np.log(2)
    assert values[(BLOCK, key)][0] == pytest.approx(expected, abs=1e-4)
    # The pharmacy alone: 0. Only blocks are written.
    assert values[(BLOCK_2, key)][0] == 0
    assert (HOUSE, key) not in values
    # The fork moves the house, groceries and all, to the second block (the
    # pharmacy is deleted); the first keeps the park and the clinic, amenities.
    write(FORK)
    fork = stored(dsn, FORK)
    assert fork[(BLOCK, key)][0] == 0
    assert fork[(BLOCK_2, key)][0] == pytest.approx(expected, abs=1e-4)


def test_accessibility_tolerance_keeps_the_baseline_value(dsn):
    write(BASELINE)
    baseline = stored(dsn, BASELINE)
    key = next(
        k for e, k in baseline if e == BLOCK and k in accessibility_nodes.SCORE_KEYS
    )
    value = baseline[(BLOCK, key)][0]

    def write_score(delta: float, tolerance: float | None = 0.001) -> tuple[int, int]:
        table = pd.DataFrame({"id": [BLOCK], key: [value + delta]})
        return writer.write_indicators(
            FORK,
            writer.long_values(table, "block", {key: "number"}),
            {key: "number"},
            tolerances=None if tolerance is None else {key: tolerance},
        )

    # A shift below the tolerance is not stored: the fork shows the baseline's.
    assert write_score(-0.0009) == (0, 0)
    assert (BLOCK, key) not in stored(dsn, FORK)
    # At the tolerance it is.
    assert write_score(0.001) == (1, 0)
    assert stored(dsn, FORK)[(BLOCK, key)][0] == pytest.approx(value + 0.001)
    # Back within the tolerance: the stored value is cleared.
    assert write_score(0.0005) == (0, 1)
    assert (BLOCK, key) not in stored(dsn, FORK)
    # Without a tolerance any difference is stored.
    assert write_score(0.0001, tolerance=None) == (1, 0)


def test_write_accessibility_uses_the_tolerance():
    assert set(scenario_nodes.ACCESSIBILITY_WRITE_TOLERANCES) == set(
        accessibility_nodes.SCORE_KEYS
    )
    assert set(scenario_nodes.ACCESSIBILITY_WRITE_TOLERANCES.values()) == {0.001}


@pytest.mark.parametrize(
    ("keys", "tolerances"),
    [
        ({"farthest_amenity": "text"}, {"farthest_amenity": 0.001}),
        ({"minutes": "number"}, {"density": 0.001}),
        ({"minutes": "number"}, {"minutes": -1.0}),
        ({"minutes": "number"}, {"minutes": float("nan")}),
    ],
)
def test_write_rejects_invalid_tolerances(keys, tolerances):
    values = pd.DataFrame(columns=["id", "element_type", "parent_id", "key"])
    with pytest.raises(ValueError, match="Tolerances"):
        writer.write_indicators(str(uuid4()), values, keys, tolerances=tolerances)


def test_write_clears_values_back_to_baseline(dsn):
    write(BASELINE)
    write(FORK)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DELETE FROM reimagina_urbano.element_state_attribute_value "
            "WHERE scenario_id = %s AND element_id = %s",
            (FORK, SHOP),
        )
    result = write(FORK)
    assert result["values_cleared"] > 0
    fork = stored(dsn, FORK)
    assert (SHOP, "num_housing_units") not in fork


def test_write_after_reverting_a_moved_lot(dsn):
    # The fork moved HOUSE to BLOCK_2; undoing that leaves its fork values stale.
    write(BASELINE)
    write(FORK)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DELETE FROM reimagina_urbano.element_state "
            "WHERE scenario_id = %s AND element_id = %s",
            (FORK, HOUSE),
        )
    write(FORK)  # write() checks the result against a full write
    # Lots store no accessibility, so none is left stale on the house.
    values = stored(dsn, FORK)
    assert not any(
        element == HOUSE and key in accessibility_nodes.ACCESSIBILITY_KEYS
        for element, key in values
    )


def test_dry_run_and_job_run(dsn):
    dry = write(BASELINE, dry_run=True)
    assert dry["dry_run"]
    assert dry["values_written"] > 0
    assert stored(dsn, BASELINE) == {}
    job = str(uuid4())
    with psycopg.connect(dsn) as conn:
        conn.execute("INSERT INTO reimagina_urbano.job_run VALUES (%s)", (job,))
    write(BASELINE, job_run_id=job)
    assert {row[2] for row in stored(dsn, BASELINE).values()} == {job}
    # An unknown job_run is not recorded; unchanged rows keep the old one.
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.element_state_attribute_value "
            "SET value_num = 3 WHERE scenario_id = %s AND element_id = %s "
            "AND attribute_id = (SELECT id FROM reimagina_urbano.attribute_catalog "
            "WHERE key = 'num_levels')",
            (BASELINE, HOUSE),
        )
    write(BASELINE, job_run_id=str(uuid4()))
    values = stored(dsn, BASELINE)
    assert values[(HOUSE, "num_levels")][2] is None
    assert values[(SHOP, "num_levels")][2] == job


WRITERS = {
    "reimagina_scenario_indicators",
    "reimagina_scenario_accessibility",
    "reimagina_scenario_population_access",
    "reimagina_scenario_poi_diversity",
    "reimagina_scenario_land_use",
    "reimagina_scenario_streets",
    "reimagina_scenario_public_space",
    "reimagina_scenario_walkability",
    "reimagina_scenario_composites",
    "reimagina_scenario_write",
}


def test_reuse_follows_the_revisions(dsn, monkeypatch):
    invoked: list[str] = []
    invoke = BoundPlugin.invoke

    def counting(self, invocation, *args, **kwargs):
        invoked.append(invocation.node)
        return invoke(self, invocation, *args, **kwargs)

    monkeypatch.setattr(BoundPlugin, "invoke", counting)
    write(BASELINE)
    computed = set(invoked)
    assert {"reimagina_nearest_poi_distance", "reimagina_streets"} <= computed

    # Nothing changed: Lyra reuses every result; only the writers run.
    invoked.clear()
    write(BASELINE)
    assert set(invoked) == WRITERS

    # A lot attribute: what depends on it runs again, the rest is reused.
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.element_state_attribute_value "
            "SET value_num = 3 WHERE scenario_id = %s AND element_id = %s "
            "AND attribute_id = (SELECT id FROM reimagina_urbano.attribute_catalog "
            "WHERE key = 'num_levels')",
            (BASELINE, HOUSE),
        )
    invoked.clear()
    write(BASELINE)
    again = set(invoked) - WRITERS
    assert {
        "reimagina_scenario_lot_attributes",
        "reimagina_built_form",
        "reimagina_population_access",
        "reimagina_composite_index",
    } <= again
    assert not again & {
        "reimagina_scenario_lot_geometry",
        "reimagina_scenario_blocks",
        "reimagina_scenario_pois",
        "reimagina_road_network",
        "reimagina_lot_entries",
        "reimagina_nearest_poi_distance",
        "reimagina_streets",
        "reimagina_composite_pedestrian_infrastructure",
    }
    assert stored(dsn, BASELINE)[(HOUSE, "num_levels")][0] == 3


def test_without_revisions_nothing_is_reused(dsn, monkeypatch):
    """A caller that passes only scenario_id (the API) gets a full run every time."""
    invoked: list[str] = []
    invoke = BoundPlugin.invoke

    def counting(self, invocation, *args, **kwargs):
        invoked.append(invocation.node)
        return invoke(self, invocation, *args, **kwargs)

    monkeypatch.setattr(BoundPlugin, "invoke", counting)
    runs = []
    for levels in (3, 4):
        with psycopg.connect(dsn) as conn:
            conn.execute(
                "UPDATE reimagina_urbano.element_state_attribute_value "
                "SET value_num = %s WHERE scenario_id = %s AND element_id = %s "
                "AND attribute_id = (SELECT id FROM reimagina_urbano.attribute_catalog "
                "WHERE key = 'num_levels')",
                (levels, BASELINE, HOUSE),
            )
        invoked.clear()
        LocalRunner.from_definitions(
            {"reimagina-test-port": plugin.create_plugin()}
        ).run("reimagina_scenario_write", parameters={"scenario_id": BASELINE})
        assert stored(dsn, BASELINE)[(HOUSE, "num_levels")][0] == levels
        assert len(invoked) == len(set(invoked))  # each node once in a run
        # The composites' boundary comes from the config, not from the scenario.
        runs.append(set(invoked) - {"reimagina_composite_boundary"})
    assert runs[0] == runs[1]


def scenario_statistics(dsn: str) -> list[str]:
    """The scenario ids the planner's statistics know in the value table."""
    with psycopg.connect(dsn) as conn:
        row = conn.execute(
            "SELECT most_common_vals::text::text[] FROM pg_stats "
            "WHERE schemaname = 'reimagina_urbano' "
            "AND tablename = 'element_state_indicator_value' "
            "AND attname = 'scenario_id'"
        ).fetchone()
    return list(row[0] or []) if row else []


def test_write_refreshes_the_statistics(dsn):
    # Without them the API plans a fork as ~1 row (a nested loop over the baseline).
    write(BASELINE, dry_run=True)
    assert scenario_statistics(dsn) == []
    write(BASELINE)
    assert scenario_statistics(dsn) == [BASELINE]
    write(FORK)
    assert sorted(scenario_statistics(dsn)) == sorted([BASELINE, FORK])


def test_failed_statistics_refresh_only_warns(caplog):
    class Failing:
        def transaction(self):
            raise psycopg.errors.LockNotAvailable("lock timeout")

    with caplog.at_level(logging.WARNING):
        writer._refresh_statistics(Failing(), logging.getLogger("test"))
    assert "ANALYZE of the indicator values failed" in caplog.text


def test_composites_register_their_catalog_rows(dsn):
    # No composite key is seeded: the composites' write registers them.
    run_metric("reimagina_scenario_composites", BASELINE, dry_run=True)
    with psycopg.connect(dsn) as conn:
        assert not conn.execute(
            "SELECT 1 FROM reimagina_urbano.indicator_catalog "
            "WHERE key LIKE 'composite%%'"
        ).fetchall()  # a dry run rolls the registration back too
        conn.execute(
            "INSERT INTO reimagina_urbano.indicator_catalog "
            "(element_type, key, name, value_type, scope, job_code) VALUES "
            "('block', 'composite_retired', 'x', 'number', 'scenario', 'composites')"
        )
    run_metric("reimagina_scenario_composites", BASELINE)
    run_metric("reimagina_scenario_composites", BASELINE)  # idempotent
    with psycopg.connect(dsn) as conn:
        rows = dict(
            conn.execute(
                "SELECT key, status::text FROM reimagina_urbano.indicator_catalog "
                "WHERE job_code = 'composites'"
            ).fetchall()
        )
        inputs = conn.execute(
            "SELECT ic.element_type::text, ic.key, inp.key "
            "FROM reimagina_urbano.indicator_input ii "
            "JOIN reimagina_urbano.indicator_catalog ic ON ic.id = ii.indicator_id "
            "JOIN reimagina_urbano.indicator_catalog inp "
            "ON inp.id = ii.input_indicator_id"
        ).fetchall()
    names = [row[1] for row in composite_catalog.catalog_rows()]
    assert rows == {**dict.fromkeys(names, "active"), "composite_retired": "deprecated"}
    assert sorted(inputs) == sorted(composite_catalog.input_pairs())
    values = stored(dsn, BASELINE)
    assert any(key == "composite_index" for _, key in values)


def test_a_fork_is_scored_against_the_fixed_goalposts(dsn):
    """No project calibration: a fork's composites run on their own, 0-100."""
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    name = "reimagina_composite_index"
    tables = {
        scenario_id: runner.run(name, parameters=revision_parameters(scenario_id, name))
        .tables[f"{name}_blocks"]
        .set_index("id")
        for scenario_id in (BASELINE, FORK)
    }
    scores = tables[BASELINE]["index"].dropna()
    assert len(scores) and scores.between(0, 100).all()
    assert not tables[FORK]["index"].dropna().empty


def test_write_checks_the_indicator_catalog(dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.indicator_catalog SET status = 'deprecated' "
            "WHERE key = 'cus' AND element_type = 'block'"
        )
        conn.execute(
            "UPDATE reimagina_urbano.indicator_catalog SET value_type = 'number' "
            "WHERE key = 'farthest_amenity' AND element_type = 'block'"
        )
    # Built-form and accessibility are checked and written separately.
    with pytest.raises(GraphExecutionError) as failure:
        write(BASELINE)
    message = str(failure.value.__cause__)
    assert "missing block.cus (number)" in message
    with pytest.raises(GraphExecutionError) as failure:
        run_metric("reimagina_scenario_accessibility", BASELINE)
    message = str(failure.value.__cause__)
    assert "block.farthest_amenity is number, expected text" in message
    assert stored(dsn, BASELINE) == {}


# ------------------------------------------------------------- baseline writer

NEW_BASELINE = "40000000-0000-0000-0000-000000000000"
NEW_FORK = "50000000-0000-0000-0000-000000000000"
NEW_LOTS = [f"c0000000-0000-0000-0000-00000000000{i}" for i in range(1, 5)]
NEW_AMENITY = "d0000000-0000-0000-0000-000000000001"
NEW_ESTABLISHMENT = "e0000000-0000-0000-0000-000000000001"


def lot_box(i: int, shift: float = 0.0):
    x = i * 0.002 + shift
    return box(x, 0.0, x + 0.001, 0.001)


def new_tables(count: int = 4):
    """Blocks reuse BLOCK and BLOCK_2; four lots, an amenity and an establishment
    with new ids, both in the first lot."""
    blocks = gpd.GeoDataFrame(
        {
            "id": [BLOCK, BLOCK_2],
            "parent_id": [None, None],
            "source_record_ref": ["cvegeo:1", "cvegeo:2"],
            "vivtot": [10.0, None],
            "housing.people_per_household": [3.0, None],
            "lot.size_m2": [None, None],
            "lot.frontage_m": [None, None],
        },
        geometry=[box(0, 0, 0.004, 0.001), box(0.004, 0, 0.008, 0.001)],
        crs=4326,
    )
    lots = gpd.GeoDataFrame(
        {
            "id": NEW_LOTS[:count],
            "parent_id": [BLOCK, BLOCK, BLOCK_2, BLOCK_2][:count],
            "source_record_ref": [f"1-A-{i}" for i in range(count)],
            "land_use": ["single_family", "commerce", "multifamily", None][:count],
            "cos": [0.5, 1.0, 0.6, None][:count],
            "num_levels": [2, 1, 4, None][:count],
            "area": [200.0, 100.0, 1000.0, 50.0][:count],
            "housing.unit_size_m2": [None, None, 80.0, None][:count],
            "housing.people_per_household": [3.5, None, 3.0, None][:count],
            "occupancy_rate": [0.9, None, None, None][:count],
            "housing.floor_share": [100.0, 100.0, 80.0, None][:count],
            "commerce_type": [None, "shop", None, None][:count],
            "tree_coverage": [12.5, None, None, None][:count],
        },
        geometry=[lot_box(i, 0.00002) for i in range(count)],
        crs=4326,
    )
    inside = lot_box(0, 0.00002).centroid
    amenities = gpd.GeoDataFrame(
        {
            "id": [NEW_AMENITY],
            "parent_id": [NEW_LOTS[0]],
            "source_record_ref": ["denue:11"],
            "category": ["health_center"],
            "scian_code": ["621112"],
            "num_workers": [3.0],
            "capacity": [1.0],
            "name": [None],
            "area_m2": [None],
            # A clinic, not a park: no tree coverage.
            "tree_coverage": [None],
        },
        geometry=[inside],
        crs=4326,
    )
    establishments = gpd.GeoDataFrame(
        {
            "id": [NEW_ESTABLISHMENT],
            "parent_id": [NEW_LOTS[0]],
            "source_record_ref": ["denue:101"],
            "category": ["convenience_store"],
            "scian_code": ["461110"],
            "scian_sector": ["46"],
            "num_workers": [None],
            "name": ["Tienda"],
        },
        geometry=[inside],
        crs=4326,
    )
    return {
        "block": blocks,
        "lot": lots,
        "amenity": amenities,
        "establishment": establishments,
    }


@pytest.fixture
def new_baseline(dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, NULL, NULL)",
            (NEW_BASELINE, PROJECT),
        )
    return NEW_BASELINE


def write_new_baseline(count: int = 4, **options) -> dict:
    return baseline_writer.write_baseline(
        PROJECT,
        NEW_BASELINE,
        new_tables(count),
        ingestion_nodes.BASELINE_ATTRIBUTES,
        **options,
    )


def counts(dsn: str, scenario_id: str) -> tuple[int, int]:
    with psycopg.connect(dsn) as conn:
        return tuple(
            conn.execute(
                f"SELECT count(*) FROM reimagina_urbano.{table} WHERE scenario_id = %s",
                (scenario_id,),
            ).fetchone()[0]
            for table in ("element_state", "element_state_attribute_value")
        )


def test_baseline_contract(new_baseline, dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.attribute_catalog SET status = 'deprecated' "
            "WHERE key = 'occupancy_rate'"
        )
        conn.execute(
            "UPDATE reimagina_urbano.attribute_catalog "
            "SET enum_values = ARRAY['single_family'] WHERE key = 'land_use'"
        )
    with pytest.raises(contract.ContractError) as failure:
        write_new_baseline()
    assert "missing lot.occupancy_rate (number)" in str(failure.value)
    # The upsert gives the enum the plugin's values it lacked: not a problem.
    assert "enum lacks" not in str(failure.value)
    assert counts(dsn, NEW_BASELINE) == (0, 0)
    with psycopg.connect(dsn) as conn:
        # Rolled back with the failed write.
        assert conn.execute(
            "SELECT enum_values FROM reimagina_urbano.attribute_catalog "
            "WHERE key = 'land_use'"
        ).fetchone() == (["single_family"],)


def test_write_baseline_extends_an_older_enum(new_baseline, dsn):
    # As the API's migration: lot.land_use without industrial (here, more missing).
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.attribute_catalog "
            "SET enum_values = ARRAY['office', 'single_family'] WHERE key = 'land_use'"
        )
    write_new_baseline()
    with psycopg.connect(dsn) as conn:
        values = conn.execute(
            "SELECT enum_values FROM reimagina_urbano.attribute_catalog "
            "WHERE key = 'land_use'"
        ).fetchone()[0]
    # Existing values first, the missing ones appended in the plugin's order.
    assert values == ["office", "single_family"] + [
        v for v in LAND_USES if v not in ("office", "single_family")
    ]


def test_write_baseline_leaves_an_unrestricted_enum(new_baseline, dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.attribute_catalog "
            "SET enum_values = NULL WHERE key = 'land_use'"
        )
    write_new_baseline()
    with psycopg.connect(dsn) as conn:
        assert conn.execute(
            "SELECT enum_values FROM reimagina_urbano.attribute_catalog "
            "WHERE key = 'land_use'"
        ).fetchone() == (None,)


def test_catalog_upsert_needs_the_element_types(dsn):
    with (
        psycopg.connect(dsn) as conn,
        conn.cursor() as cur,
        pytest.raises(contract.ContractError, match=r"lacks \['gate'\]"),
    ):
        catalogs.upsert(cur, {"gate": {"name": "text"}})


def test_write_new_baseline(new_baseline, dsn):
    old = counts(dsn, BASELINE)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DELETE FROM reimagina_urbano.indicator_catalog "
            "WHERE element_type = 'block' AND key = 'density'"
        )
        land_use = conn.execute(
            "SELECT id, enum_values FROM reimagina_urbano.attribute_catalog "
            "WHERE element_type = 'lot' AND key = 'land_use'"
        ).fetchone()
    dry = write_new_baseline(dry_run=True)
    assert dry["elements_created"] == 6
    assert counts(dsn, NEW_BASELINE) == (0, 0)
    first = write_new_baseline()
    # The blocks already exist: reused, not created. 23 lot and block values, 4 of
    # the amenity (no name) and 4 of the establishment (no workers). The catalogs
    # get the 12 attributes they lacked (housing.floor_share, tree_coverage, the
    # block's targets, 5 of the amenity and 3 of the establishment), block.density and the
    # composites' keys (the scenario writer registers those too); the dry run
    # rolled its rows back.
    assert first == {
        "elements": 8,
        "elements_created": 6,
        "attribute_values": 32,  # with the first lot's tree_coverage
        "elements_removed": 0,
        "attributes_added": 12,
        "indicators_added": 1 + len(composite_catalog.catalog_rows()),
        "by_type": {"block": 2, "lot": 4, "amenity": 1, "establishment": 1},
    }
    assert counts(dsn, NEW_BASELINE) == (8, 32)
    with psycopg.connect(dsn) as conn:
        # Added rows take the plugin's types and units; existing ones stay.
        rows = dict(
            conn.execute(
                "SELECT element_type || '.' || key, (value_type::text, unit, "
                "enum_values) FROM reimagina_urbano.attribute_catalog"
            ).fetchall()
        )
        density = conn.execute(
            "SELECT name, unit, job_code FROM reimagina_urbano.indicator_catalog "
            "WHERE element_type = 'block' AND key = 'density'"
        ).fetchone()
        assert (
            conn.execute(
                "SELECT id, enum_values FROM reimagina_urbano.attribute_catalog "
                "WHERE element_type = 'lot' AND key = 'land_use'"
            ).fetchone()
            == land_use
        )
    assert rows["lot.housing.floor_share"] == ("number", "%", None)
    assert rows["block.lot.size_m2"] == ("number", "m2", None)
    assert rows["establishment.num_workers"] == ("integer", None, None)
    assert rows["amenity.area_m2"] == ("number", "m2", None)
    assert density == ("Densidad", "viv/ha", "indicators")
    assert counts(dsn, BASELINE) == old
    tables = scenario_nodes.read_scenario(NEW_BASELINE)
    lots = by_id(tables["reimagina_scenario_lots"])
    assert lots[NEW_LOTS[0]]["num_levels"] == 2
    assert lots[NEW_LOTS[0]]["occupancy_rate"] == pytest.approx(0.9)
    assert lots[NEW_LOTS[2]]["parent_id"] == BLOCK_2
    assert lots[NEW_LOTS[1]]["source_record_ref"] == "1-A-1"
    with psycopg.connect(dsn) as conn:
        origin = conn.execute(
            "SELECT origin_scenario_id::text FROM reimagina_urbano.elements "
            "WHERE id = %s",
            (NEW_LOTS[0],),
        ).fetchone()[0]
        points = dict(
            conn.execute(
                "SELECT e.type::text, s.parent_element_id::text "
                "FROM reimagina_urbano.elements e JOIN reimagina_urbano.element_state s "
                "ON s.element_id = e.id AND s.scenario_id = %s WHERE e.id IN (%s, %s)",
                (NEW_BASELINE, NEW_AMENITY, NEW_ESTABLISHMENT),
            ).fetchall()
        )
        clinic = conn.execute(
            "SELECT v.value_text FROM reimagina_urbano.element_state_attribute_value v "
            "JOIN reimagina_urbano.attribute_catalog c ON c.id = v.attribute_id "
            "WHERE v.scenario_id = %s AND v.element_id = %s AND c.key = 'category'",
            (NEW_BASELINE, NEW_AMENITY),
        ).fetchone()[0]
    assert origin == NEW_BASELINE
    assert points == {"amenity": NEW_LOTS[0], "establishment": NEW_LOTS[0]}
    assert clinic == "health_center"
    # Accessibility destinations are the amenity and establishment elements: the
    # clinic and the store count, by their category.
    assert scenario.read_pois(NEW_BASELINE)["poi_type"].tolist() == [
        "health",
        "convenience_store",
        "establishment",
    ]
    # Indicators then come from the scenario writer.
    assert write(NEW_BASELINE)["values_written"] > 0
    # Again without one lot: replaced, and its indicators go too.
    second = write_new_baseline(count=3)
    assert second["elements_removed"] == 1
    assert second["by_type"]["lot"] == 3
    assert counts(dsn, NEW_BASELINE)[0] == 7
    assert not any(e == NEW_LOTS[3] for e, _ in stored(dsn, NEW_BASELINE))


def test_isolated_ids_never_belong_to_another_project(new_baseline, dsn):
    """A package's elements are its project's own: with ``isolate_ids`` the
    write fails when another project created one of them; by default it reuses it."""
    write_new_baseline()
    other_project = "50000000-0000-0000-0000-000000000000"
    other = "50000000-0000-0000-0000-000000000001"
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.projects (id) VALUES (%s)", (other_project,)
        )
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, NULL, NULL)",
            (other, other_project),
        )
    attributes = ingestion_nodes.BASELINE_ATTRIBUTES
    with pytest.raises(
        baseline_writer.BaselineScenarioError, match="belong to another project"
    ):
        baseline_writer.write_baseline(
            other_project, other, new_tables(4), attributes, isolate_ids=True
        )
    assert counts(dsn, other) == (0, 0)
    # The project that created them may write them again with isolate_ids.
    write_new_baseline(isolate_ids=True)
    # By default the elements are shared, as the lake's blocks are.
    baseline_writer.write_baseline(other_project, other, new_tables(4), attributes)
    assert counts(dsn, other)[0] > 0


def test_baseline_with_forks_is_refused(new_baseline, dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (NEW_FORK, PROJECT, NEW_BASELINE),
        )
    with pytest.raises(baseline_writer.BaselineScenarioError, match="has forks"):
        write_new_baseline()
    with pytest.raises(baseline_writer.BaselineScenarioError, match="is a fork"):
        baseline_writer.write_baseline(
            PROJECT, FORK, new_tables(), ingestion_nodes.BASELINE_ATTRIBUTES
        )


def test_migrate_fork_edits(new_baseline, dsn):
    # Distinct old lot shapes; the new lots cover them, shifted by 2 %.
    with psycopg.connect(dsn) as conn:
        for i, lot in enumerate([HOUSE, SHOP, FLATS, GONE]):
            conn.execute(
                "UPDATE reimagina_urbano.element_state "
                "SET geometry = ST_GeomFromText(%s, 4326) "
                "WHERE scenario_id = %s AND element_id = %s",
                (lot_box(i).wkt, BASELINE, lot),
            )
    write_new_baseline()
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (NEW_FORK, PROJECT, NEW_BASELINE),
        )
    spec = importlib.util.spec_from_file_location(
        "migrate_fork_edits", ROOT / "scripts" / "migrate_fork_edits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dry = module.migrate(dsn, FORK, NEW_FORK, apply=False)
    assert counts(dsn, NEW_FORK) == (0, 0)
    mapping = {row[0]: row for row in module.migrate(dsn, FORK, NEW_FORK, apply=True)}
    assert {k: v[:3] for k, v in mapping.items()} == {
        k: v[:3] for k, v in ((r[0], r) for r in dry)
    }
    expected = {
        HOUSE: NEW_LOTS[0],
        SHOP: NEW_LOTS[1],
        FLATS: NEW_LOTS[2],
        GONE: NEW_LOTS[3],
    }
    for old, new in expected.items():
        assert mapping[old][1:3] == (new, "geometry")
        assert mapping[old][3] > module.MIN_IOU
    # Only in the fork: same id.
    assert mapping[NEW][1:3] == (NEW, "same id")
    fork = scenario_nodes.read_scenario(NEW_FORK)
    lots = by_id(fork["reimagina_scenario_lots"])
    # The shop's edit (now a house) lands on the new lot; GONE stays deleted.
    assert lots[NEW_LOTS[1]]["land_use"] == "single_family"
    assert NEW_LOTS[3] not in lots
    assert lots[NEW]["land_use"] == "commerce"
    # The house was moved to BLOCK_2 in the fork; its parent carries over.
    assert lots[NEW_LOTS[0]]["parent_id"] == BLOCK_2
    with pytest.raises(ValueError, match="already has edits"):
        module.migrate(dsn, FORK, NEW_FORK, apply=False)


def test_baseline_write_metric(new_baseline, dsn, monkeypatch, offline_network):
    from reimagina_test_port.ingestion import baseline, streets, transit

    tables = new_tables()
    monkeypatch.setattr(
        baseline,
        "build",
        lambda *_: {
            "lots": tables["lot"],
            "blocks": tables["block"],
            "amenities": tables["amenity"],
            "establishments": tables["establishment"],
            "report": {},
        },
    )
    street = gpd.GeoDataFrame(
        {
            "id": [str(uuid4())],
            "parent_id": [None],
            "source_record_ref": ["1-2"],
            "bands.use": ['["sidewalk", "protected_bike_lane", "lanes", "sidewalk"]'],
            "bands.share": ["[20, 10, 50, 20]"],
            "bands.dir": [None],
            "sidewalks": [75.0],
            "streetlights": [50.0],
            "major_road": [1.0],
            "tree_coverage": [30.0],
            # Only osm2streets_native draws them; a polygon street has them empty.
            "axis": [None],
            "width_m": [np.nan],
            "corridor": [None],
        },
        # A right of way drawn as a polygon.
        geometry=[LineString([(-115.5, 32.6), (-115.49, 32.6)]).buffer(0.0001)],
        crs=4326,
    )
    monkeypatch.setattr(streets, "build", lambda *_: street)
    stop = gpd.GeoDataFrame(
        {
            "id": [str(uuid4())],
            "parent_id": [None],
            "source_record_ref": ["IMIP:1"],
            "element_type": ["bus_stop"],
            "source": ["IMIP"],
            "name": ["AUTOTRANSPORTES URBANOS"],
        },
        geometry=gpd.points_from_xy([-115.5], [32.6]),
        crs=4326,
    )
    monkeypatch.setattr(transit, "build", lambda *_: stop)
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    parameters = {"city": "mexicali", "project_id": PROJECT, "scenario_id": FORK}
    with pytest.raises(GraphExecutionError) as failure:
        runner.run("reimagina_baseline_write", parameters=parameters)
    assert isinstance(failure.value.__cause__, MetricInputError)
    parameters["scenario_id"] = NEW_BASELINE
    result = runner.run("reimagina_baseline_write", parameters=parameters).tables
    row = result["reimagina_baseline_write"].iloc[0].to_dict()
    assert (row["elements"], row["elements_created"], row["dry_run"]) == (10, 8, False)
    columns = (
        "blocks", "lots", "amenities", "establishments", "rights_of_way", "bus_stops",
        "stations",
    )  # fmt: skip
    assert [row[c] for c in columns] == [2, 4, 1, 1, 1, 1, 0]
    # Run again over an emptied scenario: the metric writes every time. A result Lyra
    # reused would leave it empty while the job "finished".
    with psycopg.connect(dsn) as conn:
        for table in ("element_state_attribute_value", "element_state"):
            conn.execute(
                f"DELETE FROM reimagina_urbano.{table} WHERE scenario_id = %s",
                (NEW_BASELINE,),
            )
    assert counts(dsn, NEW_BASELINE) == (0, 0)
    runner.run("reimagina_baseline_write", parameters=parameters)
    assert counts(dsn, NEW_BASELINE)[0] == 10
    # The stop has no parent; its source and name are stored as text.
    with psycopg.connect(dsn) as conn:
        parent, source = conn.execute(
            "SELECT s.parent_element_id, v.value_text "
            "FROM reimagina_urbano.element_state s "
            "JOIN reimagina_urbano.element_state_attribute_value v "
            "ON v.element_id = s.element_id AND v.scenario_id = s.scenario_id "
            "JOIN reimagina_urbano.attribute_catalog c ON c.id = v.attribute_id "
            "WHERE s.element_id = %s::uuid AND c.key = 'source'",
            (stop["id"].iloc[0],),
        ).fetchone()
    assert (parent, source) == (None, "IMIP")

    # A street's bands are stored as JSON lists; its sidewalks, streetlights and
    # tree_coverage as numbers. A lot's tree_coverage too.
    def stored(element_id: str) -> dict:
        with psycopg.connect(dsn) as conn:
            return dict(
                conn.execute(
                    "SELECT ac.key, coalesce(v.value_json::text, v.value_num::text) "
                    "FROM reimagina_urbano.element_state_attribute_value v "
                    "JOIN reimagina_urbano.attribute_catalog ac "
                    "ON ac.id = v.attribute_id WHERE v.element_id = %s::uuid",
                    (element_id,),
                ).fetchall()
            )

    got = stored(street["id"].iloc[0])
    # Its edges of the street network (ingestion.streets.network_attribute).
    assert json.loads(got.pop("network"))["edges"] == [[1, 2, 100.0]]
    assert got == {
        "bands.use": '["sidewalk", "protected_bike_lane", "lanes", "sidewalk"]',
        "bands.share": "[20, 10, 50, 20]",
        "sidewalks": "75",
        "streetlights": "50",
        "major_road": "1",
        "tree_coverage": "30",
    }
    assert stored(tables["lot"]["id"].iloc[0])["tree_coverage"] == "12.5"
    with psycopg.connect(dsn) as conn:
        catalog = conn.execute(
            "SELECT element_type::text, value_type::text, unit "
            "FROM reimagina_urbano.attribute_catalog WHERE key = 'tree_coverage' "
            "ORDER BY 1"
        ).fetchall()
    # A park's too (its lot's): the amenity has the key, as a percentage.
    assert catalog == [
        ("amenity", "number", "%"),
        ("lot", "number", "%"),
        ("right_of_way", "number", "%"),
    ]


# ------------------------------------------------------------------------ append

APPEND_PARK = "d0000000-0000-0000-0000-000000000002"
APPEND_FIRE = "d0000000-0000-0000-0000-000000000003"
APPEND_STOP = "d0000000-0000-0000-0000-000000000004"


def append_tables() -> dict[str, gpd.GeoDataFrame]:
    """new_tables' four lots and its clinic, plus a park on the second lot, a fire
    station on the fourth and a bus stop."""
    tables = new_tables()
    extra = gpd.GeoDataFrame(
        {
            "id": [APPEND_PARK, APPEND_FIRE],
            "parent_id": [NEW_LOTS[1], NEW_LOTS[3]],
            "source_record_ref": ["IMIP:esp_pub:1", "IMIP:admon_pub:5"],
            "category": ["park", "fire_station"],
            "scian_code": [None, None],
            "num_workers": [None, None],
            "capacity": [1.0, 1.0],
            "name": [None, "Bomberos"],
            "area_m2": [2000.0, None],
            "tree_coverage": [35.0, None],
        },
        geometry=[lot_box(1).centroid, lot_box(3).centroid],
        crs=4326,
    )
    tables["amenity"] = pd.concat([tables["amenity"], extra], ignore_index=True)
    tables["bus_stop"] = gpd.GeoDataFrame(
        {
            "id": [APPEND_STOP],
            "parent_id": [None],
            "source_record_ref": ["IMIP:1"],
            "element_type": ["bus_stop"],
            "source": ["IMIP"],
            "name": ["AUTOTRANSPORTES URBANOS"],
        },
        geometry=gpd.points_from_xy([0.0005], [0.002]),
        crs=4326,
    )
    # The lots' canopy, to update: the first lot's changes, the third gets one.
    tables["lot"] = tables["lot"].assign(tree_coverage=[20.0, None, 5.0, 7.0])
    return tables


@pytest.fixture
def forked_baseline(new_baseline, dsn):
    """new_baseline with three lots and a fork that deletes the second."""
    write_new_baseline(count=3)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (NEW_FORK, PROJECT, NEW_BASELINE),
        )
        conn.execute("SET search_path = reimagina_urbano, public")
        add_state(conn, NEW_FORK, NEW_LOTS[1], deleted=True)
    return NEW_BASELINE


def append(**options) -> dict:
    tables = append_tables()
    return baseline_writer.append_baseline(
        PROJECT,
        NEW_BASELINE,
        {t: tables[t] for t in ("amenity", "bus_stop")},
        ingestion_nodes.BASELINE_ATTRIBUTES,
        updates={
            "lot": (tables["lot"], ["tree_coverage"]),
            "amenity": (tables["amenity"], ["tree_coverage"]),
        },
        **options,
    )


def outcomes(result: dict) -> list[tuple]:
    return [
        (r["element_type"], r["attribute"], r["outcome"], r["count"], r["examples"])
        for r in result["outcomes"]
    ]


def test_append_to_a_baseline_with_forks(forked_baseline, dsn):
    before = counts(dsn, NEW_BASELINE)
    fork_before = counts(dsn, NEW_FORK)
    expected = [
        ("amenity", None, "inserted", 1, ["IMIP:esp_pub:1"]),
        ("amenity", None, "already_present", 1, ["denue:11"]),
        # The baseline has three lots: the fire station's is not one.
        ("amenity", None, "missing_parent", 1, ["IMIP:admon_pub:5"]),
        # The fork deleted the park's lot; the park is there still.
        ("amenity", None, "parent_deleted_in_fork", 1, ["IMIP:esp_pub:1"]),
        # Updates concern the elements the baseline had: the park is new.
        ("amenity", "tree_coverage", "absent", 1, ["IMIP:esp_pub:1"]),
        ("bus_stop", None, "inserted", 1, ["IMIP:1"]),
        ("lot", "tree_coverage", "added", 1, ["1-A-2"]),
        ("lot", "tree_coverage", "updated", 1, ["1-A-0"]),
        ("lot", "tree_coverage", "absent", 1, ["1-A-3"]),
    ]
    assert "public_space" not in set(scenario.read_pois(NEW_FORK)["poi_type"])
    dry = append(dry_run=True)
    assert outcomes(dry) == expected
    assert counts(dsn, NEW_BASELINE) == before
    result = append()
    assert outcomes(result) == expected
    # The stops' source and name join the catalog; the amenity's keys were there.
    assert (result["attributes_added"], result["indicators_added"]) == (2, 0)
    # Two elements: the park with category, capacity, area and canopy, the stop
    # with source and name; one lot value added.
    assert counts(dsn, NEW_BASELINE) == (before[0] + 2, before[1] + 7)
    assert counts(dsn, NEW_FORK) == fork_before
    with psycopg.connect(dsn) as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM reimagina_urbano.elements WHERE id = %s",
                (APPEND_FIRE,),
            ).fetchone()[0]
            == 0
        )
        parent = conn.execute(
            "SELECT parent_element_id::text FROM reimagina_urbano.element_state "
            "WHERE scenario_id = %s AND element_id = %s",
            (NEW_BASELINE, APPEND_PARK),
        ).fetchone()[0]
    assert parent == NEW_LOTS[1]
    lots = by_id(
        scenario.read_scenario(NEW_BASELINE, ["land_use", "tree_coverage"])["lot"]
    )
    assert lots[NEW_LOTS[0]]["tree_coverage"] == 20
    assert lots[NEW_LOTS[2]]["tree_coverage"] == 5
    # Nothing else changed.
    assert lots[NEW_LOTS[0]]["land_use"] == "single_family"
    # The fork sees the new park through the baseline.
    assert "public_space" in set(scenario.read_pois(NEW_FORK)["poi_type"])
    # Again: nothing new.
    again = {(r[0], r[1], r[2]): r[3] for r in outcomes(append())}
    assert again == {
        ("amenity", None, "already_present"): 2,
        ("amenity", None, "missing_parent"): 1,
        ("amenity", "tree_coverage", "unchanged"): 1,
        ("bus_stop", None, "already_present"): 1,
        ("lot", "tree_coverage", "unchanged"): 2,
        ("lot", "tree_coverage", "absent"): 1,
    }
    assert counts(dsn, NEW_BASELINE) == (before[0] + 2, before[1] + 7)


def test_append_needs_a_baseline_and_known_attributes(forked_baseline):
    tables = append_tables()
    with pytest.raises(baseline_writer.BaselineScenarioError, match="is a fork"):
        baseline_writer.append_baseline(
            PROJECT,
            NEW_FORK,
            {"amenity": tables["amenity"]},
            ingestion_nodes.BASELINE_ATTRIBUTES,
        )
    with pytest.raises(baseline_writer.BaselineScenarioError, match="no attributes"):
        baseline_writer.append_baseline(
            PROJECT,
            NEW_BASELINE,
            {},
            ingestion_nodes.BASELINE_ATTRIBUTES,
            updates={"lot": (tables["lot"], ["canopy"])},
        )


def test_baseline_append_metric(forked_baseline, dsn, monkeypatch):
    from reimagina_test_port.ingestion import baseline, streets, transit

    tables = append_tables()
    monkeypatch.setattr(
        baseline,
        "build",
        lambda *_: {
            "lots": tables["lot"],
            "blocks": tables["block"],
            "amenities": tables["amenity"],
            "establishments": tables["establishment"],
            "report": {},
        },
    )
    monkeypatch.setattr(transit, "build", lambda *_: tables["bus_stop"])

    def no_streets(*_):
        raise AssertionError("appending does not fit the streets")

    monkeypatch.setattr(streets, "build", no_streets)
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    parameters = {
        "city": "mexicali",
        "project_id": PROJECT,
        "scenario_id": NEW_BASELINE,
        "element_types": ["amenity"],
        "categories": ["fire_station", "park"],
        "update_attributes": ["lot.tree_coverage"],
        "dry_run": True,
    }
    result = runner.run("reimagina_baseline_append", parameters=parameters).tables
    rows = result["reimagina_baseline_append"]
    assert rows[["element_type", "attribute", "outcome", "count"]].fillna(
        "-"
    ).values.tolist() == [
        ["amenity", "-", "inserted", 1],
        ["amenity", "-", "missing_parent", 1],
        ["amenity", "-", "parent_deleted_in_fork", 1],
        ["lot", "tree_coverage", "added", 1],
        ["lot", "tree_coverage", "updated", 1],
        ["lot", "tree_coverage", "absent", 1],
    ]
    assert rows["examples"].iloc[1] == "IMIP:admon_pub:5"
    assert rows["dry_run"].all()
    with psycopg.connect(dsn) as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM reimagina_urbano.elements WHERE id = %s",
                (APPEND_PARK,),
            ).fetchone()[0]
            == 0
        )
    for field, value in (
        ("categories", ["fire"]),
        ("update_attributes", ["tree_coverage"]),
        ("element_types", []),
    ):
        bad = {**parameters, field: value}
        if field == "element_types":
            bad["update_attributes"] = []
        with pytest.raises(GraphExecutionError) as failure:
            runner.run("reimagina_baseline_append", parameters=bad)
        assert isinstance(failure.value.__cause__, MetricInputError)


# ------------------------------------------------------------------ street network


@pytest.fixture
def offline_network(monkeypatch, tmp_path):
    """Mexicali with a local lake folder, one square of blocks and OSM a triangle."""
    import dataclasses

    from reimagina_test_port.ingestion import network
    from reimagina_test_port.ingestion.cities import CITIES

    city = CITIES["mexicali"]
    lake_folder = tmp_path / "lake"
    monkeypatch.setitem(
        CITIES,
        "mexicali",
        dataclasses.replace(
            city,
            streets=dataclasses.replace(city.streets, output_prefix=str(lake_folder)),
        ),
    )
    square = gpd.GeoSeries([box(-115.46, 32.61, -115.45, 32.62)], crs=4326)
    monkeypatch.setattr(
        lake,
        "read_parquet",
        lambda uri, columns: pd.DataFrame({"geometry": square.to_wkb()}),
    )
    nodes = pd.DataFrame(
        {"x": [0.0, 100.0, 0.0], "y": [0.0, 0.0, 100.0]},
        index=pd.Index([1, 2, 3], name="id"),
    )
    edges = pd.DataFrame(
        {"from": [1, 2, 3], "to": [2, 3, 1], "length": [100, 141.4, 100]}
    )
    monkeypatch.setattr(
        network,
        "osm_network",
        lambda blocks, crs, params, boundary, **_: (nodes, edges),
    )
    return lake_folder


def write_network(project_id: str, *, dry_run: bool) -> dict:
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": plugin.create_plugin()}
    )
    result = runner.run(
        "reimagina_street_network_write",
        parameters={
            "city": "mexicali",
            "project_id": project_id,
            "dry_run": dry_run,
        },
    ).tables
    return result["reimagina_street_network_write"].iloc[0].to_dict()


def test_street_network_write(dsn, network_uri, offline_network):
    from reimagina_test_port.indicators.accessibility.network import read_network

    dry = write_network(PROJECT, dry_run=True)
    assert dry["previous_road_network_uri"] == network_uri
    assert dry["road_network_uri"].startswith(str(offline_network))
    assert (dry["nodes"], dry["edges"]) == (3, 3)
    assert not offline_network.exists()  # nothing uploaded
    assert scenario.read_road_network_uri(BASELINE) == network_uri

    written = write_network(PROJECT, dry_run=False)
    assert written["road_network_uri"] == dry["road_network_uri"]  # named by contents
    assert scenario.read_road_network_uri(FORK) == written["road_network_uri"]
    tables = read_network(Path(written["road_network_uri"]))
    assert len(tables["nodes"]) == 3
    # Again: the same file is kept, the project already points at it.
    again = write_network(PROJECT, dry_run=False)
    assert again["previous_road_network_uri"] == written["road_network_uri"]


def test_street_network_write_unknown_project(dsn, offline_network):
    with pytest.raises(GraphExecutionError) as failure:
        write_network(str(uuid4()), dry_run=True)
    assert isinstance(failure.value.__cause__, MetricInputError)


# -------------------------------------------------------------- a child from files

CHILD = "60000000-0000-0000-0000-000000000000"
# What the child's changes package adds keeps its own database id.
CHILD_ADDED = {
    added_uuid(PROJECT, "lot", "l4"),
    added_uuid(PROJECT, "establishment", "e3"),
}
SEPARATE = "70000000-0000-0000-0000-000000000000"
TYPES = ("block", "lot", "amenity", "establishment")


def uid(element_type: str, name: str) -> str:
    return element_uuid(PROJECT, element_type, name)


def package_after(tmp_path, name: str, edit):
    """A package, and its tables with ``edit`` applied, as the project's writer tables."""
    package = read_package(build_package(tmp_path / name))
    package.report.raise_for_errors()
    base = package.to_writer_tables(PROJECT)
    edit(package.tables)
    return base, package.to_writer_tables(PROJECT)


def plan(tables: dict) -> None:
    """A child's changes: edits, a removal with its amenity, an addition."""
    lots = tables["lot"]
    lots.loc[lots["id"] == "l1", ["land_use", "cos"]] = ["commerce", 0.7]
    tables["lot"] = lots[lots["id"] != "l2"]
    tables["amenity"] = tables["amenity"][tables["amenity"]["id"] != "a1"]
    new_lot = tables["lot"].iloc[[0]].copy()
    new_lot[["id", "parent_id", "land_use", "area", "num_levels"]] = [
        "l4", "b2", "multifamily", 200.0, 3.0,
    ]  # fmt: skip
    new_lot["geometry"] = [box(2.5, 0, 3, 0.5)]
    tables["lot"] = gpd.GeoDataFrame(pd.concat([tables["lot"], new_lot]), crs=4326)
    shop = tables["establishment"].iloc[[0]].copy()
    shop[["id", "parent_id", "num_workers"]] = ["e3", "l4", 4.0]
    shop["geometry"] = [Point(2.7, 0.2)]
    est = tables["establishment"]
    est.loc[est["id"] == "e2", "num_workers"] = 9.0
    tables["establishment"] = gpd.GeoDataFrame(pd.concat([est, shop]), crs=4326)
    blocks = tables["block"]
    blocks.loc[blocks["id"] == "b2", "geometry"] = box(2, 0, 3, 1.1)


@pytest.fixture
def pair(new_baseline, dsn, tmp_path):
    """A baseline loaded from a package, a child of it and a separate baseline."""
    base, target = package_after(tmp_path, "p", plan)
    baseline_writer.write_baseline(
        PROJECT,
        NEW_BASELINE,
        base,
        ingestion_nodes.BASELINE_ATTRIBUTES,
        isolate_ids=True,
    )
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL), "
            "(%s, %s, NULL, NULL)",
            (CHILD, PROJECT, NEW_BASELINE, SEPARATE, PROJECT),
        )
    return base, target


def own_rows(dsn: str, scenario_id: str) -> dict:
    """The scenario's own rows: state (live or removed), attribute values, the
    elements it created and its interventions (element, operation, delta)."""
    with psycopg.connect(dsn) as conn:
        states = dict(
            conn.execute(
                "SELECT element_id::text, deleted_at IS NOT NULL "
                "FROM reimagina_urbano.element_state WHERE scenario_id = %s",
                (scenario_id,),
            ).fetchall()
        )
        values = conn.execute(
            "SELECT v.element_id::text, c.key, v.value_num IS NULL "
            "AND v.value_text IS NULL AND v.value_json IS NULL "
            "FROM reimagina_urbano.element_state_attribute_value v "
            "JOIN reimagina_urbano.attribute_catalog c ON c.id = v.attribute_id "
            "WHERE v.scenario_id = %s ORDER BY 1, 2",
            (scenario_id,),
        ).fetchall()
        own = {
            row[0]
            for row in conn.execute(
                "SELECT id::text FROM reimagina_urbano.elements "
                "WHERE origin_scenario_id = %s",
                (scenario_id,),
            )
        }
        interventions = conn.execute(
            "SELECT element_id::text, operation, attribute_delta "
            "FROM reimagina_urbano.intervention "
            "WHERE scenario_id = %s AND deleted_at IS NULL ORDER BY 1, 2",
            (scenario_id,),
        ).fetchall()
    return {
        "states": states,
        "values": values,
        "elements": own,
        "interventions": interventions,
    }


NOTHING_OWN = {"states": {}, "values": [], "elements": set(), "interventions": []}


def effective(scenario_id: str) -> dict[str, pd.DataFrame]:
    """The scenario's present elements, by id: type, parent, geometry, attributes."""
    keys = sorted({k for t in TYPES for k in CATALOGS[t].attributes})
    tables = scenario.read_scenario(scenario_id, keys)
    tables = {"lot": tables["lot"], "block": tables["block"]}
    for element_type in ("amenity", "establishment"):
        tables[element_type] = scenario.read_elements(scenario_id, [element_type], keys)
    out = {}
    for element_type, table in tables.items():
        frame = table.set_index("id").sort_index()
        frame["geometry"] = frame.geometry.normalize().to_wkt(rounding_precision=9)
        if "parent_id" not in frame:
            frame["parent_id"] = None
        columns = [c for c in ("parent_id", "geometry", *keys) if c in frame]
        frame = frame[columns].astype(object).where(frame[columns].notna(), None)
        out[element_type] = frame
    return out


def test_write_child_stores_only_the_differences(pair, dsn):
    _, target = pair
    # write_child itself can empty a value (a changes package cannot).
    est = target["establishment"]
    est.loc[est["id"] == uid("establishment", "e2"), "num_workers"] = None
    result = child_writer.write_child(PROJECT, CHILD, target)
    assert result.changes.summary() == {
        "block": {"add": 0, "update": 1, "remove": 0},
        "lot": {"add": 1, "update": 1, "remove": 1},
        "amenity": {"add": 0, "update": 0, "remove": 1},
        "establishment": {"add": 1, "update": 1, "remove": 0},
    }
    own = own_rows(dsn, CHILD)
    removed = {uid("lot", "l2"), uid("amenity", "a1")}
    live = {uid("block", "b2"), uid("lot", "l1"), uid("lot", "l4")} | {
        uid("establishment", "e2"),
        uid("establishment", "e3"),
    }
    assert {i for i, gone in own["states"].items() if gone} == removed
    assert {i for i, gone in own["states"].items() if not gone} == live
    # Only the elements it created are its own.
    assert own["elements"] == {uid("lot", "l4"), uid("establishment", "e3")}
    by_element = {}
    for element, key, empty in own["values"]:
        by_element.setdefault(element, {})[key] = empty
    # An edited element: only what changed; an emptied value is an all-NULL row.
    assert by_element[uid("lot", "l1")] == {"land_use": False, "cos": False}
    assert by_element[uid("establishment", "e2")] == {"num_workers": True}
    # Moved only: a state row and no values; nothing for the untouched ones.
    assert uid("block", "b2") not in by_element
    assert uid("lot", "l3") not in own["states"]
    assert {"land_use", "area", "num_levels"} <= set(by_element[uid("lot", "l4")])
    assert result.attribute_values == len(own["values"])
    # As the app: an addition with its values, an edit with what changed ({} when
    # only the geometry did), none for a removal.
    interventions = {e: (op, delta) for e, op, delta in own["interventions"]}
    assert result.interventions == len(own["interventions"]) == 5
    assert interventions[uid("lot", "l1")] == (
        "edit",
        {"land_use": "commerce", "cos": 0.7},
    )
    assert interventions[uid("establishment", "e2")] == ("edit", {"num_workers": None})
    assert interventions[uid("block", "b2")] == ("edit", {})
    op, delta = interventions[uid("lot", "l4")]
    assert op == "add" and delta["land_use"] == "multifamily"
    assert set(delta) == {k for k, v in by_element[uid("lot", "l4")].items() if not v}
    assert interventions[uid("establishment", "e3")][0] == "add"
    assert not removed & set(interventions)


STATISTICS_TABLES = ("elements", "element_state", "element_state_attribute_value")


def analyze_counts(dsn: str) -> dict[str, int]:
    """How many times each element table was analyzed by hand (ANALYZE)."""
    with psycopg.connect(dsn) as conn:
        return dict(
            conn.execute(
                "SELECT relname, analyze_count FROM pg_stat_user_tables "
                "WHERE schemaname = 'reimagina_urbano' AND relname = ANY(%s)",
                (list(STATISTICS_TABLES),),
            ).fetchall()
        )


def analyzed_since(dsn: str, before: dict[str, int]) -> bool:
    # The statistics view may show the ANALYZE a moment later.
    for _ in range(50):
        now = analyze_counts(dsn)
        if all(now[t] > before.get(t, 0) for t in STATISTICS_TABLES):
            return True
        time.sleep(0.1)
    return False


def test_writers_refresh_the_element_statistics(new_baseline, dsn, tmp_path):
    base, target = package_after(tmp_path, "p", plan)
    before = analyze_counts(dsn)
    baseline_writer.write_baseline(
        PROJECT, NEW_BASELINE, base, ingestion_nodes.BASELINE_ATTRIBUTES, dry_run=True
    )
    assert not analyzed_since(dsn, before)  # a dry run writes nothing
    baseline_writer.write_baseline(
        PROJECT, NEW_BASELINE, base, ingestion_nodes.BASELINE_ATTRIBUTES
    )
    assert analyzed_since(dsn, before)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (CHILD, PROJECT, NEW_BASELINE),
        )
    before = analyze_counts(dsn)
    child_writer.write_child(PROJECT, CHILD, target)
    assert analyzed_since(dsn, before)


def test_a_child_equals_a_baseline_loaded_with_the_package(pair, dsn):
    _, target = pair
    child_writer.write_child(PROJECT, CHILD, target)
    baseline_writer.write_baseline(
        PROJECT, SEPARATE, target, ingestion_nodes.BASELINE_ATTRIBUTES, isolate_ids=True
    )
    child, separate = effective(CHILD), effective(SEPARATE)
    for element_type in TYPES:
        pd.testing.assert_frame_equal(
            child[element_type], separate[element_type], check_dtype=False
        )
    assert uid("lot", "l2") not in child["lot"].index
    assert child["lot"].loc[uid("lot", "l1"), "land_use"] == "commerce"
    assert child["establishment"].loc[uid("establishment", "e2"), "num_workers"] == 9.0
    # The child does not touch its baseline.
    base = effective(NEW_BASELINE)
    assert uid("lot", "l2") in base["lot"].index
    assert base["lot"].loc[uid("lot", "l1"), "land_use"] == "single_family"


def test_loading_the_same_package_again_changes_nothing(pair, dsn):
    _, target = pair
    child_writer.write_child(PROJECT, CHILD, target)
    first, first_view = own_rows(dsn, CHILD), effective(CHILD)
    child_writer.write_child(PROJECT, CHILD, target)
    assert own_rows(dsn, CHILD) == first
    for element_type, frame in effective(CHILD).items():
        pd.testing.assert_frame_equal(frame, first_view[element_type])


def test_a_new_load_replaces_the_previous_one(pair, dsn, tmp_path):
    base, target = pair
    child_writer.write_child(PROJECT, CHILD, target)
    # Loading the base itself leaves the child with nothing of its own.
    result = child_writer.write_child(PROJECT, CHILD, base)
    assert result.changes.is_empty
    own = own_rows(dsn, CHILD)
    assert own == NOTHING_OWN


def test_a_dry_run_writes_nothing(pair, dsn):
    _, target = pair
    result = child_writer.write_child(PROJECT, CHILD, target, dry_run=True)
    assert not result.changes.is_empty and result.dry_run
    assert own_rows(dsn, CHILD) == NOTHING_OWN


def test_a_child_needs_a_childless_fork(pair, dsn):
    _, target = pair
    with pytest.raises(child_writer.ChildScenarioError, match="baseline"):
        child_writer.write_child(PROJECT, NEW_BASELINE, target)
    with pytest.raises(child_writer.ChildScenarioError, match="does not exist"):
        child_writer.write_child(PROJECT, str(uuid4()), target)
    with pytest.raises(child_writer.ChildScenarioError, match="belongs to project"):
        child_writer.write_child(str(uuid4()), CHILD, target)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (str(uuid4()), PROJECT, CHILD),
        )
    with pytest.raises(child_writer.ChildScenarioError, match="has forks"):
        child_writer.write_child(PROJECT, CHILD, target)


def test_a_target_without_parents_is_refused(pair, dsn):
    _, target = pair
    target = dict(target)
    target["block"] = target["block"][target["block"]["id"] != uid("block", "b2")]
    with pytest.raises(ChangeError, match="have no block"):
        child_writer.write_child(PROJECT, CHILD, target)
    assert own_rows(dsn, CHILD) == NOTHING_OWN


# ------------------------------------------------------------ loading through Lyra


def write_folder(tables: dict, folder, name: str):
    """A package folder holding ``tables`` (as ``read_package(...).tables``)."""
    folder.mkdir(parents=True)
    for element_type, table in tables.items():
        table.reset_index(drop=True).to_parquet(
            folder / CATALOGS[element_type].filename
        )
    write_manifest(folder, name)
    return folder


@pytest.fixture
def packages(tmp_path, monkeypatch):
    """A base package, a child's changes package (made from the whole city in
    ``child``), and the cache they live in."""
    monkeypatch.setenv(package_cache.CACHE_ENV_VAR, str(tmp_path / "cache"))
    source = read_package(build_package(tmp_path / "src"))
    base_tables = {t: table.copy() for t, table in source.tables.items()}
    plan(source.tables)
    base = package_cache.materialize(
        write_folder(base_tables, tmp_path / "base", "ciudad")
    )
    write_folder(source.tables, tmp_path / "child", "ciudad-plan")
    child = package_cache.materialize(
        changes_folder(
            tmp_path / "base", tmp_path / "child", tmp_path / "child_changes", PROJECT
        )
    )
    return base, child


def register(
    dsn: str, scenario_id: str, package, uri: str, *, with_hash: bool = True
) -> None:
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenario_file "
            "(scenario_id, kind, uri, content_hash) VALUES (%s, %s, %s, %s)",
            (
                scenario_id,
                package_cache.LOAD_PACKAGE_KIND,
                uri,
                package.content_hash if with_hash else None,
            ),
        )


def test_upload_registers_the_package_as_the_api(dsn):
    from reimagina_test_port.catalogs import package_upload

    def row():
        with psycopg.connect(dsn) as conn:
            return conn.execute(
                "SELECT uri, content_hash FROM reimagina_urbano.scenario_file "
                "WHERE scenario_id = %s AND kind = 'load_package'",
                (BASELINE,),
            ).fetchone()

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        package_upload.register(cur, PROJECT, BASELINE, "az://projects/a")
    assert row() == ("az://projects/a", None)
    # A new package replaces it and clears the hash the last load recorded.
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.scenario_file SET content_hash = 'h' "
            "WHERE scenario_id = %s",
            (BASELINE,),
        )
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        package_upload.register(cur, PROJECT, BASELINE, "az://projects/b")
    assert row() == ("az://projects/b", None)
    # The same statement by hand.
    with psycopg.connect(dsn) as conn:
        conn.execute(package_upload.register_sql(BASELINE, "az://projects/c"))
    assert row() == ("az://projects/c", None)

    other = "40000000-0000-0000-0000-000000000000"
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        with pytest.raises(package_upload.UploadError, match="not " + other):
            package_upload.register(cur, other, BASELINE, "az://projects/d")
        with pytest.raises(package_upload.UploadError, match="does not exist"):
            package_upload.register(cur, PROJECT, other, "az://projects/d")
        # A baseline takes a full package; a child (FORK) a changes one.
        with pytest.raises(package_upload.UploadError, match="loads a 'full'"):
            package_upload.check_scenario(cur, PROJECT, BASELINE, "changes")
        with pytest.raises(package_upload.UploadError, match="loads a 'changes'"):
            package_upload.check_scenario(cur, PROJECT, FORK, "full")
        package_upload.check_scenario(cur, PROJECT, FORK, "changes")
    assert row() == ("az://projects/c", None)


def test_a_load_is_recorded_and_a_new_package_clears_it(dsn):
    from reimagina_test_port.catalogs import package_upload
    from reimagina_test_port.ingestion import load_job

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        package_upload.register(cur, PROJECT, BASELINE, "az://projects/a")
    # The plan job records the hash: that alone is not a load.
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE reimagina_urbano.scenario_file SET content_hash = 'h' "
            "WHERE scenario_id = %s",
            (BASELINE,),
        )
    assert load_job.loaded_package(BASELINE) is None
    started = pd.Timestamp.now(tz="UTC").to_pydatetime()
    job = load_job.mark_loaded(BASELINE, "reimagina_baseline_load", started)
    assert load_job.loaded_package(BASELINE) == "h"
    with psycopg.connect(dsn) as conn:
        assert conn.execute(
            "SELECT scenario_id::text, execution_name, job_name, status, "
            "end_time IS NOT NULL FROM reimagina_urbano.job_run WHERE id = %s",
            (job,),
        ).fetchone() == (
            BASELINE,
            "test_port",
            "reimagina_baseline_load",
            "succeeded",
            True,
        )
    # A load that starts clears it; so does another package.
    load_job.clear_loaded(BASELINE)
    assert load_job.loaded_package(BASELINE) is None
    load_job.mark_loaded(BASELINE, "reimagina_baseline_load", started)
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        package_upload.register(cur, PROJECT, BASELINE, "az://projects/b")
    assert load_job.loaded_package(BASELINE) is None


def loading_runner() -> LocalRunner:
    return LocalRunner.from_definitions({"reimagina-test-port": plugin.create_plugin()})


def run_load(metric: str, plan_: lyra_adapter.LoadPlan, scenario_id: str, **extra):
    result = loading_runner().run(
        targets={
            "t": {
                "metric": metric,
                "inputs": plan_.targets_inputs(),
                "parameters": {
                    "project_id": PROJECT,
                    "scenario_id": scenario_id,
                    **plan_.parameters(),
                    **extra,
                },
            }
        },
        interventions=plan_.interventions,
    )
    return result.targets["t"].tables[metric]


def test_baseline_load_through_lyra_equals_the_direct_load(new_baseline, packages, dsn):
    base, _ = packages
    summary = run_load(
        "reimagina_baseline_load", lyra_adapter.baseline_plan(base), NEW_BASELINE
    )
    assert summary.iloc[0][["blocks", "lots", "amenities", "establishments"]].tolist() == [
        2, 3, 1, 2,
    ]  # fmt: skip
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, NULL, NULL)",
            (SEPARATE, PROJECT),
        )
    direct = read_package(base.path.parent.parent / "base")
    baseline_writer.write_baseline(
        PROJECT,
        SEPARATE,
        direct.to_writer_tables(PROJECT),
        ingestion_nodes.BASELINE_ATTRIBUTES,
        isolate_ids=True,
    )
    loaded, separate = effective(NEW_BASELINE), effective(SEPARATE)
    for element_type in TYPES:
        pd.testing.assert_frame_equal(
            loaded[element_type], separate[element_type], check_dtype=False
        )
    # The package's prefix never reaches the database; the file's id is the reference.
    with psycopg.connect(dsn) as conn:
        refs = {
            row[0]
            for row in conn.execute(
                "SELECT source_record_ref FROM reimagina_urbano.elements "
                "WHERE type = 'lot' AND origin_scenario_id IS NULL "
                "OR origin_scenario_id = %s",
                (NEW_BASELINE,),
            )
        }
    assert {"ciudad:l1", "ciudad:l2", "ciudad:l3"} <= refs
    assert not any(base.content_hash in (r or "") for r in refs)
    # A second run writes again (the node reads the database: Lyra does not reuse it).
    again = run_load(
        "reimagina_baseline_load", lyra_adapter.baseline_plan(base), NEW_BASELINE
    )
    assert again.iloc[0]["elements"] == summary.iloc[0]["elements"]


CHILD_GONE = {uid("lot", "l2"), uid("amenity", "a1")}


def test_child_through_lyra_equals_a_baseline_loaded_with_the_package(
    new_baseline, packages, dsn
):
    base, child = packages
    run_load("reimagina_baseline_load", lyra_adapter.baseline_plan(base), NEW_BASELINE)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL), "
            "(%s, %s, NULL, NULL)",
            (CHILD, PROJECT, NEW_BASELINE, SEPARATE, PROJECT),
        )
    register(dsn, NEW_BASELINE, base, str(base.path))
    register(dsn, CHILD, child, str(child.path))

    child_plan = lyra_adapter.child_plan(base, child, PROJECT)
    summary = run_load("reimagina_child_load", child_plan, CHILD).set_index(
        "element_type"
    )
    assert summary.loc["lot", ["added", "updated", "removed"]].tolist() == [1, 1, 1]

    # The same rows as the direct writer: only the differences.
    own = own_rows(dsn, CHILD)
    assert {i for i, gone in own["states"].items() if gone} == CHILD_GONE
    assert own["elements"] == CHILD_ADDED
    assert uid("lot", "l3") not in own["states"]
    operations = pd.Series([op for _, op, _ in own["interventions"]]).value_counts()
    assert operations.to_dict() == {"edit": 3, "add": 2}

    # And the same again: the child is replaced by identical rows (no intervention
    # twice).
    first = own_rows(dsn, CHILD)
    run_load("reimagina_child_load", child_plan, CHILD)
    assert own_rows(dsn, CHILD) == first

    # The child's whole city, with the added elements under their own ids.
    direct = read_package(child.path.parent.parent / "base")
    direct.tables |= apply_changes(
        direct.tables,
        read_package(child.path.parent.parent / "child_changes").tables,
        PROJECT,
    )
    baseline_writer.write_baseline(
        PROJECT,
        SEPARATE,
        direct.to_writer_tables(PROJECT),
        ingestion_nodes.BASELINE_ATTRIBUTES,
        isolate_ids=True,
    )
    loaded, separate = effective(CHILD), effective(SEPARATE)
    for element_type in TYPES:
        pd.testing.assert_frame_equal(
            loaded[element_type], separate[element_type], check_dtype=False
        )


def test_load_scenario_loads_a_baseline_then_its_child(new_baseline, packages, dsn):
    """The command's path: the plan job, then the load job built from its tables."""
    base, child = packages
    # As upload_package.py registers it: the uploaded folder, no hash yet.
    folder = base.path.parent.parent / "base"
    register(dsn, NEW_BASELINE, base, str(folder), with_hash=False)
    dry = load_job.load_scenario(NEW_BASELINE, dry_run=True)
    assert not dry.child and dry.project_id == PROJECT
    assert dry.written["dry_run"].tolist() == [True]
    assert effective(NEW_BASELINE)["lot"].empty

    done = load_job.load_scenario(NEW_BASELINE, dry_run=False)
    assert done.request["metric"] == load_job.BASELINE_LOAD_METRIC
    assert set(effective(NEW_BASELINE)["lot"].index) == {
        uid("lot", i) for i in ("l1", "l2", "l3")
    }

    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (CHILD, PROJECT, NEW_BASELINE),
        )
    register(dsn, CHILD, child, str(child.path))
    loaded = load_job.load_scenario(CHILD, dry_run=False)
    assert loaded.child and loaded.request["metric"] == load_job.CHILD_LOAD_METRIC
    summary = loaded.plan_summary.set_index("element_type")
    assert summary.loc["lot", ["added", "updated", "removed"]].tolist() == [1, 1, 1]
    own = own_rows(dsn, CHILD)
    assert {i for i, gone in own["states"].items() if gone} == CHILD_GONE
    assert own["elements"] == CHILD_ADDED


def test_load_scenario_needs_a_scenario(dsn):
    with pytest.raises(load_job.LoadJobError, match="does not exist"):
        load_job.load_scenario(str(uuid4()))


def test_the_load_plan_job_refuses_a_child_without_package(new_baseline, packages, dsn):
    base, _ = packages
    register(dsn, NEW_BASELINE, base, str(base.path))
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (CHILD, PROJECT, NEW_BASELINE),
        )
    with pytest.raises(GraphExecutionError) as failure:
        plan_tables(CHILD)
    assert isinstance(failure.value.__cause__, MetricInputError)
    assert "The scenario has no load package" in str(failure.value.__cause__)


def test_the_load_plan_job_refuses_a_whole_city_for_a_child(
    new_baseline, packages, dsn
):
    base, _ = packages
    register(dsn, NEW_BASELINE, base, str(base.path))
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (CHILD, PROJECT, NEW_BASELINE),
        )
    register(dsn, CHILD, base, str(base.path))
    with pytest.raises(GraphExecutionError) as failure:
        plan_tables(CHILD)
    assert "a child loads a changes package" in str(failure.value.__cause__)


def plan_tables(scenario_id: str) -> dict[str, pd.DataFrame]:
    result = loading_runner().run(
        targets={
            "t": {
                "metric": "reimagina_load_plan",
                "parameters": {"scenario_id": scenario_id},
            }
        }
    )
    return result.targets["t"].tables


def plan_from_tables(tables: dict[str, pd.DataFrame]) -> lyra_adapter.LoadPlan:
    """What a caller does with the plan job's result (``load_job.load_request``), back
    as a plan: ids per catalog and the interventions decoded from their JSON."""
    request = load_job.load_request(
        tables, project_id=PROJECT, scenario_id=NEW_BASELINE, child=False
    )
    assert set(request["inputs"]) == set(lyra_adapter.INPUT_NAMES.values())
    ids = {
        t: request["inputs"][lyra_adapter.INPUT_NAMES[t]]["ids"]
        for t in request["parameters"]["catalogs"]
    }
    return lyra_adapter.LoadPlan(
        ids, load_job.native_interventions(request["interventions"])
    )


def test_the_load_plan_job_gives_what_the_load_job_needs(new_baseline, packages, dsn):
    base, child = packages
    # A baseline: every element of its package, nothing else.
    register(dsn, NEW_BASELINE, base, str(base.path))
    tables = plan_tables(NEW_BASELINE)
    baseline = plan_from_tables(tables)
    assert baseline.ids == lyra_adapter.baseline_plan(base).ids
    assert baseline.interventions == []
    summary = tables["reimagina_load_plan_summary"].set_index("element_type")
    assert (
        summary.loc["lot", "elements"] == 3 and not summary.loc["junction", "present"]
    )

    run_load("reimagina_baseline_load", baseline, NEW_BASELINE)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO reimagina_urbano.scenarios VALUES (%s, %s, %s, NULL)",
            (CHILD, PROJECT, NEW_BASELINE),
        )
    register(dsn, CHILD, child, str(child.path))

    # A child: the plan the job returns loads the child like the adapter's own plan.
    tables = plan_tables(CHILD)
    summary = tables["reimagina_load_plan_summary"].set_index("element_type")
    assert summary.loc["lot", ["added", "updated", "removed"]].tolist() == [1, 1, 1]
    assert summary.loc["amenity", "present"] and summary.loc["amenity", "elements"] == 0
    from_job = plan_from_tables(tables)
    direct = lyra_adapter.child_plan(base, child, PROJECT)
    assert from_job.ids == direct.ids and from_job.catalogs == direct.catalogs
    assert {(i.catalog, i.revision) for i in from_job.interventions} == {
        (i.catalog, i.revision) for i in direct.interventions
    }
    run_load("reimagina_child_load", from_job, CHILD)
    own = own_rows(dsn, CHILD)
    assert {i for i, gone in own["states"].items() if gone} == CHILD_GONE
    assert own["elements"] == CHILD_ADDED


def test_the_load_plan_job_refuses_a_scenario_without_package(new_baseline, dsn):
    with pytest.raises(GraphExecutionError) as failure:
        plan_tables(NEW_BASELINE)
    assert "no load package" in str(failure.value.__cause__)


def test_the_plan_job_records_the_hash_of_a_package_registered_without_it(
    new_baseline, packages, dsn
):
    base, _ = packages
    # The API registers the folder without reading it: no hash yet.
    folder = base.path.parent.parent / "base"  # the uploaded folder, not the cache
    register(dsn, NEW_BASELINE, base, str(folder), with_hash=False)
    tables = plan_tables(NEW_BASELINE)
    with psycopg.connect(dsn) as conn:
        recorded = conn.execute(
            "SELECT content_hash FROM reimagina_urbano.scenario_file "
            "WHERE scenario_id = %s",
            (NEW_BASELINE,),
        ).fetchone()[0]
    assert recorded == base.content_hash
    assert (
        tables["reimagina_load_plan_ids"]["record_id"]
        .str.startswith(base.content_hash + ":")
        .all()
    )
    # Any other worker finds the package by that hash.
    assert package_cache.registered_uri(base.content_hash) == str(folder)


def add_json_element(conn, scenario_id, element_id, element_type, wkt, attrs):
    """An element (if new) with a state in ``scenario_id`` and JSON attributes."""
    conn.execute(
        "INSERT INTO elements VALUES (%s, NULL, %s, NULL, NULL, NULL) "
        "ON CONFLICT DO NOTHING",
        (element_id, element_type),
    )
    add_state(conn, scenario_id, element_id, wkt=wkt)
    for key, value in attrs.items():
        conn.execute(
            "INSERT INTO element_state_attribute_value "
            "(scenario_id, element_id, attribute_id, value_json) "
            "SELECT %s, %s, id, %s::jsonb FROM attribute_catalog "
            "WHERE element_type = %s AND key = %s",
            (scenario_id, element_id, json.dumps(value), element_type, key),
        )


STREET = [f"c0000000-0000-0000-0000-00000000000{i}" for i in range(5)]
LINE = "LINESTRING(0 0, 0.001 0)"


def network_value(i: int) -> dict:
    return {"edges": [[i, i + 1, 100.0]], "nodes": [[i, 0.0, 0.0], [i + 1, 0.001, 0.0]]}


def axis_value(shift: float) -> dict:
    return {"type": "LineString", "coordinates": [[0.0, shift], [0.001, shift]]}


def test_street_network_reads_stored_and_own_axes(dsn):
    with psycopg.connect(dsn) as conn:
        conn.execute("SET search_path = reimagina_urbano, public")
        conn.execute(
            "INSERT INTO attribute_catalog (element_type, key, value_type) VALUES "
            "('right_of_way', 'network', 'json'), ('right_of_way', 'axis', 'json'), "
            "('right_of_way', 'width_m', 'json')"
        )
        for i in range(4):
            add_json_element(
                conn,
                BASELINE,
                STREET[i],
                "right_of_way",
                LINE,
                {"network": network_value(i), "axis": axis_value(0.0)},
            )
        # Fork: street 0 only changes its width (the API copies its state), street 1
        # moves its axis, street 2 is deleted, street 4 is new; street 3 is untouched.
        add_json_element(conn, FORK, STREET[0], "right_of_way", LINE, {"width_m": 12})
        add_json_element(
            conn, FORK, STREET[1], "right_of_way", LINE, {"axis": axis_value(0.0005)}
        )
        add_state(conn, FORK, STREET[2], wkt=LINE, deleted=True)
        add_json_element(
            conn, FORK, STREET[4], "right_of_way", LINE, {"axis": axis_value(0.001)}
        )
    rows = scenario.read_street_network(FORK)
    # The baseline's axis, whether or not the fork has one of its own.
    base_axis = {row[0]: row[4] and json.loads(row[4]) for row in rows}
    assert base_axis[STREET[1]] == axis_value(0.0)
    assert base_axis[STREET[4]] is None
    got = {
        row[0]: (json.loads(row[1]) if row[1] else None, json.loads(row[2]), row[3])
        for row in rows
    }
    assert set(got) == {STREET[0], STREET[1], STREET[3], STREET[4]}
    # Kept as stored: the baseline's axis, not the fork's own.
    assert got[STREET[0]] == (network_value(0), axis_value(0.0), False)
    assert got[STREET[3]] == (network_value(3), axis_value(0.0), False)
    # Sewn: an axis of the fork's own (the stored edges are read but not used).
    assert got[STREET[1]] == (network_value(1), axis_value(0.0005), True)
    assert got[STREET[4]] == (None, axis_value(0.001), True)
    # The baseline's streets: all stored, none its own.
    base = scenario.read_street_network(BASELINE)
    assert len(base) == 4 and not any(row[3] for row in base)


GATE = [f"d0000000-0000-0000-0000-00000000000{i}" for i in range(6)]


def test_own_gates_are_the_new_or_moved_ones(dsn):
    here, moved = "POINT(0.0005 0.0005)", "POINT(0.0005 0.0006)"  # ~11 m apart
    with psycopg.connect(dsn, autocommit=True) as conn:
        # The schema's enum predates gate (test_catalog_upsert_needs_the_element_types).
        conn.execute("ALTER TYPE reimagina_urbano.element_type ADD VALUE 'gate'")
    with psycopg.connect(dsn) as conn:
        conn.execute("SET search_path = reimagina_urbano, public")
        conn.execute(
            "INSERT INTO attribute_catalog (element_type, key, value_type) VALUES "
            "('gate', 'open', 'json'), ('gate', 'source_id', 'json')"
        )
        for gate in GATE[:3]:
            add_json_element(conn, BASELINE, gate, "gate", here, {"source_id": 1})
        # 0: edited, not moved (the API copied its state): not new.
        add_json_element(conn, FORK, GATE[0], "gate", here, {"source_id": 2})
        # 1: moved; 2: moved, with open false (open is not read: a gate is open).
        add_json_element(conn, FORK, GATE[1], "gate", moved, {})
        add_json_element(conn, FORK, GATE[2], "gate", moved, {"open": False})
        # 3, 4, 5: new.
        add_json_element(conn, FORK, GATE[3], "gate", here, {})
        add_json_element(conn, FORK, GATE[4], "gate", here, {"open": False})
        add_json_element(conn, FORK, GATE[5], "gate", here, {"open": True})
        # 3 belongs to an element with an outline, which only the baseline has.
        parent = "b0000000-0000-0000-0000-0000000000ff"
        outline = "POLYGON((0 0, 0.001 0, 0.001 0.001, 0 0.001, 0 0))"
        add_json_element(conn, BASELINE, parent, "block", outline, {})
        conn.execute(
            "UPDATE elements SET parent_element_id = %s WHERE id = %s",
            (parent, GATE[3]),
        )
    got = {row[0]: row[1:] for row in scenario.read_own_gates(FORK)}
    assert set(got) == set(GATE[1:])
    lon, lat, without_parent = got[GATE[1]]
    assert (lon, lat) == pytest.approx((0.0005, 0.0006))
    assert without_parent is None
    assert json.loads(got[GATE[3]][2])["type"] == "Polygon"
    assert scenario.read_own_gates(BASELINE) == []


def test_walls_are_the_fraccionamientos_and_the_accesses(dsn):
    with psycopg.connect(dsn, autocommit=True) as conn:
        for kind in ("gate", "neighborhood"):
            conn.execute(
                f"ALTER TYPE reimagina_urbano.element_type "
                f"ADD VALUE IF NOT EXISTS '{kind}'"
            )
    square = "POLYGON((0 0, 0.001 0, 0.001 0.001, 0 0.001, 0 0))"
    with psycopg.connect(dsn) as conn:
        conn.execute("SET search_path = reimagina_urbano, public")
        conn.execute(
            "INSERT INTO attribute_catalog (element_type, key, value_type) "
            "VALUES ('neighborhood', 'source_fid', 'json')"
        )
        fraccionamiento, macroblock, gate = GATE[:3]
        add_json_element(
            conn, BASELINE, fraccionamiento, "neighborhood", square, {"source_fid": 1}
        )
        add_json_element(conn, BASELINE, macroblock, "neighborhood", square, {})
        add_json_element(conn, BASELINE, gate, "gate", "POINT(0.0005 0)", {})
    for scenario_id in (BASELINE, FORK):
        outlines, gates = scenario.read_walls(scenario_id)
        assert [json.loads(o)["type"] for o in outlines] == ["Polygon"]
        assert gates == [pytest.approx((0.0005, 0.0))]


# ------------------------------------------------------------ scenario updated_at


def updated_at(dsn: str, scenario_id: str):
    with psycopg.connect(dsn) as conn:
        return conn.execute(
            "SELECT updated_at FROM reimagina_urbano.scenarios WHERE id = %s",
            (scenario_id,),
        ).fetchone()[0]


def test_a_baseline_load_marks_the_scenario_changed(new_baseline, dsn):
    # The API caches a baseline's responses by its updated_at (base_cache).
    before = updated_at(dsn, NEW_BASELINE)
    write_new_baseline(dry_run=True)
    assert updated_at(dsn, NEW_BASELINE) == before
    write_new_baseline()
    assert updated_at(dsn, NEW_BASELINE) > before


def test_a_child_load_marks_the_child_changed(pair, dsn):
    _, target = pair
    before = updated_at(dsn, CHILD)
    child_writer.write_child(PROJECT, CHILD, target)
    assert updated_at(dsn, CHILD) > before


def test_indicators_mark_the_scenario_changed_only_when_they_change(dsn):
    before = updated_at(dsn, BASELINE)
    write(BASELINE)
    written = updated_at(dsn, BASELINE)
    assert written > before
    write(BASELINE)  # nothing changes
    assert updated_at(dsn, BASELINE) == written
