"""Fraccionamientos in load packages: neighborhood and gate catalogs, a block's
optional parent, and the tables made from the source layers."""

import geopandas as gpd
import pandas as pd
import pytest
from package_fixtures import changes_between
from shapely.geometry import Point, box
from test_apply import PROJECT, changes, row, uid
from test_catalogs import build, frame

from reimagina_test_port.catalogs.apply import apply_changes
from reimagina_test_port.catalogs.changes import diff
from reimagina_test_port.catalogs.package import read_package
from reimagina_test_port.ingestion import fraccionamientos

CRS = "EPSG:4326"


def neighborhoods() -> gpd.GeoDataFrame:
    return frame(
        [{"id": "n1", "name": "Sección Uno", "source_fid": 1.0, "wall_height_m": 2.5}],
        [box(-0.1, -0.1, 1.1, 1.1)],
    )


def gates(parent="n1") -> gpd.GeoDataFrame:
    return frame(
        [{"id": "g1", "parent_id": parent, "source_id": 1.0}], [Point(0.5, -0.1)]
    )


def blocks(parents=("n1", None)) -> gpd.GeoDataFrame:
    return frame(
        [{"id": "b1", "parent_id": parents[0]}, {"id": "b2", "parent_id": parents[1]}],
        [box(0, 0, 1, 1), box(2, 0, 3, 1)],
    )


def with_fraccionamientos(folder, **tables):
    return build(
        folder,
        **{"neighborhoods": neighborhoods(), "gates": gates(), "blocks": blocks()}
        | tables,
    )


# ------------------------------------------------------------------- reading


def test_a_block_may_hang_from_a_neighborhood_or_from_nothing(tmp_path):
    package = read_package(with_fraccionamientos(tmp_path / "p"))
    package.report.raise_for_errors()
    by_id = package.tables["block"].set_index("id")["parent_id"]
    assert by_id["b1"] == "n1" and pd.isna(by_id["b2"])
    assert package.tables["gate"]["parent_id"].tolist() == ["n1"]
    assert package.tables["neighborhood"]["name"].tolist() == ["Sección Uno"]


def test_a_package_without_fraccionamientos_still_reads(tmp_path):
    read_package(build(tmp_path / "p")).report.raise_for_errors()


def test_a_block_under_a_missing_neighborhood_is_an_orphan(tmp_path):
    folder = with_fraccionamientos(tmp_path / "p", blocks=blocks(("n9", None)))
    assert "orphan" in read_package(folder).report.codes()


def test_a_block_parent_needs_the_neighborhoods_file(tmp_path):
    folder = with_fraccionamientos(tmp_path / "p", neighborhoods=None, gates=None)
    assert "orphan" in read_package(folder).report.codes()


def test_a_gate_needs_its_neighborhood(tmp_path):
    folder = with_fraccionamientos(tmp_path / "p", gates=gates(parent=None))
    assert "missing_parent_id" in read_package(folder).report.codes()


def test_the_writer_keeps_a_missing_parent_missing(tmp_path):
    package = read_package(with_fraccionamientos(tmp_path / "p"))
    tables = package.to_writer_tables(PROJECT)
    by_id = dict(
        zip(tables["block"]["source_record_ref"], tables["block"]["parent_id"])
    )
    assert by_id["demo:b1"] == uid("neighborhood", "n1")
    assert by_id["demo:b2"] is None


# ------------------------------------------------------------------- changes


@pytest.fixture
def base(tmp_path):
    package = read_package(with_fraccionamientos(tmp_path / "base"))
    package.report.raise_for_errors()
    return package.tables


def test_deleting_a_neighborhood_keeps_its_blocks_and_deletes_its_gates(tmp_path, base):
    files = {
        "neighborhoods.parquet": [
            row("neighborhood", uid("neighborhood", "n1"), "delete")
        ]
    }
    target = apply_changes(base, changes(tmp_path, files), PROJECT)
    assert target["neighborhood"].empty and target["gate"].empty
    assert set(target["block"]["id"]) == {"b1", "b2"}
    assert target["block"]["parent_id"].isna().all()
    assert set(target) == {"neighborhood", "gate", "block"}  # lots stay as they are
    assert not diff(base, target).problems


def test_an_added_block_can_hang_from_a_neighborhood(tmp_path, base):
    added = row(
        "block",
        "c7aa1ae8-d06c-558c-a19d-2e4caa860da5",
        "add",
        parent_element_id=uid("neighborhood", "n1"),
        geometry=box(0.2, 0.2, 0.4, 0.4),
    )
    target = apply_changes(
        base, changes(tmp_path, {"blocks.parquet": [added]}), PROJECT
    )
    by_id = target["block"].set_index("id")["parent_id"]
    assert by_id["@c7aa1ae8-d06c-558c-a19d-2e4caa860da5"] == "n1"


def test_a_child_that_moves_blocks_into_a_neighborhood_round_trips(tmp_path, base):
    goal = dict(base)
    goal["block"] = base["block"].assign(parent_id=["n1", "n1"])
    package_tables = changes_between(base, goal, PROJECT)
    assert package_tables["block"]["op"].tolist() == ["edit"]
    target = apply_changes(
        base, package_tables_as_read(tmp_path, package_tables), PROJECT
    )
    assert target["block"]["parent_id"].tolist() == ["n1", "n1"]


def package_tables_as_read(tmp_path, tables):
    from package_fixtures import write_changes

    package = read_package(write_changes(tables, tmp_path / "c", "plan"))
    package.report.raise_for_errors()
    return package.tables


# ------------------------------------------------------------------- source layers


def layers():
    polygons = gpd.GeoDataFrame(
        {"FID": [7, 8], "ETP_SECC_A": ["SECCION  ALMANSA", None]},
        geometry=[
            box(-115.40, 32.60, -115.39, 32.61),
            box(-115.38, 32.60, -115.37, 32.61),
        ],
        crs=CRS,
    )
    points = gpd.GeoDataFrame(
        {"id": [7, 7, 8]},
        geometry=[
            Point(-115.395, 32.60),
            Point(-115.40, 32.605),
            Point(-115.375, 32.60),
        ],
        crs=CRS,
    )
    return polygons, points


def test_the_source_layers_become_neighborhoods_and_gates():
    tables = fraccionamientos.read(*layers(), set_key="condesa")
    n = tables.neighborhoods.set_index("id")
    assert n.loc["fraccionamiento:7", "name"] == "Sección Almansa"
    assert n.loc["fraccionamiento:8", "name"] == "Fraccionamiento 8"
    assert n["wall_height_m"].eq(2.5).all()
    assert tables.gates["id"].tolist() == [
        "fraccionamiento:7:acceso:0",
        "fraccionamiento:7:acceso:1",
        "fraccionamiento:8:acceso:0",
    ]
    assert tables.gates["parent_id"].tolist() == [
        "fraccionamiento:7",
        "fraccionamiento:7",
        "fraccionamiento:8",
    ]


def test_an_access_without_fraccionamiento_is_refused():
    polygons, points = layers()
    points.loc[0, "id"] = 99
    with pytest.raises(ValueError, match="99"):
        fraccionamientos.read(polygons, points, set_key="condesa")


def test_a_block_goes_to_the_fraccionamiento_covering_most_of_it():
    polygons, points = layers()
    tables = fraccionamientos.read(polygons, points, set_key="condesa")
    city_blocks = gpd.GeoDataFrame(
        geometry=[
            box(-115.399, 32.601, -115.398, 32.602),  # inside 7
            box(-115.3905, 32.601, -115.3885, 32.602),  # a quarter in 7: too little
            box(-115.36, 32.601, -115.359, 32.602),  # outside
        ],
        crs=CRS,
    )
    parents = fraccionamientos.block_parents(city_blocks, tables.neighborhoods)
    assert parents.tolist() == ["fraccionamiento:7", None, None]
