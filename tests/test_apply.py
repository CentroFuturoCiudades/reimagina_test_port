"""A child's changes package: reading it (as the API's export writes it: plain parquet,
WKB geometry) and applying it to its base's package."""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box
from test_catalogs import build

from reimagina_test_port.catalogs.apply import (
    ChangesError,
    apply_changes,
    changes_between,
)
from reimagina_test_port.catalogs.changes import diff
from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.catalogs.ids import element_uuid
from reimagina_test_port.catalogs.package import read_package, write_changes

PROJECT = "10000000-0000-0000-0000-000000000000"
FILES = {c.filename: t for t, c in CATALOGS.items()}
NEW_LOT = "0298e024-aa17-5168-9ec9-74d23718786d"
NEW_BLOCK = "c7aa1ae8-d06c-558c-a19d-2e4caa860da5"


def uid(element_type: str, name: str) -> str:
    return element_uuid(PROJECT, element_type, name)


def row(element_type: str, element_id: str, op: str, **values) -> dict:
    return {"element_id": element_id, "element_type": element_type, "op": op} | values


def write(folder: Path, files: dict[str, list[dict]], *, wkb: bool = True) -> Path:
    """A changes package as the API's export writes it: plain parquet, the geometry
    as WKB (``wkb=False``: GeoParquet in EPSG:4326)."""
    folder.mkdir(parents=True)
    catalogs = {}
    for filename, rows in files.items():
        frame = pd.DataFrame(rows)
        geometry = gpd.GeoSeries(
            frame.pop("geometry") if "geometry" in frame else [None] * len(frame),
            crs=4326,
        )
        if wkb:
            frame["geometry"] = geometry.to_wkb()
            frame.to_parquet(folder / filename)
        else:
            gpd.GeoDataFrame(frame, geometry=geometry).to_parquet(folder / filename)
        catalogs[FILES[filename]] = filename
    manifest = {"format": 1, "kind": "changes", "name": "plan", "catalogs": catalogs}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


@pytest.fixture
def base(tmp_path):
    package = read_package(build(tmp_path / "base"))
    package.report.raise_for_errors()
    return package.tables


def new_lot(**values) -> dict:
    return (
        row(
            "lot",
            NEW_LOT,
            "add",
            parent_element_id=uid("block", "b2"),
            source_record_ref="scenario:82ff1786-4ece-4115-b9a2-6b96d6782f82",
            land_use="single_family",
            area=201.3,
            cos=0.7,
            num_levels=1,
            **{"housing.floor_share": 100, "housing.people_per_household": 3},
            geometry=box(2.5, 0, 3, 0.5),
        )
        | values
    )


# ------------------------------------------------------------------- reading


def test_a_changes_package_reads_the_apis_export(tmp_path):
    folder = write(tmp_path / "c", {"lots.parquet": [new_lot()]})
    package = read_package(folder)
    assert package.kind == "changes" and package.report.ok
    assert package.report.codes("warning") == {"crs_assumed"}
    lots = package.tables["lot"]
    assert lots.loc[0, "id"] == NEW_LOT and lots.loc[0, "op"] == "add"
    assert lots.loc[0, "parent_id"] == uid("block", "b2")
    assert lots.geometry[0].equals(box(2.5, 0, 3, 0.5))
    assert lots.loc[0, "cos"] == 0.7


def test_a_geoparquet_changes_package_needs_no_assumption(tmp_path):
    folder = write(tmp_path / "c", {"lots.parquet": [new_lot()]}, wkb=False)
    package = read_package(folder)
    assert package.report.ok and not package.report.warnings


def test_deletions_need_only_their_ids(tmp_path):
    folder = write(
        tmp_path / "c", {"lots.parquet": [row("lot", uid("lot", "l1"), "delete")]}
    )
    package = read_package(folder)
    assert package.report.ok, package.report.as_dict()


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        ([new_lot(op="move")], "bad_op"),
        ([new_lot(element_id="l9")], "bad_id"),
        ([new_lot(), new_lot()], "repeated_id"),
        ([new_lot(geometry=None)], "empty_geometry"),
        ([new_lot(parent_element_id=None)], "missing_parent_id"),
        ([new_lot(parent_element_id="b2")], "bad_parent_id"),
        ([new_lot(element_type="block")], "wrong_element_type"),
        ([new_lot(land_use="castle")], "value_not_in_catalog"),
        ([new_lot(cos=3.0)], "out_of_range"),
        ([new_lot(geometry=Point(2.6, 0.1))], "geometry_type"),
    ],
)
def test_a_bad_row_is_an_error(tmp_path, rows, code):
    package = read_package(write(tmp_path / "c", {"lots.parquet": rows}))
    assert code in package.report.codes(), package.report.as_dict()


def test_an_addition_needs_the_catalogs_required_columns(tmp_path):
    lot = new_lot()
    del lot["num_levels"]
    package = read_package(write(tmp_path / "c", {"lots.parquet": [lot]}))
    assert "missing_column" in package.report.codes()


def test_a_full_package_cannot_use_the_database_marker(tmp_path):
    lots = read_package(build(tmp_path / "src")).tables["lot"]
    lots.loc[0, "id"] = "@x"
    package = read_package(build(tmp_path / "p", lots=lots))
    assert "bad_id" in package.report.codes()


def test_a_marked_id_is_the_databases_already():
    assert element_uuid(PROJECT, "lot", "@" + NEW_LOT) == NEW_LOT


# ------------------------------------------------------------------ applying


def changes(tmp_path, files: dict[str, list[dict]]) -> dict[str, gpd.GeoDataFrame]:
    package = read_package(write(tmp_path / "c", files))
    package.report.raise_for_errors()
    return package.tables


def test_an_addition_keeps_its_id_and_hangs_from_the_base(tmp_path, base):
    target = apply_changes(
        base, changes(tmp_path, {"lots.parquet": [new_lot()]}), PROJECT
    )
    assert set(target) == {"lot"}
    lots = target["lot"].set_index("id")
    added = lots.loc["@" + NEW_LOT]
    assert added["parent_id"] == "b2" and added["land_use"] == "single_family"
    assert set(lots.index) == {"l1", "l2", "l3", "@" + NEW_LOT}


def test_an_edit_changes_only_what_it_brings(tmp_path, base):
    edit = row("lot", uid("lot", "l1"), "edit", land_use="office")
    lots = apply_changes(base, changes(tmp_path, {"lots.parquet": [edit]}), PROJECT)
    lot = lots["lot"].set_index("id").loc["l1"]
    before = base["lot"].set_index("id").loc["l1"]
    assert lot["land_use"] == "office"
    assert lot["cos"] == before["cos"] and lot["parent_id"] == "b1"
    assert lot.geometry.equals(before.geometry)


def test_an_edit_can_move_and_reshape(tmp_path, base):
    edit = row(
        "lot",
        uid("lot", "l1"),
        "edit",
        parent_element_id=uid("block", "b2"),
        geometry=box(2.5, 0.5, 3, 1),
    )
    target = apply_changes(base, changes(tmp_path, {"lots.parquet": [edit]}), PROJECT)
    lot = target["lot"].set_index("id").loc["l1"]
    assert lot["parent_id"] == "b2" and lot.geometry.equals(box(2.5, 0.5, 3, 1))


def test_deleting_a_block_deletes_what_hangs_from_it(tmp_path, base):
    files = {"blocks.parquet": [row("block", uid("block", "b1"), "delete")]}
    target = apply_changes(base, changes(tmp_path, files), PROJECT)
    assert set(target["block"]["id"]) == {"b2"}
    assert set(target["lot"]["id"]) == {"l3"}
    assert target["amenity"].empty  # a1 was on l2
    assert "establishment" not in target  # e1 and e2 are on l3: untouched
    summary = diff(base, target).summary()
    assert summary["lot"]["remove"] == 2 and summary["amenity"]["remove"] == 1


def test_an_addition_can_hang_from_another_addition(tmp_path, base):
    block = row("block", NEW_BLOCK, "add", geometry=box(4, 0, 5, 1))
    lot = new_lot(parent_element_id=NEW_BLOCK, geometry=box(4, 0, 4.5, 0.5))
    target = apply_changes(
        base,
        changes(tmp_path, {"blocks.parquet": [block], "lots.parquet": [lot]}),
        PROJECT,
    )
    lots = target["lot"].set_index("id")
    assert lots.loc["@" + NEW_LOT, "parent_id"] == "@" + NEW_BLOCK
    diff(base, target).raise_for_problems()


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (
            {"lots.parquet": [row("lot", NEW_LOT, "edit", land_use="office")]},
            "not in the base",
        ),
        (
            {"lots.parquet": [new_lot(element_id=uid("lot", "l1"))]},
            "already in the base",
        ),
        (
            {"lots.parquet": [new_lot(parent_element_id=NEW_BLOCK)]},
            "neither in the base nor added",
        ),
        (
            {
                "blocks.parquet": [row("block", uid("block", "b2"), "delete")],
                "lots.parquet": [new_lot()],
            },
            "added under a deleted parent",
        ),
        (
            {
                "blocks.parquet": [row("block", uid("block", "b1"), "delete")],
                "lots.parquet": [row("lot", uid("lot", "l1"), "edit", cos=0.9)],
            },
            "to edit are deleted",
        ),
    ],
)
def test_changes_that_do_not_fit_the_base_are_refused(tmp_path, base, files, message):
    with pytest.raises(ChangesError, match=message):
        apply_changes(base, changes(tmp_path, files), PROJECT)


def test_changes_between_two_cities_give_back_the_second(tmp_path, base):
    """What ``scripts/changes_package.py`` writes applies back to the same city."""
    target = {t: table.copy() for t, table in base.items()}
    lots = target["lot"]
    lots.loc[lots["id"] == "l1", "land_use"] = "office"
    target["lot"] = lots[lots["id"] != "l2"]
    target["amenity"] = target["amenity"].iloc[0:0]
    tables = changes_between(base, target, PROJECT)
    lot_ops = tables["lot"].set_index("element_id")["op"].to_dict()
    assert lot_ops == {uid("lot", "l1"): "edit", uid("lot", "l2"): "delete"}
    edit = tables["lot"].set_index("element_id").loc[uid("lot", "l1")]
    assert edit["land_use"] == "office" and pd.isna(edit["cos"])
    written = read_package(write_changes(tables, tmp_path / "c", "plan"))
    written.report.raise_for_errors()
    applied = apply_changes(base, written.tables, PROJECT)

    def changed(tables):
        return {
            t: c for t, c in diff(base, tables).summary().items() if any(c.values())
        }

    assert changed(applied) == changed(target)
    assert set(applied["lot"]["id"]) == {"l1", "l3"}


def test_a_city_that_empties_a_value_is_refused(base):
    """An edit cannot empty a value; writing it as a deletion plus an addition would
    also delete, in cascade, what hangs from the element (l2's amenity)."""
    target = {t: table.copy() for t, table in base.items()}
    lots = target["lot"]
    lots.loc[lots["id"] == "l2", "cos"] = None
    lots.loc[lots["id"] == "l1", "land_use"] = "office"  # a valid edit alongside
    with pytest.raises(ChangesError, match=r"1 lot\(s\).*emptied.*'l2 \(cos\)'"):
        changes_between(base, target, PROJECT)


def test_edits_of_several_elements_change_each_only_what_it_brings(tmp_path, base):
    files = {
        "lots.parquet": [
            row("lot", uid("lot", "l1"), "edit", land_use="office"),
            row("lot", uid("lot", "l3"), "edit", cos=0.9, geometry=box(2, 0, 2.4, 0.4)),
        ]
    }
    lots = apply_changes(base, changes(tmp_path, files), PROJECT)["lot"].set_index("id")
    before = base["lot"].set_index("id")
    assert lots.loc["l1", "land_use"] == "office"
    assert lots.loc["l1", "cos"] == before.loc["l1", "cos"]
    assert lots.geometry["l1"].equals(before.geometry["l1"])
    assert lots.loc["l3", "land_use"] == before.loc["l3", "land_use"]
    assert lots.loc["l3", "cos"] == 0.9
    assert lots.geometry["l3"].equals(box(2, 0, 2.4, 0.4))
    assert lots.loc["l2"].equals(before.loc["l2"])
