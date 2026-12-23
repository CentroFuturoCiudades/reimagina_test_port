"""What a child changes with respect to its base."""

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box
from test_catalogs import build

from reimagina_test_port.catalogs.changes import ChangeError, diff
from reimagina_test_port.catalogs.package import read_package


@pytest.fixture
def tables(tmp_path):
    return read_package(build(tmp_path / "p")).tables


def copy(tables: dict) -> dict:
    return {name: table.copy() for name, table in tables.items()}


def test_equal_tables_have_no_changes(tables):
    result = diff(tables, copy(tables))
    assert result.is_empty and not result.problems
    assert all(
        c == {"add": 0, "update": 0, "remove": 0} for c in result.summary().values()
    )


def test_edits_list_what_changed(tables):
    target = copy(tables)
    lots = target["lot"]
    lots.loc[lots["id"] == "l1", ["land_use", "cos"]] = ["commerce", 0.7]
    lots.loc[lots["id"] == "l3", "parent_id"] = "b1"
    lots.loc[lots["id"] == "l2", "geometry"] = box(0.5, 0, 0.9, 0.5)
    result = diff(tables, target)
    result.raise_for_problems()
    changes = result.catalogs["lot"]
    assert changes.changed == {
        "l1": ("land_use", "cos"),
        "l2": ("geometry",),
        "l3": ("parent_id",),
    }
    assert changes.counts() == {"add": 0, "update": 3, "remove": 0}
    assert result.catalogs["block"].counts() == {"add": 0, "update": 0, "remove": 0}


def test_additions_and_removals(tables):
    target = copy(tables)
    # l2 and its amenity go; a new lot with an establishment arrives.
    target["lot"] = target["lot"][target["lot"]["id"] != "l2"]
    target["amenity"] = target["amenity"].iloc[0:0]
    new_lot = target["lot"].iloc[[0]].copy()
    new_lot["id"], new_lot["parent_id"] = "l4", "b2"
    new_lot["geometry"] = [box(2.5, 0, 3, 0.5)]
    target["lot"] = gpd.GeoDataFrame(
        __import__("pandas").concat([target["lot"], new_lot]), crs=4326
    )
    result = diff(tables, target)
    result.raise_for_problems()
    assert result.catalogs["lot"].counts() == {"add": 1, "update": 0, "remove": 1}
    assert result.catalogs["lot"].remove == ["l2"]
    assert result.catalogs["amenity"].remove == ["a1"]
    assert result.catalogs["lot"].add["id"].tolist() == ["l4"]


def test_nothing_changes_when_only_the_representation_differs(tables):
    target = copy(tables)
    # The same polygon starting its ring at another vertex.
    ring = list(target["lot"].geometry.iloc[0].exterior.coords)[:-1]
    target["lot"].loc[0, "geometry"] = Polygon(ring[1:] + ring[:1])
    # A number within the tolerance; the source reference is not compared.
    target["lot"].loc[0, "area"] = target["lot"]["area"].iloc[0] + 1e-13
    target["lot"].loc[0, "source_record_ref"] = "another:ref"
    assert diff(tables, target).is_empty


def test_json_attributes_compare_by_value(tmp_path):
    base = read_package(build(tmp_path / "p")).tables
    base["right_of_way"] = gpd.GeoDataFrame(
        {
            "id": ["r1"],
            "parent_id": [None],
            "source_record_ref": [None],
            "bands.use": ['["sidewalk","lanes"]'],
        },
        geometry=[box(0, 2, 1, 3)],
        crs=4326,
    )
    for key in ("bands.share", "bands.dir", "axis", "corridor", "network"):
        base["right_of_way"][key] = None
    for key in ("sidewalks", "streetlights", "major_road", "tree_coverage", "width_m"):
        base["right_of_way"][key] = float("nan")
    same = copy(base)
    same["right_of_way"]["bands.use"] = ['[ "sidewalk",  "lanes" ]']  # spaces only
    assert diff(base, same).is_empty
    other = copy(base)
    other["right_of_way"]["bands.use"] = ['["lanes","sidewalk"]']
    assert diff(base, other).catalogs["right_of_way"].changed == {"r1": ("bands.use",)}


def test_a_kept_element_must_have_its_parent(tables):
    target = copy(tables)
    # The block goes but its lots stay.
    target["block"] = target["block"][target["block"]["id"] != "b2"]
    result = diff(tables, target)
    assert result.problems and "have no block" in result.problems[0]
    with pytest.raises(ChangeError):
        result.raise_for_problems()
    # An element added under a parent nobody has.
    target = copy(tables)
    added = target["establishment"].iloc[[0]].copy()
    added["id"], added["parent_id"] = "e9", "nowhere"
    target["establishment"] = gpd.GeoDataFrame(
        __import__("pandas").concat([target["establishment"], added]), crs=4326
    )
    assert "e9" in diff(tables, target).problems[0]


def test_json_comparison_treats_pandas_na_as_null():
    import pandas as pd

    from reimagina_test_port.catalogs.changes import _different

    left = pd.Series([pd.NA, '{"a": 1}', None], dtype=object)
    right = pd.Series([None, '{"a": 1}', pd.NA], dtype=object)
    assert not _different("json", left, right).any()
