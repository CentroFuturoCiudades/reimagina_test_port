"""Load packages: contracts, reading, validation and ids (task1.2, H1)."""

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon, box

from reimagina_test_port.catalogs import contracts, package
from reimagina_test_port.catalogs.ids import element_uuid
from reimagina_test_port.catalogs.package import read_package, write_manifest

CRS = "EPSG:4326"


def frame(rows: list[dict], geometries: list) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(rows, geometry=geometries, crs=CRS)


def build(folder: Path, **changes) -> Path:
    """A small valid package: 2 blocks, 3 lots, 1 amenity, 2 establishments.
    ``changes[name]`` replaces a table (``None`` leaves its file out)."""
    squares = [box(0, 0, 1, 1), box(2, 0, 3, 1)]
    lots = [box(0, 0, 0.5, 0.5), box(0.5, 0, 1, 0.5), box(2, 0, 2.5, 0.5)]
    tables = {
        "blocks": frame(
            [{"id": "b1", "parent_id": None}, {"id": "b2", "parent_id": None}], squares
        ),
        "lots": frame(
            [
                {
                    "id": f"l{i}",
                    "parent_id": parent,
                    "land_use": use,
                    "area": 100.0,
                    "cos": 0.5,
                    "num_levels": 2.0,
                    "housing.floor_share": 100.0,
                }
                for i, (parent, use) in enumerate(
                    [("b1", "single_family"), ("b1", "amenity"), ("b2", "commerce")], 1
                )
            ],
            lots,
        ),
        "amenities": frame(
            [
                {
                    "id": "a1",
                    "parent_id": "l2",
                    "category": "park",
                    "scian_code": None,
                    "num_workers": 1,
                }
            ],
            [Point(0.75, 0.25)],
        ),
        "establishments": frame(
            [
                {
                    "id": "e1",
                    "parent_id": "l3",
                    "category": "pharmacy",
                    "scian_code": "464111",
                    "num_workers": 3,
                },
                {
                    "id": "e2",
                    "parent_id": "l3",
                    "category": "pharmacy",
                    "scian_code": "464111",
                    "num_workers": 2,
                },
            ],
            [Point(2.2, 0.2), Point(2.2, 0.2)],
        ),
    }
    tables |= changes
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table is not None:
            table.to_parquet(folder / f"{name}.parquet")
    write_manifest(folder, "demo")
    return folder


def edit(table: gpd.GeoDataFrame, **columns) -> gpd.GeoDataFrame:
    table = table.copy()
    for key, values in columns.items():
        table[key] = values
    return table


@pytest.fixture
def base(tmp_path):
    return build(tmp_path / "p")


def tables_of(folder: Path) -> dict[str, gpd.GeoDataFrame]:
    return {n: gpd.read_parquet(folder / f"{n}.parquet") for n in (
        "blocks", "lots", "amenities", "establishments")}  # fmt: skip


def errors(folder: Path, **options) -> set[str]:
    return read_package(folder, **options).report.codes()


# -------------------------------------------------------------------- valid


def test_a_valid_package(base):
    result = read_package(base)
    assert result.report.ok, result.report.issues
    assert result.report.counts == {
        "block": 2,
        "lot": 3,
        "amenity": 1,
        "establishment": 2,
    }
    assert result.name == "demo"
    assert result.tables["lot"].crs.to_epsg() == 4326
    # Optional columns the file lacks are present and empty.
    assert result.tables["lot"]["commerce_type"].isna().all()
    # The sector of an establishment is its SCIAN code's two first digits.
    assert set(result.tables["establishment"]["scian_sector"]) == {"46"}
    result.report.raise_for_errors()


def test_the_hash_names_the_content(base, tmp_path):
    first = read_package(base).content_hash
    assert read_package(base).content_hash == first
    # Same content, another folder: the same hash.
    other = build(tmp_path / "elsewhere")
    assert read_package(other).content_hash == first
    # One value changed: another hash.
    lots = gpd.read_parquet(other / "lots.parquet")
    lots.loc[0, "area"] = 101.0
    lots.to_parquet(other / "lots.parquet")
    assert read_package(other).content_hash != first


def test_other_crs_are_reprojected(tmp_path):
    folder = build(tmp_path / "p")
    blocks = gpd.read_parquet(folder / "blocks.parquet")
    blocks.set_crs(CRS).to_crs(3857).to_parquet(folder / "blocks.parquet")
    result = read_package(folder)
    assert result.tables["block"].crs.to_epsg() == 4326
    assert result.tables["block"].total_bounds[2] == pytest.approx(3, abs=1e-6)


def test_json_attributes_are_text(tmp_path):
    folder = build(tmp_path / "p")
    street = gpd.GeoDataFrame(
        {
            "id": ["r1", "r2"],
            "bands.use": [["sidewalk", "lanes"], None],
            "bands.share": ["[50, 50]", None],
        },
        geometry=[box(0, 2, 1, 3), box(2, 2, 3, 3)],
        crs=CRS,
    )
    street.to_parquet(folder / "right_of_way.parquet")
    write_manifest(folder, "demo")
    result = read_package(folder)
    assert result.report.ok
    use = result.tables["right_of_way"]["bands.use"]
    assert json.loads(use.iloc[0]) == ["sidewalk", "lanes"]
    assert use.iloc[1] is None


def test_the_tables_fit_their_provider_schema(base):
    result = read_package(base)
    for element_type, table in result.tables.items():
        provider = table.rename(columns={"id": "location_id"})
        contracts.CATALOGS[element_type].schema().validate(provider)


# -------------------------------------------------------------------- damaged


def test_missing_files_and_columns(tmp_path):
    folder = build(tmp_path / "a", lots=None)
    assert errors(folder) == {"missing_file"}
    lots = tables_of(build(tmp_path / "x"))["lots"].drop(columns=["cos"])
    assert errors(build(tmp_path / "b", lots=lots)) == {"missing_column"}
    blocks = tables_of(build(tmp_path / "y"))["blocks"].drop(columns=["id"])
    assert "missing_column" in errors(build(tmp_path / "c", blocks=blocks))


def test_a_package_without_crs(tmp_path):
    source = build(tmp_path / "x")
    lots = tables_of(source)["lots"].set_crs(None, allow_override=True)
    assert "no_crs" in errors(build(tmp_path / "p", lots=lots))


def test_repeated_ids(tmp_path):
    lots = tables_of(build(tmp_path / "x"))["lots"]
    repeated = edit(lots, id=["l1", "l1", "l3"])
    report = read_package(build(tmp_path / "p", lots=repeated)).report
    issue = next(i for i in report.errors if i.code == "repeated_id")
    assert (issue.catalog, issue.count, issue.examples) == ("lot", 1, ("l1",))
    # Across catalogs: an amenity with a lot's id.
    amenities = edit(tables_of(tmp_path / "x")["amenities"], id=["l1"])
    assert "repeated_id_across" in errors(build(tmp_path / "q", amenities=amenities))
    # Empty ids.
    blank = edit(lots, id=["l1", "", "l3"])
    assert "bad_id" in errors(build(tmp_path / "r", lots=blank))


def test_orphans_and_missing_parents(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    orphan = edit(source["lots"], parent_id=["b1", "b1", "gone"])
    folder = build(tmp_path / "p", lots=orphan)
    assert errors(folder) == {"orphan"}
    # Dropped: the lot, and the establishments of that lot, with a warning.
    result = read_package(folder, on_orphans="drop")
    assert result.report.ok
    assert result.report.codes("warning") >= {"orphan_dropped"}
    assert result.report.counts == {
        "block": 2,
        "lot": 2,
        "amenity": 1,
        "establishment": 0,
    }
    # A lot with no parent_id at all.
    parentless = edit(source["lots"], parent_id=["b1", None, "b2"])
    assert "missing_parent_id" in errors(build(tmp_path / "q", lots=parentless))


def test_vocabularies_and_ranges(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    odd = edit(source["lots"], land_use=["single_family", "castle", "commerce"])
    folder = build(tmp_path / "p", lots=odd)
    assert errors(folder) == {"value_not_in_catalog"}
    cleared = read_package(folder, clear_unknown_values=True)
    assert cleared.report.ok and "value_cleared" in cleared.report.codes("warning")
    assert cleared.tables["lot"]["land_use"].isna().tolist() == [False, True, False]
    # The database's own catalog can replace the static one.
    allowed = {("lot", "land_use"): ("single_family", "castle", "commerce")}
    assert read_package(folder, vocabularies=allowed).report.ok
    out = edit(source["lots"], cos=[0.5, 1.5, 0.2])
    assert errors(build(tmp_path / "q", lots=out)) == {"out_of_range"}


def test_geometries(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    lots = source["lots"].copy()
    lots.loc[1, "geometry"] = Point(0.75, 0.25)
    assert errors(build(tmp_path / "p", lots=lots)) == {"geometry_type"}
    lots.loc[1, "geometry"] = None
    assert "empty_geometry" in errors(build(tmp_path / "q", lots=lots))


BOW_TIE = Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])  # self-intersecting


def test_invalid_geometries_are_an_error_with_their_ids(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    lots = source["lots"].copy()
    lots.loc[2, "geometry"] = BOW_TIE
    folder = build(tmp_path / "p", lots=lots)
    result = read_package(folder)
    assert result.report.codes() == {"invalid_geometry"}
    issue = result.report.errors[0]
    assert issue.catalog == "lot" and issue.count == 1
    assert issue.examples == ("l3",)


def test_invalid_geometries_can_be_repaired(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    lots = source["lots"].copy()
    lots.loc[2, "geometry"] = BOW_TIE
    folder = build(tmp_path / "p", lots=lots)
    result = read_package(folder, repair_geometries=True)
    assert result.report.ok
    assert result.report.codes("warning") >= {"repaired_geometry"}
    table = result.tables["lot"]
    assert table.geometry.is_valid.all()
    assert table.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    # What was valid is left as it was.
    assert table.geometry.iloc[0].equals(source["lots"].geometry.iloc[0])


def test_legacy_manufacturing(tmp_path):
    source = tables_of(build(tmp_path / "x"))
    old = edit(
        source["establishments"],
        category=["manufacturing", "pharmacy"],
        scian_code=["311811", "464111"],
    )
    folder = build(tmp_path / "p", establishments=old)
    assert errors(folder) == {"value_not_in_catalog"}
    result = read_package(folder, upgrade_legacy=True)
    assert result.report.ok
    assert result.tables["establishment"]["category"].tolist() == [
        "manufacturing_food_textile",
        "pharmacy",
    ]


# -------------------------------------------------------------------- manifest


def test_manifest_problems(base):
    path = base / "manifest.json"
    manifest = json.loads(path.read_text())
    cases = {
        "unknown_catalog": manifest
        | {"catalogs": {**manifest["catalogs"], "tree": "t.parquet"}},
        "bad_manifest": manifest | {"format": 99},
    }
    for code, body in cases.items():
        path.write_text(json.dumps(body))
        assert errors(base) == {code}
    # A file name that leaves the folder.
    body = manifest | {"catalogs": {**manifest["catalogs"], "lot": "../lots.parquet"}}
    path.write_text(json.dumps(body))
    assert errors(base) == {"bad_manifest"}
    path.write_text("not json")
    assert errors(base) == {"bad_manifest"}


def test_a_folder_without_manifest_is_read_with_a_warning(base):
    (base / "manifest.json").unlink()
    result = read_package(base)
    assert result.report.ok
    assert result.report.codes("warning") == {"no_manifest"}
    assert result.name == base.name


def test_a_zip(base, tmp_path):
    archive = tmp_path / "demo.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for file in base.iterdir():
            zf.write(file, f"demo/{file.name}")  # a folder inside, as zips of a folder
    assert read_package(archive).content_hash == read_package(base).content_hash
    escape = tmp_path / "bad.zip"
    with zipfile.ZipFile(escape, "w") as zf:
        zf.writestr("../outside.parquet", b"x")
    with pytest.raises(ValueError, match="outside the package"):
        read_package(escape)
    big = tmp_path / "many.zip"
    with zipfile.ZipFile(big, "w") as zf:
        for i in range(package.MAX_ZIP_FILES + 1):
            zf.writestr(f"f{i}.txt", b"x")
    with pytest.raises(ValueError, match="too many"):
        read_package(big)


# -------------------------------------------------------------------- ids


def test_ids_belong_to_the_project(base):
    result = read_package(base)
    one = result.to_writer_tables("p1")
    two = result.to_writer_tables("p2")
    for element_type in ("block", "lot"):
        assert set(one[element_type]["id"]).isdisjoint(two[element_type]["id"])
    assert one["lot"]["id"].tolist() == [
        element_uuid("p1", "lot", f"l{i}") for i in (1, 2, 3)
    ]
    # Parents point at the project's own parents; the file's id stays traceable.
    blocks = set(one["block"]["id"])
    assert set(one["lot"]["parent_id"]) <= blocks
    assert one["lot"]["source_record_ref"].tolist() == ["demo:l1", "demo:l2", "demo:l3"]
    assert one["block"]["parent_id"].isna().all()
    # Stable: the same package in the same project gives the same ids.
    assert (
        result.to_writer_tables("p1")["lot"]["id"].tolist() == one["lot"]["id"].tolist()
    )


# -------------------------------------------------------------------- real folders

DATA = Path.home() / "Desktop/datos_Mexicali"


@pytest.mark.parametrize("name", ["plan_maestro", "mexicali_actualizado_oneway"])
def test_the_real_folders_validate(name):
    folder = DATA / name
    if not folder.exists():
        pytest.skip(f"{folder} is not here")
    # The real city has a few self-intersecting lots (Lyra refuses them).
    result = read_package(folder, upgrade_legacy=True, repair_geometries=True)
    assert result.report.ok, result.report.errors
    assert result.report.codes("warning") <= {
        "no_manifest",
        "legacy_upgraded",
        "repaired_geometry",
    }
