"""Diagnostic block indicators: matching an external block layer to the baseline's."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from reimagina_test_port.ingestion import diagnostic

CRS = diagnostic.METRIC_CRS
X, Y = 640_000, 3_610_000  # inside Mexicali, in UTM 11N


def _source(geometries, **columns):
    data = {i.column: [1.0] * len(geometries) for i in diagnostic.INDICATORS}
    data.update(columns)
    return gpd.GeoDataFrame(data, geometry=geometries, crs=CRS)


def _blocks(geometries):
    return gpd.GeoDataFrame(
        {"id": [f"b{i}" for i in range(len(geometries))]}, geometry=geometries, crs=CRS
    )


def test_match_takes_the_source_block_that_covers_most():
    source = _source([box(X, Y, X + 100, Y + 100), box(X + 100, Y, X + 200, Y + 100)])
    # Mostly on the second source block.
    blocks = _blocks([box(X + 70, Y, X + 170, Y + 100)])
    matched = diagnostic.match(blocks, source)
    assert matched["source_index"].tolist() == [1]
    assert matched["coverage"].iloc[0] == pytest.approx(0.7)


def test_match_drops_blocks_covered_too_little():
    source = _source([box(X, Y, X + 100, Y + 100)])
    blocks = _blocks(
        [box(X + 60, Y, X + 160, Y + 100), box(X + 500, Y, X + 600, Y + 100)]
    )
    assert diagnostic.match(blocks, source, min_coverage=0.5).empty
    assert diagnostic.match(blocks, source, min_coverage=0.3)["id"].tolist() == ["b0"]


def test_match_reprojects_the_baseline_blocks():
    source = _source([box(X, Y, X + 100, Y + 100)])
    blocks = _blocks([box(X, Y, X + 100, Y + 100)]).to_crs(4326)
    matched = diagnostic.match(blocks, source)
    assert matched["iou"].iloc[0] == pytest.approx(1, abs=1e-6)


def test_extensive_values_are_split_and_intensive_copied():
    # One source block split in two baseline blocks, 30/70.
    source = _source(
        [box(X, Y, X + 100, Y + 100)], pop_affected_flood=[100.0], ndvi=[0.4]
    )
    blocks = _blocks([box(X, Y, X + 30, Y + 100), box(X + 30, Y, X + 100, Y + 100)])
    table = diagnostic.values(diagnostic.match(blocks, source), source)
    pop = table[table["key"] == "diag_pop_affected_flood"].set_index("id")["value"]
    ndvi = table[table["key"] == "diag_ndvi"].set_index("id")["value"]
    assert pop.to_dict() == pytest.approx({"b0": 30.0, "b1": 70.0})
    assert ndvi.to_dict() == pytest.approx({"b0": 0.4, "b1": 0.4})


def test_values_skip_missing():
    source = _source([box(X, Y, X + 100, Y + 100)], ndvi=[float("nan")])
    table = diagnostic.values(
        diagnostic.match(_blocks(source.geometry), source), source
    )
    assert "diag_ndvi" not in set(table["key"])
    assert len(table) == len(diagnostic.INDICATORS) - 1


def test_catalog_rows_are_the_diagnostic_block_indicators():
    from reimagina_test_port.ingestion import catalogs

    rows = catalogs.diagnostic_rows()
    assert [r[1] for r in rows] == [i.key for i in diagnostic.ALL_INDICATORS]
    assert {(r[0], r[4], r[5]) for r in rows} == {("block", "number", "diagnostic")}
    assert all(r[1].startswith("diag_") for r in rows)
    # Not mixed with the scenario indicators, whose keys a job writes.
    scenario_keys = {r[1] for r in catalogs.indicator_rows()}
    assert scenario_keys.isdisjoint(r[1] for r in rows)


def test_read_source_requires_every_column(tmp_path):
    path = tmp_path / "x.gpkg"
    _source([box(X, Y, X + 100, Y + 100)]).drop(columns="ndvi").to_file(
        path, layer="manzanas"
    )
    with pytest.raises(ValueError, match="ndvi"):
        diagnostic.read_source(str(path))


def test_uli_source_reads_and_writes_only_its_columns(tmp_path):
    path = tmp_path / "uli.gpkg"
    columns = {i.column: [2.0] for i in diagnostic.ULI_INDICATORS}
    gpd.GeoDataFrame(columns, geometry=[box(X, Y, X + 100, Y + 100)], crs=CRS).to_file(
        path, layer="manzanas"
    )
    source = diagnostic.read_source(str(path), indicators=diagnostic.ULI_INDICATORS)
    table = diagnostic.values(
        diagnostic.match(_blocks(source.geometry), source),
        source,
        diagnostic.ULI_INDICATORS,
    )
    assert table["key"].tolist() == [i.key for i in diagnostic.ULI_INDICATORS]
    offsets = {i.key: i.offset for i in diagnostic.ULI_INDICATORS}
    assert (table["value"] == 2.0 + table["key"].map(offsets)).all()
    keys = [i.key for i in diagnostic.ALL_INDICATORS]
    assert len(keys) == len(set(keys))
