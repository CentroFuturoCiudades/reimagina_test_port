"""right_of_way ``major_road`` (IMIP's hierarchy, else OpenStreetMap's class) and the
blocks' ``major_road_length_500m``, by hand."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import LineString, box

from reimagina_test_port.indicators.streets.calculation import (
    MAJOR_ROAD_KEY,
    coverage_by_block,
)
from reimagina_test_port.ingestion import cities
from reimagina_test_port.ingestion.cities import RoadHierarchy, Source
from reimagina_test_port.ingestion.streets import major_roads

CRS = "EPSG:32611"
MEXICALI_YAML = Path(cities.__file__).parent / "mexicali.yaml"


def write_city(tmp_path: Path, name: str, change) -> Path:
    config = yaml.safe_load(MEXICALI_YAML.read_text(encoding="utf-8"))
    change(config)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


OSM_MAJOR = ("motorway", "trunk", "primary", "secondary")
HIERARCHY = RoadHierarchy(
    Source("unused"),
    type_column="JERARQUIA",
    major=("EJE RADIAL", "PRIMARIA"),
    max_distance_m=20,
)


def streets_and_classes():
    # Four parallel streets 100 m long, 1 km apart.
    lines = gpd.GeoSeries(
        [LineString([(0, y), (100, y)]) for y in (0, 1000, 2000, 3000)],
        index=["a", "b", "c", "d"],
        crs=CRS,
    )
    classes = pd.Series(
        ["residential", "primary", "primary", "residential"], index=lines.index
    )
    return lines, classes


def test_without_hierarchy_openstreetmap_decides():
    lines, classes = streets_and_classes()
    got = major_roads(lines, classes, OSM_MAJOR)
    assert got.to_list() == [0.0, 1.0, 1.0, 0.0]
    assert got.index.to_list() == ["a", "b", "c", "d"]


def test_the_hierarchy_decides_alone_where_there_is_one():
    lines, classes = streets_and_classes()
    imip = gpd.GeoDataFrame(
        {"JERARQUIA": ["EJE RADIAL", "COLECTORA"]},
        # 10 m from a, 10 m from b: within max_distance_m; c and d have none near.
        geometry=[
            LineString([(0, 10), (100, 10)]),
            LineString([(0, 1010), (100, 1010)]),
        ],
        crs=CRS,
    )
    got = major_roads(lines, classes, OSM_MAJOR, HIERARCHY, imip)
    # a: IMIP says major (OSM residential); b: IMIP says collector (OSM primary);
    # c: no IMIP line near, so not major (OSM primary does not count); d: none.
    assert got.to_list() == [1.0, 0.0, 0.0, 0.0]


def test_a_line_too_far_does_not_count():
    lines, classes = streets_and_classes()
    imip = gpd.GeoDataFrame(
        {"JERARQUIA": ["EJE RADIAL"]},
        geometry=[LineString([(0, 50), (100, 50)])],
        crs=CRS,
    )
    got = major_roads(lines, classes, OSM_MAJOR, HIERARCHY, imip)
    assert got.to_list() == [0.0] * 4


def test_a_class_openstreetmap_lacks_is_not_major():
    lines, _ = streets_and_classes()
    classes = pd.Series([None, "primary"], index=["a", "z"])
    assert major_roads(lines, classes, OSM_MAJOR).to_list() == [0.0] * 4


def test_major_road_length_in_the_neighbourhood():
    blocks = gpd.GeoDataFrame(
        geometry=[box(0, 0, 50, 50), box(5000, 0, 5050, 50)], crs=CRS
    )
    streets = gpd.GeoDataFrame(
        {
            "bike_lane": [False, False, False],
            "protected_bike_lane": [False, False, False],
            "streetlights": [np.nan] * 3,
            "tree_coverage": [np.nan] * 3,
            "sidewalks": [np.nan] * 3,
            # Within 500 m of the first block: a major street 100 m long and a minor
            # one; the third is far from both blocks and is not counted.
            "major_road": [1.0, 0.0, 1.0],
        },
        geometry=[
            LineString([(0, 100), (100, 100)]),
            LineString([(0, 200), (100, 200)]),
            LineString([(0, 9000), (100, 9000)]),
        ],
        crs=CRS,
    )
    got = coverage_by_block(blocks, streets, CRS)
    assert got[MAJOR_ROAD_KEY].iloc[0] == pytest.approx(100, abs=1)
    # No street around the second block: no value, not zero metres.
    assert np.isnan(got[MAJOR_ROAD_KEY].iloc[1])


def test_older_baselines_without_the_attribute_give_no_value():
    blocks = gpd.GeoDataFrame(geometry=[box(0, 0, 50, 50)], crs=CRS)
    streets = gpd.GeoDataFrame(
        {
            "bike_lane": [False],
            "protected_bike_lane": [False],
            "streetlights": [np.nan],
            "tree_coverage": [np.nan],
            "sidewalks": [np.nan],
        },
        geometry=[LineString([(0, 100), (100, 100)])],
        crs=CRS,
    )
    assert np.isnan(coverage_by_block(blocks, streets, CRS)[MAJOR_ROAD_KEY].iloc[0])


def test_mexicali_uses_openstreetmap_down_to_tertiary(tmp_path):
    preset = cities.from_yaml(write_city(tmp_path, "mexicali", lambda c: None))
    assert preset.road_hierarchy is None
    assert preset.streets.major_osm == (*OSM_MAJOR, "tertiary")


def hierarchy_section(config):
    config["sources"]["road_hierarchy"] = {
        "uri": "az://raw/imip/evial_mxli.shp",
        "params": {
            "type_column": "JERARQUIA",
            "major": ["EJE RADIAL", "PRIMARIA"],
            "max_distance_m": 20,
        },
    }


def test_a_road_hierarchy_is_read(tmp_path):
    preset = cities.from_yaml(write_city(tmp_path, "mexicali", hierarchy_section))
    assert preset.road_hierarchy.type_column == "JERARQUIA"
    assert preset.road_hierarchy.major == ("EJE RADIAL", "PRIMARIA")
    assert preset.road_hierarchy.source.uri.endswith("imip/evial_mxli.shp")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda c: c["sources"]["road_hierarchy"]["params"].update(major=[]),
            "must not be empty",
        ),
        (
            lambda c: c["sources"]["road_hierarchy"]["params"].update(max_distance_m=0),
            "must be > 0",
        ),
        (
            lambda c: c["sources"]["streets"]["params"].update(major_osm=["avenue"]),
            "unknown classes",
        ),
        (
            lambda c: c["sources"]["road_hierarchy"]["params"].pop("type_column"),
            "type_column",
        ),
    ],
)
def test_road_hierarchy_params_are_checked(tmp_path, change, message):
    def both(config):
        hierarchy_section(config)
        change(config)

    with pytest.raises(cities.CityConfigError, match=message):
        cities.from_yaml(write_city(tmp_path, "mexicali", both))
