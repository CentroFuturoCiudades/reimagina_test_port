"""``street_geometry``: streets and junctions drawn by osm2streets (``build_native``).
Most tests use a fake engine; the one on the real engine needs Node and
``osm2streets-js`` (``npm install`` in ``src/reimagina_test_port/ingestion/osm2streets``)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import shapely

from reimagina_test_port.ingestion import street_geometry, streets
from reimagina_test_port.ingestion.cities import CITIES

ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------- native
# ``build_native``: osm2streets draws the section too.

USES = {"sidewalk", "lane", "bike_lane", "parking", "median"}


def line_roads(rows: list[tuple], crs: str = "EPSG:32611"):
    import geopandas as gpd

    return gpd.GeoDataFrame(
        [
            {
                "road_key": key,
                "from_node": a,
                "to_node": b,
                "road_type": kind,
                "name": None,
                "lanes": 2,
                "lanes_tagged": False,
                "lane_width_m": 3.0,
                "oneway": oneway,
            }
            for key, a, b, kind, oneway, _ in rows
        ],
        geometry=[g for *_, g in rows],
        crs=crs,
    )


def test_sidewalk_rules_leave_the_median_without_sidewalk():
    # A boulevard's two carriageways, 12 m apart and no lots between them: no
    # sidewalk on the sides facing each other.
    roads = line_roads(
        [
            ("a", 1, 2, "primary", True, shapely.LineString([(0, 0), (150, 0)])),
            ("b", 4, 3, "primary", True, shapely.LineString([(150, 12), (0, 12)])),
        ],
    )
    rules = street_geometry.sidewalk_rules(roads, gpd_lots([]))
    assert rules == ["right", "right"]  # facing +y / -y: the other is on the left


def gpd_lots(boxes: list[tuple]):
    import geopandas as gpd

    return gpd.GeoSeries([shapely.box(*b) for b in boxes], crs="EPSG:32611")


def test_sidewalk_rules_keep_a_street_between_lots():
    # The same two roads with lots between them: nothing to change.
    roads = line_roads(
        [
            ("a", 1, 2, "residential", False, shapely.LineString([(0, 0), (150, 0)])),
            ("b", 4, 3, "residential", False, shapely.LineString([(150, 12), (0, 12)])),
        ],
    )
    lots = gpd_lots([(x, 2, x + 10, 10) for x in range(0, 150, 10)])
    assert street_geometry.sidewalk_rules(roads, lots) == [None, None]


def test_sidewalk_rules_leave_a_slip_lane_without_sidewalk():
    # A short one-way link between two junctions, with no lots around.
    roads = line_roads(
        [
            ("main", 1, 2, "primary", False, shapely.LineString([(-100, 0), (0, 0)])),
            ("main2", 2, 3, "primary", False, shapely.LineString([(0, 0), (200, 0)])),
            (
                "side",
                5,
                6,
                "residential",
                False,
                shapely.LineString([(30, 80), (30, 30)]),
            ),
            (
                "side2",
                6,
                7,
                "residential",
                False,
                shapely.LineString([(30, 30), (60, 20)]),
            ),
            (
                "link",
                6,
                3,
                "residential",
                True,
                shapely.LineString([(30, 30), (60, 5)]),
            ),
            (
                "end",
                3,
                8,
                "residential",
                False,
                shapely.LineString([(60, 5), (150, 0)]),
            ),
        ],
    )
    rules = street_geometry.sidewalk_rules(roads, gpd_lots([]))
    assert rules[roads.index[roads["road_key"] == "link"][0]] == "no"


def test_native_osm_carries_only_the_tags_it_must():
    roads = line_roads(
        [("a", 1, 2, "residential", True, shapely.LineString([(0, 0), (80, 0)]))]
    )
    network = street_geometry.native_osm(roads, ["left"])
    assert 'k="oneway" v="yes"' in network.osm
    assert 'k="sidewalk" v="left"' in network.osm
    assert 'k="highway" v="residential"' in network.osm
    assert "sidewalk:left:width" not in network.osm and 'k="lanes"' not in network.osm


def test_native_bands_with_a_fake_engine():
    roads = line_roads(
        [("a", 1, 2, "residential", False, shapely.LineString([(0, 0), (80, 0)]))]
    )

    def engine(osm):
        # A road of one lane each way and a sidewalk of 2.5 m on the left.
        import re

        lon = [float(x) for x in re.findall(r'lon="([-\d.]+)"', osm)]
        lat = [float(x) for x in re.findall(r'lat="([-\d.]+)"', osm)]
        return {
            "plain": {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "type": "road",
                            "id": 0,
                            "osm_way_ids": [1],
                            "src_i": 0,
                            "dst_i": 1,
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [lon[0], lat[0]],
                                    [lon[1], lat[0]],
                                    [lon[1], lat[0] + 1e-4],
                                    [lon[0], lat[0] + 1e-4],
                                    [lon[0], lat[0]],
                                ]
                            ],
                        },
                    }
                ],
            },
            "roads": [
                {
                    "id": 0,
                    "osm_ids": [1],
                    "src_i": 0,
                    "dst_i": 1,
                    "lanes": [
                        {"lt": "Sidewalk", "dir": "Back", "width": 2.5},
                        {"lt": "Driving", "dir": "Back", "width": 3},
                        {"lt": "Driving", "dir": "Fwd", "width": 3},
                        {"lt": "Biking", "dir": "Fwd", "width": 1.5},
                    ],
                    "reference": [
                        [0, 0],
                        [80, 0],
                    ][:2],
                    "center": [[0, 0], [80, 0]],
                }
            ],
            "intersections": [],
        }

    # The plane the engine answers in is the fit's business: give it a way whose
    # reference line is the road's own (two points, so at least three samples are
    # needed: the fit needs more than one road).
    roads = line_roads(
        [
            ("a", 1, 2, "residential", False, shapely.LineString([(0, 0), (80, 0)])),
            ("b", 2, 3, "residential", False, shapely.LineString([(80, 0), (80, 60)])),
        ]
    )
    with pytest.raises(street_geometry.Osm2StreetsError, match="could not be fitted"):
        street_geometry.build_native(roads, None, engine=engine)


def test_native_bands_of_one_road():
    use, share, direction, width = street_geometry.native_bands(
        [
            {"lt": "Sidewalk", "dir": "Back", "width": 2.5},
            {"lt": "Driving", "dir": "Back", "width": 3},
            {"lt": "Driving", "dir": "Fwd", "width": 3},
            {"lt": "Biking", "dir": "Fwd", "width": 1.5},
        ]
    )
    assert use == ["sidewalk", "lane", "lane", "bike_lane"]
    assert direction == ["", "back", "fwd", "fwd"]
    assert width == 10 and sum(share) == pytest.approx(100)
    assert share[:2] == [25.0, 30.0]


def test_a_shared_bike_lane_is_the_outer_lane_of_its_side():
    use, share, direction = (
        ["sidewalk", "lane", "lane", "sidewalk"],
        [15.0, 35.0, 35.0, 15.0],
        ["back", "back", "fwd", "fwd"],
    )
    got = streets.native_bike_lane(
        use, share, direction, "shared_lanes", "right", 10, 2
    )
    assert got[0] == ["sidewalk", "lane", "bike_lane", "sidewalk"] and got[1] == share
    got = streets.native_bike_lane(use, share, direction, "shared_lanes", "left", 10, 2)
    assert got[0] == ["sidewalk", "bike_lane", "lane", "sidewalk"]


def test_a_protected_bike_lane_takes_its_width_from_the_lane():
    use, share, direction = (
        ["sidewalk", "lane", "lane", "sidewalk"],
        [15.0, 35.0, 35.0, 15.0],
        ["back", "back", "fwd", "fwd"],
    )
    got = streets.native_bike_lane(
        use, share, direction, "protected_bike_lane", "right", 10, 2
    )
    assert got[0] == ["sidewalk", "lane", "lane", "protected_bike_lane", "sidewalk"]
    # 2 m wanted of 10 (20%), at most half the lane's 35%.
    assert got[1] == [15.0, 35.0, 17.5, 17.5, 15.0] and sum(got[1]) == 100
    assert got[2] == ["back", "back", "fwd", "", "fwd"]
    # Without a bike lane: as it was.
    assert streets.native_bike_lane(use, share, direction, None, None, 10, 2) == (
        use,
        share,
        direction,
    )


@pytest.fixture
def native_city():
    city = CITIES["mexicali"]
    return replace(
        city,
        streets=replace(city.streets, refine=False, geometry="osm2streets_native"),
        street_lighting=None,
        sidewalks=None,
        bike_lanes=None,
        road_hierarchy=None,
        tree_canopy=None,
    )


def test_native_needs_no_refine(tmp_path):
    text = (
        (ROOT / "src/reimagina_test_port/ingestion/cities/mexicali.yaml")
        .read_text()
        .replace("refine: true", "refine: false\n      geometry: osm2streets_native")
    )
    path = tmp_path / "mexicali.yaml"
    path.write_text(text)
    from reimagina_test_port.ingestion.cities import from_yaml

    assert from_yaml(path).streets.geometry == "osm2streets_native"
    assert from_yaml(path).streets.merge_divided is False
    path.write_text(
        text.replace(
            "geometry: osm2streets_native",
            "geometry: osm2streets_native\n      merge_divided: true",
        )
    )
    assert from_yaml(path).streets.merge_divided is True


@pytest.mark.skipif(
    not street_geometry.available(),
    reason="osm2streets needs node and osm2streets-js (npm install)",
)
def test_build_native_merges_a_divided_road(native_city, monkeypatch, tmp_path):
    # A boulevard (east 1 → 2, west 4 → 3, 20 m apart, 200 m) between two two-way
    # cross streets, drawn by osm2streets.
    import geopandas as gpd
    import pandas as pd

    x0, y0 = 650_000.0, 3_610_000.0
    at = {
        1: (0, 0),
        2: (200, 0),
        3: (0, 20),
        4: (200, 20),
        5: (0, -100),
        6: (0, 120),
        7: (200, -100),
        8: (200, 120),
    }
    nodes = pd.DataFrame(
        {
            "id": list(at),
            "x": [x0 + x for x, _ in at.values()],
            "y": [y0 + y for _, y in at.values()],
        }
    )
    one = [(1, 2, "Bulevar"), (4, 3, "Bulevar")]
    two = [(5, 1), (1, 3), (3, 6), (7, 2), (2, 4), (4, 8)]
    rows = [(a, b, "secondary", name, "yes") for a, b, name in one]
    rows += [(a, b, "residential", "Cruce", None) for a, b in two]
    rows += [(b, a, "residential", "Cruce", None) for a, b in two]

    def line(a, b):
        return shapely.LineString(
            [(x0 + at[a][0], y0 + at[a][1]), (x0 + at[b][0], y0 + at[b][1])]
        )

    edges = gpd.GeoDataFrame(
        {
            "from": [r[0] for r in rows],
            "to": [r[1] for r in rows],
            "highway": [r[2] for r in rows],
            "name": [r[3] for r in rows],
            "lanes": None,
            "oneway": [r[4] for r in rows],
        },
        geometry=[line(r[0], r[1]) for r in rows],
        crs="EPSG:32611",
    ).to_crs(4326)
    edges["distance"] = edges.to_crs(32611).length
    monkeypatch.setattr(
        streets,
        "lot_shapes",
        lambda city, workdir: gpd.GeoSeries([], crs="EPSG:32611"),
    )
    city = replace(
        native_city, streets=replace(native_city.streets, merge_divided=True)
    )
    table = streets.build(city, nodes, edges, tmp_path)

    divided = table.attrs["footprints"]["divided"]
    assert divided["merged"] == 1 and divided["carriageways"] == 2
    row = table[table["source_record_ref"].str.startswith("dual:")]
    assert list(row["source_record_ref"]) == ["dual:1-2|3-4"]
    use = json.loads(row["bands.use"].iloc[0])
    assert use.count("median") == 1
    assert row.geometry.iloc[0].is_valid and row["width_m"].iloc[0] > 20
    assert not table["source_record_ref"].isin(["1-2", "3-4"]).any()
    ids = set(table["id"])
    arms = [set(json.loads(a)) for a in table.attrs["junctions"]["arms"]]
    assert all(a <= ids for a in arms)
    assert any(row["id"].iloc[0] in a for a in arms)


def test_a_hung_osm2streets_is_an_error(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(street_geometry, "package_dir", lambda: tmp_path)
    monkeypatch.setattr(street_geometry.shutil, "which", lambda name: "/bin/node")
    monkeypatch.setenv("OSM2STREETS_TIMEOUT_S", "5")
    seen = {}

    def hang(*args, timeout, **kwargs):
        seen["timeout"] = timeout
        raise subprocess.TimeoutExpired(args[0], timeout)

    monkeypatch.setattr(street_geometry.subprocess, "run", hang)
    with pytest.raises(street_geometry.Osm2StreetsError, match="more than 5 s"):
        street_geometry.run("<osm/>", native=True)
    assert seen["timeout"] == 5.0


def test_a_street_osm2streets_does_not_draw_keeps_its_lanes(
    native_city, monkeypatch, tmp_path
):
    # osm2streets draws nothing: each street keeps its own lanes and sense.
    import geopandas as gpd
    import pandas as pd

    x0, y0 = 650_000.0, 3_610_000.0
    nodes = pd.DataFrame(
        {"id": [1, 2, 3], "x": [x0, x0 + 200, x0 + 200], "y": [y0, y0, y0 + 200]}
    )
    edges = gpd.GeoDataFrame(
        {
            "from": [1, 2, 3],
            "to": [2, 3, 2],
            "highway": ["secondary", "residential", "residential"],
            "name": None,
            "lanes": ["3", None, None],
            "oneway": ["True", "False", "False"],
        },
        geometry=[
            shapely.LineString([(x0, y0), (x0 + 200, y0)]),
            shapely.LineString([(x0 + 200, y0), (x0 + 200, y0 + 200)]),
            shapely.LineString([(x0 + 200, y0 + 200), (x0 + 200, y0)]),
        ],
        crs="EPSG:32611",
    ).to_crs(4326)
    edges["distance"] = edges.to_crs(32611).length
    monkeypatch.setattr(
        streets, "lot_shapes", lambda city, workdir: gpd.GeoSeries([], crs=32611)
    )
    monkeypatch.setattr(
        street_geometry,
        "build_native",
        lambda roads, lots: street_geometry.NativeStreets(
            {}, {}, {}, {}, streets.empty_junctions()
        ),
    )
    table = streets.build(native_city, nodes, edges, tmp_path).set_index(
        "source_record_ref"
    )
    one_way = json.loads(table.loc["1-2", "bands.dir"])
    assert one_way == ["", "fwd", "fwd", "fwd", ""]
    two_way = json.loads(table.loc["2-3", "bands.dir"])
    assert sorted(two_way) == ["", "", "back", "fwd"]
