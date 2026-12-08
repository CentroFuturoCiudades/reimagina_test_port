"""A simple divided road's two carriageways as one right of way
(``ingestion/divided_roads.py``), over a drawing made by hand: two one-way roads 20 m
apart, 200 m long, between two crossings."""

import geopandas as gpd
import pandas as pd
import pytest
import shapely

from reimagina_test_port.ingestion import divided_roads
from reimagina_test_port.ingestion.street_geometry import NativeStreets

CRS = "EPSG:32611"
# A carriageway: a sidewalk, two lanes and a sidewalk; 9 m.
SECTION = (
    ["sidewalk", "lane", "lane", "sidewalk"],
    [16.67, 33.33, 33.33, 16.67],
    ["", "fwd", "fwd", ""],
)
WIDTH = 9.0


def drawing(
    carriageways: list[tuple[str, int, int, list[tuple[float, float]]]],
    nodes: dict[int, tuple[float, float]],
    kinds: dict[int, str] | None = None,
    junction_arms: dict[int, list[str]] | None = None,
) -> tuple[NativeStreets, gpd.GeoDataFrame]:
    """osm2streets' drawing of one-way ``carriageways`` (key, from node, to node,
    points in their sense of travel) and the roads it came from. Each node is an
    intersection (id: the node's) of ``kinds`` (Intersection), a 4 m square; its
    arms ``junction_arms`` (the carriageways reaching it)."""
    kinds = kinds or {}
    lines = {k: shapely.LineString(points) for k, _, _, points in carriageways}
    squares = {
        n: shapely.Point(xy).buffer(2, cap_style="square") for n, xy in nodes.items()
    }
    corners = shapely.union_all(list(squares.values()))
    arms = junction_arms or {
        n: sorted(k for k, a, b, _ in carriageways if n in (a, b)) for n in nodes
    }
    native = NativeStreets(
        contours={
            k: line.buffer(WIDTH / 2, cap_style="flat").difference(corners)
            for k, line in lines.items()
        },
        axes=dict(lines),
        bands={k: SECTION for k in lines},
        widths=dict.fromkeys(lines, WIDTH),
        junctions=gpd.GeoDataFrame(
            {
                "key": [str(n) for n in nodes],
                "arms": [arms[n] for n in nodes],
                "kind": [kinds.get(n, "Intersection") for n in nodes],
            },
            geometry=list(squares.values()),
            crs=CRS,
        ),
        node_at={str(n): n for n in nodes},
        intersections={n: (kinds.get(n, "Intersection"), squares[n]) for n in nodes},
    )
    roads = gpd.GeoDataFrame(
        {
            "road_key": [k for k, _, _, _ in carriageways],
            "from_node": [a for _, a, _, _ in carriageways],
            "to_node": [b for _, _, b, _ in carriageways],
            "oneway": True,
        },
        geometry=list(lines.values()),
        crs=CRS,
    )
    return native, roads


def boulevard(length: float = 200.0, far_y: float = 20.0, **kw):
    """East along y=0 (nodes 1 → 2), west along y=20 (4 → 3)."""
    return drawing(
        [
            ("1-2", 1, 2, [(0, 0), (length, 0)]),
            ("3-4", 4, 3, [(length, far_y), (0, 20)]),
        ],
        {1: (0, 0), 2: (length, 0), 3: (0, 20), 4: (length, far_y)},
        **kw,
    )


def test_a_simple_divided_road_is_one_street():
    native, roads = boulevard()
    out = divided_roads.merge(native, roads)
    key = "dual:1-2|3-4"
    assert out.members == {key: ["1-2", "3-4"]}
    assert out.report["merged"] == 1 and out.report["rejected"] == {}
    use, share, direction = out.streets.bands[key]
    # West on the left (the axis runs east), the inner sidewalks into the median.
    assert use == ["sidewalk", "lane", "lane", "median", "lane", "lane", "sidewalk"]
    assert direction == ["", "back", "back", "", "fwd", "fwd", ""]
    assert sum(share) == pytest.approx(100)
    width = out.streets.widths[key]
    assert width == pytest.approx(20 + WIDTH)  # outer edge to outer edge
    median = share[3] * width / 100
    assert median == pytest.approx(20 - WIDTH + 2 * 1.5, abs=0.05)
    axis = out.streets.axes[key]
    assert axis.coords[0][0] < axis.coords[-1][0]  # east
    assert all(y == pytest.approx(10, abs=0.01) for _, y in axis.coords)
    assert not axis.intersects(native.intersections[1][1].buffer(-0.1))
    # The carriageways are gone; the polygon covers them and the median.
    assert "1-2" not in out.streets.contours and "3-4" not in out.streets.bands
    shape = out.streets.contours[key]
    assert shape.contains(shapely.Point(100, 10))
    assert shape.contains(shapely.Point(100, 0)) and shape.contains(
        shapely.Point(100, 20)
    )
    arms = {
        k: a
        for k, a in zip(out.streets.junctions["key"], out.streets.junctions["arms"])
    }
    assert arms["1"] == [key] and arms["4"] == [key]


def test_a_dead_end_is_not_simple():
    native, roads = boulevard(kinds={2: "Terminus"})
    out = divided_roads.merge(native, roads)
    assert out.members == {}
    assert out.report["rejected"] == {"end_kind": 1}
    assert set(out.streets.contours) == {"1-2", "3-4"}


def test_a_piece_inside_a_crossing_is_not_simple():
    native, roads = boulevard(length=18.0)
    assert divided_roads.merge(native, roads).report["rejected"] == {"short": 1}


def test_a_median_that_widens_is_not_simple():
    native, roads = boulevard(far_y=30.0)
    assert divided_roads.merge(native, roads).report["rejected"] == {"spread": 1}


def test_lots_between_them_make_two_streets():
    native, roads = boulevard()
    lots = gpd.GeoSeries(
        [shapely.box(x, 6, x + 15, 14) for x in range(10, 190, 20)], crs=CRS
    )
    out = divided_roads.merge(native, roads, lots)
    assert out.report["pairs"] == 0 and out.members == {}


def test_a_link_is_not_merged():
    native, roads = boulevard()
    out = divided_roads.merge(native, roads, links={"1-2"})
    assert out.report["rejected"] == {"link": 1}


def test_service_roads_are_not_merged():
    native, roads = boulevard()
    out = divided_roads.merge(native, roads, service={"1-2", "3-4"})
    assert out.report["rejected"] == {"service": 1}
    # One carriageway service, the other not: merged.
    assert divided_roads.merge(native, roads, service={"1-2"}).members


def test_a_side_split_by_a_street_reaching_it():
    # A side street meets the east carriageway at node 5 (x=100): it runs as 1 → 5
    # → 2, and the junction there keeps the side street and the merged road.
    native, roads = drawing(
        [
            ("1-5", 1, 5, [(0, 0), (100, 0)]),
            ("2-5", 5, 2, [(100, 0), (200, 0)]),
            ("3-4", 4, 3, [(200, 20), (0, 20)]),
            ("5-6", 6, 5, [(100, -80), (100, 0)]),
        ],
        {1: (0, 0), 2: (200, 0), 3: (0, 20), 4: (200, 20), 5: (100, 0), 6: (100, -80)},
        kinds={5: "Fork", 6: "Terminus"},
    )
    out = divided_roads.merge(native, roads)
    key = "dual:1-5|2-5|3-4"
    assert list(out.members) == [key]
    assert sorted(out.members[key]) == ["1-5", "2-5", "3-4"]
    arms = dict(zip(out.streets.junctions["key"], out.streets.junctions["arms"]))
    assert arms["5"] == sorted([key, "5-6"])
    assert "5-6" in out.streets.contours


def test_a_seam_between_two_pieces_of_one_side_joins_the_street():
    # Node 5 joins only the two pieces of the east side: after the merge it is the
    # street's own seam, not a junction.
    native, roads = drawing(
        [
            ("1-5", 1, 5, [(0, 0), (100, 0)]),
            ("2-5", 5, 2, [(100, 0), (200, 0)]),
            ("3-4", 4, 3, [(200, 20), (0, 20)]),
        ],
        {1: (0, 0), 2: (200, 0), 3: (0, 20), 4: (200, 20), 5: (100, 0)},
        kinds={5: "Connection"},
    )
    out = divided_roads.merge(native, roads)
    key = "dual:1-5|2-5|3-4"
    assert "5" not in set(out.streets.junctions["key"])
    assert out.streets.contours[key].contains(shapely.Point(100, 0))


def test_streets_take_the_merged_key():
    from reimagina_test_port.ingestion import streets

    native, roads = boulevard()
    lines = gpd.GeoSeries(
        list(roads.geometry), index=pd.Index(roads["road_key"], name="key"), crs=CRS
    )
    classes = pd.Series(["primary", "primary"], index=lines.index)
    edges = pd.DataFrame(
        {"from": [1, 4], "to": [2, 3], "highway": ["primary", "primary_link"]}
    )
    drawn, out, kinds, polygons, report = streets.merge_divided(
        native, roads, edges, None, lines, classes, lines.buffer(4)
    )
    # 3-4 is a link: nothing merged.
    assert report["rejected"] == {"link": 1} and list(out.index) == ["1-2", "3-4"]
    edges["highway"] = "primary"
    drawn, out, kinds, polygons, report = streets.merge_divided(
        native, roads, edges, None, lines, classes, lines.buffer(4)
    )
    key = "dual:1-2|3-4"
    assert list(out.index) == list(kinds.index) == list(polygons.index) == [key]
    assert kinds[key] == "primary"
    assert polygons[key].equals(drawn.contours[key])
    assert out[key].equals(drawn.axes[key])


def test_a_lot_a_carriageway_runs_through_is_not_between_them():
    # The cadastre over the road: a lot from one carriageway's outside to the other's.
    native, roads = boulevard()
    lots = gpd.GeoSeries([shapely.box(20, -6, 180, 26)], crs=CRS)
    out = divided_roads.merge(native, roads, lots)
    assert out.members == {"dual:1-2|3-4": ["1-2", "3-4"]}


def test_ends_apart_by_less_than_the_gap_still_merge():
    # The west carriageway starts 15 m short (a crossing at an angle): 15 m apart
    # along the road, under 1.5 × the 20 m gap. The axis goes past where both run
    # by MAX_STAGGER_M at most.
    native, roads = drawing(
        [
            ("1-2", 1, 2, [(0, 0), (200, 0)]),
            ("3-4", 4, 3, [(185, 20), (0, 20)]),
        ],
        {1: (0, 0), 2: (200, 0), 3: (0, 20), 4: (185, 20)},
    )
    out = divided_roads.merge(native, roads)
    assert out.report["merged"] == 1
    axis = out.streets.axes["dual:1-2|3-4"]
    assert max(x for x, _ in axis.coords) <= 185 + divided_roads.MAX_STAGGER_M + 0.5


def test_a_divided_road_keeps_its_own_carriageways():
    # A boulevard's two carriageways 27 m apart, and a ramp without its name 15 m
    # from one of them: the ramp's pair is left out.
    lines = {
        "a": shapely.LineString([(0, 0), (300, 0)]),
        "b": shapely.LineString([(300, 27), (0, 27)]),
        "ramp": shapely.LineString([(250, 15), (0, 15)]),
    }
    names = {"a": "Blvd", "b": "Blvd", "ramp": None}
    found = {("a", "b"): 27.0, ("a", "ramp"): 15.0}
    [group] = divided_roads.groups(found)
    assert divided_roads.refined(group, found, lines, names) == [[("a", "b")]]
    # Without names, the gap most of the length is at decides.
    found = {("a", "b"): 27.0, ("a", "ramp"): 15.0, ("b", "c"): 26.5}
    lines["c"] = shapely.LineString([(0, 54), (300, 54)])
    [group] = divided_roads.groups(found)
    kept = divided_roads.refined(group, found, lines, {})
    assert sorted(p for g in kept for p in g) == [("a", "b"), ("b", "c")]


def test_one_section_is_one_roadway_whatever_its_sidewalks():
    native, _ = boulevard()
    native.bands["3-4"] = (
        ["lane", "lane", "sidewalk"],
        [40.0, 40.0, 20.0],
        ["", "", ""],
    )
    native.widths["3-4"] = 7.5  # two 3 m lanes and a 1.5 m sidewalk
    assert divided_roads.roadway("3-4", native) == pytest.approx(6.0)
    assert divided_roads.roadway("1-2", native) == pytest.approx(6.0, abs=0.01)


def test_street_names_compare_without_the_kind_of_street():
    assert divided_roads.street_name("Calle Diluvio") == "diluvio"
    assert divided_roads.street_name("Diluvio") == "diluvio"
    assert divided_roads.street_name("Blvd. Lázaro Cárdenas") == "lazaro cardenas"
    assert divided_roads.street_name("Calle") == "calle"
    assert divided_roads.street_name(None) is None


def test_a_carriageway_without_a_name_stays_unless_it_breaks_the_road():
    lines = {
        "a": shapely.LineString([(0, 0), (300, 0)]),
        "b": shapely.LineString([(200, 20), (100, 20)]),  # a turn bay
    }
    found = {("a", "b"): 20.0}
    [group] = divided_roads.groups(found)
    assert divided_roads.refined(group, found, lines, {"a": "diluvio", "b": None}) == [
        [("a", "b")]
    ]
    assert (
        divided_roads.refined(
            group, found, lines, {"a": "diluvio", "b": None}, unnamed=False
        )
        == []
    )


def test_a_narrow_median_is_the_gap_between_the_roadways():
    # Axes 8 m apart, each carriageway 9 m with its sidewalks: the inner sidewalks
    # overlap, but the roadways (6 m) leave 2 m of median.
    native, roads = boulevard(far_y=8.0)
    roads.loc[roads.road_key == "3-4", "geometry"] = shapely.LineString(
        [(200, 8), (0, 8)]
    )
    native.axes["3-4"] = shapely.LineString([(200, 8), (0, 8)])
    native.intersections[3] = (
        "Intersection",
        shapely.Point(0, 8).buffer(2, cap_style="square"),
    )
    native.node_at["3"] = 3
    out = divided_roads.merge(native, roads)
    assert out.report["merged"] == 1
    use, share, _ = out.streets.bands["dual:1-2|3-4"]
    median = share[use.index("median")] * out.streets.widths["dual:1-2|3-4"] / 100
    assert median == pytest.approx(2.0, abs=0.1)


def test_a_median_that_narrows_evenly_is_simple():
    # Two straight carriageways at a slight angle (as OSM draws Del Edén): the gap
    # goes from 12 m to 8 m along 200 m, 2 m per 100 m, under MAX_TAPER.
    native, roads = boulevard(far_y=8.0)
    roads.loc[roads.road_key == "3-4", "geometry"] = shapely.LineString(
        [(200, 8), (0, 12)]
    )
    native.axes["3-4"] = shapely.LineString([(200, 8), (0, 12)])
    native.intersections[3] = (
        "Intersection",
        shapely.Point(0, 12).buffer(2, cap_style="square"),
    )
    out = divided_roads.merge(native, roads)
    assert out.report["merged"] == 1, out.report
