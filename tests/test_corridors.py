"""Corridors: the streets of one name joined at junctions (``streets.corridors``)."""

from reimagina_test_port.ingestion.streets import corridors


def test_streets_of_one_name_meeting_at_junctions_are_one_corridor():
    names = {
        "1-2": "Blvd. Lázaro Cárdenas",
        "2-3": "Lázaro Cárdenas",
        "3-4": "Boulevard Lázaro Cárdenas",
        "5-6": "Diluvio",
        "2-7": "Diluvio",  # crosses at 2, but another name
        "8-9": "Lázaro Cárdenas",  # same name, never meets them
    }
    keys = ["1-2", "2-3", "dual:3-4|4-5", "5-6", "2-7", "8-9"]
    names["4-5"] = "Lázaro Cárdenas"
    arms = [["1-2", "2-3", "2-7"], ["2-3", "dual:3-4|4-5"], ["dual:3-4|4-5", "5-6"]]
    found = corridors(keys, names, arms)
    lc = ["1-2", "2-3", "dual:3-4|4-5"]
    assert {k: v[1] for k, v in found.items()} == dict.fromkeys(lc, lc)
    # The most common spelling among them (here a tie: any of theirs).
    assert found["2-3"][0] in {names[k] for k in ["1-2", "2-3", "3-4", "4-5"]}


def test_a_street_alone_or_without_a_name_is_in_no_corridor():
    found = corridors(["1-2", "2-3"], {"1-2": None, "2-3": None}, [["1-2", "2-3"]])
    assert found == {}


def test_a_short_link_without_a_name_does_not_end_a_corridor():
    import geopandas as gpd
    import pandas as pd
    import shapely

    from reimagina_test_port.ingestion.streets import streets_at_nodes

    roads = gpd.GeoDataFrame(
        {
            "road_key": ["1-2", "2-3", "3-4"],
            "from_node": [1, 2, 3],
            "to_node": [2, 3, 4],
            "name": ["Diluvio", None, "Calle Diluvio"],
        },
        geometry=[
            shapely.LineString([(0, 0), (100, 0)]),
            shapely.LineString([(100, 0), (115, 0)]),  # 15 m, no name
            shapely.LineString([(115, 0), (300, 0)]),
        ],
        crs="EPSG:32611",
    )
    keys = pd.Index(["1-2", "2-3", "3-4"])
    names = dict(zip(roads["road_key"], roads["name"], strict=True))
    found = corridors(list(keys), names, streets_at_nodes(roads, keys))
    assert found["1-2"][1] == ["1-2", "3-4"]
