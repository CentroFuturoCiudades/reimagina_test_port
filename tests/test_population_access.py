"""Population access: hand-checked distances on the synthetic snapshot and on small
hand-made street networks."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from lyra.runtime.local import LocalRunner
from shapely.geometry import Point, box

from reimagina_test_port.common import vocabulary
from reimagina_test_port.indicators.population_access.access_calculation import (
    lot_entries,
    nearest_distances,
    owned_by,
    straight_distances,
    street_network,
)
from reimagina_test_port.indicators.population_access.nodes import (
    KEYS,
    destinations,
)
from reimagina_test_port.plugin import create_snapshot_plugin

CRS = "EPSG:32611"
# The synthetic shop: a 10 m box (x 640450-640460) on the street y=3610000.
DISTANCE = "distance_m_establishment"
ACCESS = "population_with_access_establishment"
SHARE = "share_with_access_establishment"


def run(**parameters) -> dict[str, gpd.GeoDataFrame]:
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": create_snapshot_plugin()}
    )
    outputs = runner.run(
        "reimagina_population_access",
        parameters={"snapshot": "synthetic", **parameters},
    ).tables
    return {
        "lots": outputs["reimagina_population_access_lots"].set_index("id"),
        "blocks": outputs["reimagina_population_access_blocks"].set_index("id"),
    }


def test_walks_from_frontage_to_frontage():
    # 20 m lots on the same street as the shop: the walk is the gap between them.
    lots = run()["lots"]
    np.testing.assert_allclose(lots[DISTANCE], 640460 - lots.geometry.bounds["maxx"])


def test_blocks_add_up_their_lots(monkeypatch):
    monkeypatch.setitem(vocabulary.DESTINATION_COVERAGE_M, "establishment", 300)
    blocks = run()["blocks"]
    # Only lot-mixed (90 residents, 165 m) is within 300 m.
    assert blocks.loc["block-z", ACCESS] == 90
    # Weighted by population: lot-half_empty (45, 365 m) and lot-mixed (90, 165 m).
    assert blocks.loc["block-z", DISTANCE] == pytest.approx((45 * 365 + 90 * 165) / 135)
    assert blocks.loc["block-empty", [DISTANCE, ACCESS]].isna().all()
    # The share of the block's residents: 90 of 135; none without residents.
    assert blocks.loc["block-z", SHARE] == pytest.approx(90 / 135)
    assert pd.isna(blocks.loc["block-empty", SHARE])


def test_each_type_uses_its_coverage():
    # establishment reaches 500 m: every resident of block-z.
    assert run()["blocks"].loc["block-z", ACCESS] == 135


def test_lots_without_residents():
    lots = run()["lots"]
    assert lots.loc["lot-shop", ACCESS] == 0
    assert pd.isna(lots.loc["lot-unknown", ACCESS])


def test_type_without_pois_has_no_access():
    lots = run()["lots"]
    assert lots["distance_m_fresh_food"].isna().all()
    assert lots["population_with_access_fresh_food"].fillna(0).eq(0).all()


def test_only_the_requested_types_are_measured():
    lots = run(poi_types=["health"])["lots"]
    assert set(KEYS) <= set(lots.columns)
    assert lots["distance_m_health"].notna().all()
    assert lots[[DISTANCE, ACCESS]].isna().all(axis=None)


def street() -> pd.DataFrame:
    """A street 0-400 m along y=0 (nodes every 200 m) and a side street up x=400."""
    nodes = pd.DataFrame(
        {"id": [1, 2, 3, 4], "x": [0.0, 200, 400, 400], "y": [0.0, 0, 0, 400]}
    )
    edges = pd.DataFrame(
        {"from": [1, 2, 3], "to": [2, 3, 4], "distance": [200.0, 200, 400]}
    )
    return street_network(nodes, edges)


LOTS = gpd.GeoDataFrame(
    geometry=[box(40, 5, 60, 25), box(150, 5, 170, 25), box(300, 200, 320, 220)],
    crs=CRS,
)
POINT = gpd.GeoSeries([Point(120, 8)], crs=CRS)


def test_same_segment_walks_along_it():
    distance = nearest_distances(LOTS, {"x": POINT}, street(), CRS, 10_000)["x"]
    # Along the street, from where the lot joins it to where the point does:
    # neither's own way to it counts (5 and 8 m). The third lot has no entry
    # within 30 m of a street, so its closest one (80 m from x=400) is used.
    np.testing.assert_allclose(distance, [60, 30, 200 + 280])


def test_beyond_the_search_limit_is_null():
    distance = nearest_distances(LOTS, {"x": POINT}, street(), CRS, 100)["x"]
    np.testing.assert_allclose(distance, [60, 30, np.nan])


def test_polygons_are_entered_by_their_nearest_side():
    park = gpd.GeoSeries([box(405, 50, 605, 350)], crs=CRS)
    distance = nearest_distances(LOTS, {"x": park}, street(), CRS, 10_000)["x"]
    # To x=400 and up the side street to where the park's corner (y=50) joins
    # it; the third lot joins the side street 10 m along it from the west side's
    # outline point at y=210 (one every 20 m).
    np.testing.assert_allclose(distance, [340 + 50, 230 + 50, 10])


def test_a_park_is_reached_at_the_outline_of_its_lot():
    lots = gpd.GeoDataFrame(
        {"id": ["a", "b"]},
        geometry=[box(405, 50, 605, 350), box(40, 5, 60, 25)],
        crs=CRS,
    )
    pois = gpd.GeoDataFrame(
        {
            "poi_type": ["public_space", "public_space", "health"],
            "parent_id": ["a", None, "a"],
        },
        geometry=[Point(505, 200), Point(120, 8), Point(505, 200)],
        crs=CRS,
    )
    # The park in lot a is that lot; one without a lot, and the clinic in the
    # same lot, stay at their point.
    park = destinations(pois, lots, "public_space")
    assert park.iloc[0].equals(lots.geometry[0])
    assert park.iloc[1].equals(Point(120, 8))
    assert destinations(pois, lots, "health").iloc[0].equals(Point(505, 200))
    # Without their lots (a snapshot's POIs), every POI stays at its point.
    loose = destinations(pois.drop(columns="parent_id"), lots, "public_space")
    assert loose.iloc[0].equals(Point(505, 200))
    distance = nearest_distances(
        LOTS, {"x": park.iloc[:1], "y": pois.geometry.iloc[:1]}, street(), CRS, 10_000
    )
    # Its corner (50 m up the side street) instead of where its center joins it
    # (200 m up); the third lot joins it there, 10 m from the outline's point.
    np.testing.assert_allclose(
        distance["y"] - distance["x"], [150, 150, -10], atol=1e-9
    )


def test_shared_entries_follow_the_lot_ids():
    lots = LOTS.assign(id=["a", "b", "c"])
    network = street()
    origins = lot_entries(lots, network, CRS)
    # As reimagina_lot_entries hands them over: keyed by id, in another order.
    table = (
        origins.assign(id=lots["id"].to_numpy()[origins["owner"]])
        .drop(columns="owner")
        .iloc[::-1]
    )
    expected = nearest_distances(lots, {"x": POINT}, network, CRS, 10_000)["x"]
    shared = nearest_distances(
        lots, {"x": POINT}, network, CRS, 10_000, owned_by(table, lots)
    )["x"]
    np.testing.assert_array_equal(shared, expected)
    # Lots in another order, one of them missing: each keeps its own entries.
    some = lots.iloc[[2, 0]].reset_index(drop=True)
    np.testing.assert_array_equal(
        nearest_distances(
            some, {"x": POINT}, network, CRS, 10_000, owned_by(table, some)
        )["x"],
        expected[[2, 0]],
    )


def test_network_in_another_crs_fails():
    far = gpd.GeoDataFrame(geometry=LOTS.translate(xoff=500_000), crs=CRS)
    with pytest.raises(ValueError, match="ACCESS_CRS"):
        nearest_distances(far, {"x": POINT}, street(), CRS, 10_000)


def test_straight_distance_is_the_line_to_the_nearest_station():
    # Not along the street: the lots at (50, 15) and (160, 15) to a station at
    # (120, 8) in a straight line; the third, 300 m up the side street, beyond 100 m.
    got = straight_distances(LOTS, POINT, CRS, 100)
    centres = LOTS.geometry.representative_point()
    expected = centres.distance(POINT.iloc[0]).to_numpy()
    np.testing.assert_allclose(got[:2], expected[:2])
    assert np.isnan(got[2])
    # The line is shorter than the walk to it (60 and 30 m along the street, which
    # joins the lots at their own way and does not count).
    assert (got[:2] < straight_distances(LOTS, POINT, CRS, 10_000)[:2] + 1e-9).all()


def test_straight_distance_without_stations_or_lot_is_null():
    assert np.isnan(straight_distances(LOTS, POINT.iloc[:0], CRS, 100)).all()
    holey = gpd.GeoDataFrame(geometry=[LOTS.geometry.iloc[0], None], crs=CRS)
    got = straight_distances(holey, POINT, CRS, 10_000)
    assert np.isfinite(got[0]) and np.isnan(got[1])


def test_emergency_services_are_measured_in_a_straight_line():
    from reimagina_test_port.indicators.population_access.nodes import STRAIGHT_TYPES

    assert STRAIGHT_TYPES == ("police_station", "fire_station")
