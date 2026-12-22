"""Streets a fork adds never take a block or a destination away from its node
(indicators/accessibility/metrics.py)."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from reimagina_test_port.common.vocabulary import ADDED_NODE_ID_FLOOR
from reimagina_test_port.indicators.accessibility import model

CRS = "EPSG:32611"
X, Y = 650_000.0, 3_610_000.0
ADDED = ADDED_NODE_ID_FLOOR
# The city: a street WEST (0,0) - EAST (1000,0), with ids as big as Mexicali's. A
# block 60 m north of WEST, a school at EAST.
WEST, EAST = 2**60 + 1, 2**60 + 2
CITY = {WEST: (0, 0), EAST: (1000, 0)}
ROAD = [(WEST, EAST, 1000.0)]


def distance_to_school(
    nodes: dict | None = None, edges: list | None = None, school: tuple = (1000, 0)
) -> float:
    """Walking minutes from the block, with the fork's ``nodes`` and ``edges`` added
    to the city's."""
    table = CITY | (nodes or {})
    network = model.build_network(
        pd.DataFrame(
            {
                "id": list(table),
                "x": [X + x for x, _ in table.values()],
                "y": [Y + y for _, y in table.values()],
            }
        ),
        pd.DataFrame(ROAD + (edges or []), columns=["from", "to", "distance"]).assign(
            two_way=True
        ),
    )
    blocks = gpd.GeoDataFrame(
        {"id": ["b"], "population": [10.0], "num_housing_units": [3.0]},
        geometry=[Point(X, Y + 60).buffer(5)],
        crs=CRS,
    )
    pois = gpd.GeoDataFrame(
        {"id": ["s"], "poi_type": ["education"], "capacity": [1.0]},
        geometry=[Point(X + school[0], Y + school[1])],
        crs=CRS,
    )
    result = model.accessibility_by_block(blocks, pois, network)
    return result["b"]["distance_to_education"]


def minutes(metres: float) -> float:
    return metres / 1000 * 60 / model.WALK_SPEED_KMH


def test_the_city_alone():
    assert distance_to_school() == pytest.approx(minutes(1000), abs=0.1)


@pytest.mark.parametrize(
    "edges",
    [
        [],  # loose: it reaches nothing
        [(ADDED, WEST, 500.0)],  # joined the long way round
    ],
)
def test_a_nearer_added_node_that_is_worse_is_not_taken(edges):
    got = distance_to_school({ADDED: (0, 50)}, edges)
    assert got == pytest.approx(minutes(1000), abs=0.1)


def test_a_nearer_added_node_that_is_better_is_taken():
    got = distance_to_school({ADDED: (0, 50)}, [(ADDED, EAST, 400.0)])
    assert got == pytest.approx(minutes(400), abs=0.1)


def test_an_added_node_farther_than_the_blocks_is_not_a_candidate():
    got = distance_to_school({ADDED: (0, 200)}, [(ADDED, EAST, 100.0)])
    assert got == pytest.approx(minutes(1000), abs=0.1)


def test_a_destination_stays_on_the_citys_node():
    # A loose added node right at the school.
    got = distance_to_school({ADDED: (1000, 40)}, school=(1000, 40))
    assert got == pytest.approx(minutes(1000 + 40), abs=0.1)


def test_a_destination_in_a_new_area_goes_on_an_added_node():
    got = distance_to_school(
        {ADDED: (1000, 300)}, [(EAST, ADDED, 300.0)], school=(1000, 300)
    )
    assert got == pytest.approx(minutes(1300), abs=0.1)
