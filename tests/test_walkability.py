"""The ULI's walkability in absolute form (indicators/walkability), by hand."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from reimagina_test_port.indicators.accessibility.model import build_network
from reimagina_test_port.indicators.streets.calculation import intersections
from reimagina_test_port.indicators.walkability.calculation import (
    INTERSECTION_KEY,
    POPULATION_KEY,
    daily_living,
    neighbourhood_densities,
    walkability,
)

CRS = "EPSG:32611"


def square(x: float, y: float, side: float = 10.0):
    return box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)


def test_daily_living():
    lots = pd.DataFrame(
        {"parent_id": ["b1", "b1", "b2"], "population": [10.0, 30.0, 0.0]}
    )
    distances = pd.DataFrame(
        {
            "distance_m_fresh_food": [100.0, 100, 100],
            "distance_m_convenience_store": [400.0, 100, 100],
            "distance_m_transit_stop": [200.0, 100, np.nan],
        }
    )
    score = daily_living(lots, distances, pd.Series(["b1", "b2", "b3"]))
    # b1: (10 × 2 + 30 × 3) / 40; b2 and b3 have no residents.
    np.testing.assert_allclose(score, [2.75, np.nan, np.nan])


@pytest.fixture
def network():
    # Cells of 100 m: nodes 0 and 3 share (0, 0); node 1, with three
    # neighbours, is the only intersection, in (1, 0).
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "x": [50.0, 150, 250, 60, 150],
            "y": [50.0, 50, 50, 60, 150],
        }
    )
    edges = pd.DataFrame(
        {
            "from": [0, 1, 0, 1],
            "to": [1, 2, 3, 4],
            "distance": [100.0, 100, 14.1, 100],
            "two_way": True,
        }
    )
    return build_network(nodes, edges), edges


def test_neighbourhood_densities(network):
    net, edges = network
    lots = gpd.GeoDataFrame(
        {"population": [20.0, 10.0]},
        geometry=[square(50, 50), square(250, 50)],
        crs=CRS,
    )
    blocks = gpd.GeoDataFrame(geometry=[square(50, 50, 40), None], crs=CRS)
    result = neighbourhood_densities(net, lots, blocks, intersections(edges))
    # Four cells within reach: 2,000, 0, 1,000 and 0 persons/km²; one
    # intersection in one cell of 0.01 km².
    np.testing.assert_allclose(result[POPULATION_KEY], [750.0, np.nan])
    np.testing.assert_allclose(result[INTERSECTION_KEY], [25.0, np.nan])


def test_walkability_caps_each_component():
    score = walkability(
        np.array([2.75, 3.0, np.nan]),
        np.array([750.0, 9_000, 100]),
        np.array([25.0, 300, 50]),
    )
    np.testing.assert_allclose(score, [(2.75 / 3 + 750 / 5700 + 0.25) / 3, 1.0, np.nan])
