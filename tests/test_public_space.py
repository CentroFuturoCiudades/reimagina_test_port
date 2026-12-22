"""LPUGS land-area shares (indicators/public_space) on a small network, by hand."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from reimagina_test_port.indicators.accessibility.model import build_network
from reimagina_test_port.indicators.public_space.calculation import (
    GREEN_KEY,
    LPUGS_KEY,
    land_near_lpugs,
    land_shares,
    public_space_areas,
)

CRS = "EPSG:32611"


def square(x: float, side: float):
    return box(x - side / 2, -side / 2, x + side / 2, side / 2)


@pytest.fixture
def scene():
    # A line: nodes at 0, 300, 600 and 1,200 m.
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "x": [0.0, 300, 600, 1200], "y": 0.0})
    edges = pd.DataFrame(
        {
            "from": [0, 1, 2],
            "to": [1, 2, 3],
            "distance": [300.0, 300, 600],
            "two_way": True,
        }
    )
    lots = gpd.GeoDataFrame(
        {"id": ["a", "b", "c"], "parent_id": ["b1", "b1", "b2"]},
        geometry=[square(0, 20), square(300, 10), square(1200, 30)],
        crs=CRS,
    )
    blocks = gpd.GeoDataFrame(
        {"id": ["b1", "b2", "b3"]},
        geometry=[square(0, 40), square(1200, 40), None],
        crs=CRS,
    )
    pois = gpd.GeoDataFrame(
        {
            "id": ["p1", "p1", "p2", "p3"],
            "poi_type": ["public_space", "lpugs", "public_space", "public_space"],
            "area_m2": [50.0, 50, 40, 100],
            "tree_coverage": [20.0, 20, 5, 30],
        },
        geometry=[Point(300, 0), Point(300, 0), Point(600, 0), Point(1200, 0)],
        crs=CRS,
    )
    return lots, blocks, pois, build_network(nodes, edges)


def test_public_space_areas(scene):
    _, _, pois, _ = scene
    spaces = public_space_areas(pois)
    assert spaces["green"].tolist() == [50.0, 0.0, 100.0]
    assert spaces["lpugs"].tolist() == [50.0, 0.0, 0.0]


def test_land_near_lpugs(scene):
    lots, blocks, _, _ = scene
    area = lots.geometry.area
    distance = pd.Series([600.0, 0.0, np.nan])
    shares = land_near_lpugs(lots, area, distance, blocks["id"])
    # b1: only b (100 of 400 + 100 m²); b2: c has no distance; b3: no lots.
    np.testing.assert_allclose(shares, [0.2, 0.0, np.nan])


def test_land_shares(scene):
    lots, blocks, pois, network = scene
    shares = land_shares(
        lots, lots.geometry.area, blocks, public_space_areas(pois), network
    )
    # b1 reaches nodes 0 and 1: land 500 m², p1 green and LPUGS (50 m²); p2 at
    # 600 m is beyond. b2 reaches node 3 only: land 900 m², p3 green (100 m²).
    np.testing.assert_allclose(shares[GREEN_KEY], [0.1, 100 / 900, np.nan])
    np.testing.assert_allclose(shares[LPUGS_KEY], [0.1, 0.0, np.nan])


def test_block_perimeter():
    from shapely.geometry import MultiPolygon, Polygon

    from reimagina_test_port.indicators.streets.calculation import block_perimeter

    holed = Polygon(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [[(40, 40), (60, 40), (60, 60), (40, 60)]],
    )
    parts = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 30, 10)])
    blocks = gpd.GeoDataFrame(geometry=[holed, parts, None], crs=CRS)
    # The hole's outline counts (``geometry.length``); the parts add up.
    np.testing.assert_allclose(block_perimeter(blocks, CRS), [480, 80, np.nan])
