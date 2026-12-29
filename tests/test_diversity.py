"""POI diversity: hand-checked entropies on a hand-made street and on the synthetic
snapshot."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from lyra.runtime.local import LocalRunner
from shapely.geometry import Point, box

from reimagina_test_port.indicators.population_access.access_calculation import (
    entries,
    street_network,
)
from reimagina_test_port.indicators.population_access.diversity_calculation import (
    diversity,
    lot_entries,
    poi_diversity,
    reachable,
    reached,
    within_lots,
)
from reimagina_test_port.plugin import create_snapshot_plugin

CRS = "EPSG:32611"


def street():
    """A straight street along y=0, with nodes every 1000 m up to 3000 m."""
    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "x": [0.0, 1000, 2000, 3000], "y": 0.0})
    edges = pd.DataFrame({"from": [1, 2, 3], "to": [2, 3, 4], "distance": 1000.0})
    return street_network(nodes, edges)


def points(*xy) -> gpd.GeoSeries:
    return gpd.GeoSeries([Point(x, y) for x, y in xy], crs=CRS)


def normalised(*counts: float, k: int) -> float:
    share = np.array(counts) / sum(counts)
    return float(-(share * np.log(share)).sum() / np.log(k))


def test_reachable_walks_like_the_nearest_distance():
    network = street()
    lots = entries(points((500, 10), (1500, 10)), network)
    pois = entries(points((550, 5), (1100, 5)), network)
    # Along the street, without the POIs' own 5 m to it: 50 + 10 = 60 and
    # 400 + 10 = 410 m; across the node at 1000 m: 500 + 10 + 100 = 610 and
    # 950 + 10 = 960 m.
    pairs = pd.concat(reachable(lots, pois, network, 500))
    assert set(map(tuple, pairs.to_numpy())) == {(0, 0), (1, 1)}
    pairs = pd.concat(reachable(lots, pois, network, 612))
    assert set(map(tuple, pairs.to_numpy())) == {(0, 0), (1, 1), (0, 1)}


def test_entropy_of_the_subcategories_counted_at_the_nodes():
    lots = gpd.GeoDataFrame(
        geometry=[
            Point(1250, 10),
            Point(500, 10),
            Point(2500, 10),
            None,
            box(1490, 5, 1510, 25),
        ],
        crs=CRS,
    )
    pois = gpd.GeoSeries(
        [
            # Within 100 m of the node at 1000 m, three of a and one of b: two POIs
            # share the place at 1040 m, and the box is one POI however many
            # entries it has.
            Point(950, 5),
            Point(1040, 5),
            Point(1040, 5),
            box(1060, 2, 1080, 8),
            # Within 100 m of the node at 2000 m, only one of b.
            Point(2020, 5),
            # Beside the first lot, but far from every node.
            Point(1300, 5),
        ],
        crs=CRS,
    )
    types = ["a", "a", "b", "a", "b", "a"]
    # k = 3 is the set's, though only two subcategories are there.
    values = poi_diversity(lots, pois, types, street(), CRS, 100, 3)
    # The corners of the last lot join the street at 490 and 510 m of its segment.
    corners = (normalised(3 * 0.51, 1, k=3) + normalised(3 * 0.49, 1, k=3)) / 2
    np.testing.assert_allclose(
        values,
        [
            # A quarter of the way from the node at 1000 m to the one at 2000 m.
            normalised(0.75 * 3, 0.75 + 0.25, k=3),
            # Halfway from the node at 0 m, which counts nothing.
            normalised(3, 1, k=3),
            0,
            np.nan,
            corners,
        ],
    )
    # One subcategory counted is 0, not -0.0.
    assert not np.signbit(values[2])
    # The lots' entries, built once and shared across sets, give the same.
    origins = lot_entries(lots, street(), CRS)
    np.testing.assert_array_equal(
        poi_diversity(lots, pois, types, street(), CRS, 100, 3, origins), values
    )


def test_reached_adds_up_the_weights():
    lots = gpd.GeoDataFrame(geometry=[Point(500, 10), Point(2500, 10), None], crs=CRS)
    # Two establishments share the place at 520 m; one has no workers; the last
    # is beyond 100 m of every lot.
    pois = points((480, 5), (520, 5), (520, 5), (2520, 5), (2900, 5))
    counts, totals, measured = reached(
        lots,
        pois,
        ["a", "b", "a", "b", "a"],
        street(),
        CRS,
        100,
        weights=[3.0, 10.0, 2.0, None, 50.0],
    )
    np.testing.assert_array_equal(totals, [15.0, 0.0, 0.0])
    np.testing.assert_array_equal(counts, [[2, 1], [0, 1], [0, 0]])
    np.testing.assert_array_equal(measured, [True, True, False])


def test_blocks_average_their_lots_weighted_by_population():
    lots = pd.DataFrame(
        {
            "parent_id": ["a", "a", "a", "b"],
            "population": [10.0, 30.0, 20.0, 0.0],
        }
    )
    blocks = pd.DataFrame({"id": ["a", "b", "c"]})
    block = diversity(lots, blocks, np.array([0.5, 1.0, np.nan, 0.8]))["blocks"]
    # The lot without a value does not count; without residents, no average.
    assert block[0] == pytest.approx((10 * 0.5 + 30 * 1.0) / 40)
    assert np.isnan(block[1:]).all()


def test_within_lots_over_the_categories_present():
    lots = pd.DataFrame({"id": ["a", "b", "c"], "parent_id": ["X", "X", "Y"]})
    blocks = pd.DataFrame({"id": ["X", "Y", "Z"]})
    # Lot a holds a bakery and a pharmacy, b another bakery, c a bank. Places
    # without lot, without category or in a lot not read do not count.
    parents = pd.Series(["a", "a", "b", "c", None, "a", "elsewhere"])
    categories = pd.Series(
        ["bakery", "pharmacy", "bakery", "financial", "bakery", None, "bakery"]
    )
    values = within_lots(lots, blocks, parents, categories)
    # k is the categories there: two even ones are 1, one alone is 0.
    np.testing.assert_allclose(values["lots"], [1, 0, 0])
    # X counts its lots' places: two bakeries and a pharmacy, k = 2. Z has no lots.
    np.testing.assert_allclose(values["blocks"], [normalised(2, 1, k=2), 0, np.nan])
    assert not np.signbit(values["blocks"][1])


def test_snapshot_without_category_scores_zero():
    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": create_snapshot_plugin()}
    )
    outputs = runner.run(
        "reimagina_poi_diversity", parameters={"snapshot": "synthetic"}
    ).tables
    # The synthetic POIs have no category, so no subcategory: 0 where measured.
    lots = outputs["reimagina_poi_diversity_lots"]["diversity_fresh_food"]
    assert lots.notna().any()
    assert (lots.dropna() == 0).all()
    blocks = outputs["reimagina_poi_diversity_blocks"].set_index("id")
    assert np.isnan(blocks.loc["block-empty", "diversity_fresh_food"])


def test_hospitals_and_specialist_clinics_count_without_being_destinations():
    from reimagina_test_port.scenario import source

    # No poi_catalog type takes them: one row each, without poi_type.
    assert source.poi_types({}, {"category": "hospital"}, "amenity") == [None]
    assert source.poi_types({}, {"category": "specialist_clinic"}, "amenity") == [None]
    # Other categories that meet no type stay out.
    assert source.poi_types({}, {"category": "museum"}, "amenity") == []
