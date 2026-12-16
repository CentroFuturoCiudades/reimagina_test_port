"""Access indicators scored per lot and averaged to blocks (composites/access_scores,
recipe R15), by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from reimagina_test_port.indicators.composites.access_scores import (
    access_leaves,
    access_scores,
)


def soft(d, t=300.0, k=5.0):
    return 1 / (1 + math.exp(k * (d - t) / t))


def test_scores_are_averaged_after_the_transform():
    lots = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "parent_id": ["b1", "b1", "b2", "b3"],
            "population": [10.0, 30.0, 5.0, 0.0],
        }
    )
    blocks = pd.DataFrame({"id": ["b1", "b2", "b3"]})
    distances = pd.DataFrame(
        {
            "id": ["d", "c", "b", "a"],
            "distance_m_health": [50.0, np.nan, 900.0, 100.0],
            "distance_m_petrol_station": [50.0, np.nan, 100.0, 400.0],
        }
    )
    leaves = [
        {
            "name": "primary_healthcare",
            "variable": "distance_m_health",
            "transform": {"soft_threshold": 300},
        },
        {
            "name": "petrol_250m",
            "variable": "distance_m_petrol_station",
            "transform": {"steps": [[250, 0]], "beyond": 1},
        },
    ]
    scores = access_scores(lots, blocks, distances, leaves)
    blocks_out = scores["blocks"]
    # b1: (10 × s(100) + 30 × s(900)) / 40, not s(700) of the average distance.
    expected = (10 * soft(100) + 30 * soft(900)) / 40
    assert blocks_out.loc[0, "primary_healthcare"] == pytest.approx(expected)
    assert abs(expected - soft(700)) > 0.2
    # b2: no health within reach scores 0, no petrol station within reach 1.
    assert blocks_out.loc[1, "primary_healthcare"] == 0
    assert blocks_out.loc[1, "petrol_250m"] == 1
    # b1 petrol: a within 250 m (0), b beyond (1): 30 / 40.
    assert blocks_out.loc[0, "petrol_250m"] == pytest.approx(0.25)
    # b3 has no residents.
    assert blocks_out.loc[2].isna().all()
    # Lots keep their own score.
    assert scores["lots"].loc[3, "primary_healthcare"] == pytest.approx(soft(50))


def test_access_leaves_are_listed_once():
    leaf = {"name": "x", "source": "access_scores", "variable": "distance_m_health"}
    config = {
        "trees": [
            {
                "name": "index",
                "children": [
                    {"name": "a", "children": [leaf]},
                    {"ref": "a"},
                    {
                        "name": "b",
                        "children": [{**leaf}, {"name": "y", "source": "streets"}],
                    },
                ],
            }
        ]
    }
    assert [leaf["name"] for leaf in access_leaves(config)] == ["x"]
