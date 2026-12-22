"""Lyra metric reimagina_walkability: the ULI's walkability per block, in absolute
form, from built form's lots, population access's distances and the road
network."""

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import table_schema, timed
from reimagina_test_port.common.schema import IDENTITY, identity_columns
from reimagina_test_port.indicators.accessibility.model import resolve_access_crs
from reimagina_test_port.indicators.population_access.nodes import DISTANCE_OUTPUT
from reimagina_test_port.indicators.streets.calculation import intersections
from reimagina_test_port.indicators.walkability.calculation import (
    DAILY_LIVING_KEY,
    INTERSECTION_KEY,
    POPULATION_KEY,
    WALKABILITY_KEY,
    daily_living,
    neighbourhood_densities,
    walkability,
)
from reimagina_test_port.scenario.nodes import node_parameters

OUTPUT = "reimagina_walkability_blocks"


@metric(
    code_revision="1",
    name="reimagina_walkability",
    description=(
        "The ULI's walkability per block in absolute form (Carl Higgs' proposal): "
        "the mean of daily living within 300 m over 3 (fresh food, convenience "
        "store, public transport stop), neighbourhood population density over "
        "5,700 per km² and neighbourhood intersection density over 100 per km², "
        "each capped at 1. The neighbourhood is GHSCI's: the 100 m cells holding "
        "a road network node within 1 km of the block's. No thermal attenuation."
    ),
    inputs={
        "lots": Dependency(
            "reimagina_built_form_lots", producer="reimagina_built_form"
        ),
        "blocks": Dependency(
            "reimagina_built_form_blocks", producer="reimagina_built_form"
        ),
        "distances": Dependency(
            DISTANCE_OUTPUT, producer="reimagina_nearest_poi_distance"
        ),
        "nodes": Dependency(
            "reimagina_road_network_nodes", producer="reimagina_road_network"
        ),
        "edges": Dependency(
            "reimagina_road_network_edges", producer="reimagina_road_network"
        ),
    },
    outputs={
        OUTPUT: table_schema(
            columns=[
                *identity_columns(),
                pa.Column(
                    "float64",
                    name=DAILY_LIVING_KEY,
                    nullable=True,
                    description="How many of a fresh food store, a convenience store and a "
                    "public transport stop are within 300 m over the road network "
                    "(0-3); its lots' average weighted by population. Null "
                    "without residents.",
                    metadata={"unit": "count"},
                ),
                pa.Column(
                    "float64",
                    name=POPULATION_KEY,
                    nullable=True,
                    description="Mean population density (persons/km²) of the 100 m cells "
                    "holding a road network node within 1 km of the block's.",
                    metadata={"unit": None},
                ),
                pa.Column(
                    "float64",
                    name=INTERSECTION_KEY,
                    nullable=True,
                    description="Mean intersection density (per km²) of the 100 m cells "
                    "holding a road network node within 1 km of the block's.",
                    metadata={"unit": "count/km**2"},
                ),
                pa.Column(
                    "float64",
                    name=WALKABILITY_KEY,
                    nullable=True,
                    description="Mean of daily living over 3, population density over 5,700 "
                    "and intersection density over 100, each capped at 1 (0-1). "
                    "Null where one is.",
                    metadata={"unit": "dimensionless"},
                ),
            ],
            geometry="geometry",
        )
    },
)
def walkability_metric(
    parameters: node_parameters("reimagina_walkability"),
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    distances: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    context: RunContext,
) -> gpd.GeoDataFrame:
    # pandana only where this metric runs.
    from reimagina_test_port.indicators.accessibility.model import build_network

    crs = resolve_access_crs(blocks)
    result = blocks[IDENTITY + ["geometry"]].copy()
    aligned = distances.set_index("id").reindex(lots["id"]).reset_index(drop=True)
    with timed("daily living", context.logger):
        result[DAILY_LIVING_KEY] = daily_living(
            lots.reset_index(drop=True), aligned, blocks["id"]
        )
    with timed("neighbourhood densities", context.logger):
        densities = neighbourhood_densities(
            build_network(nodes, edges),
            lots.to_crs(crs),
            blocks.to_crs(crs),
            intersections(edges),
        )
    for key, values in densities.items():
        result[key] = values
    result[WALKABILITY_KEY] = walkability(
        result[DAILY_LIVING_KEY].to_numpy("float64"),
        result[POPULATION_KEY].to_numpy("float64"),
        result[INTERSECTION_KEY].to_numpy("float64"),
    )
    return result
