"""Lyra metric reimagina_public_space: LPUGS land-area shares per block, from the
scenario's lots, public spaces, walking distances and road network."""

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import table_schema, timed
from reimagina_test_port.common.schema import IDENTITY, identity_columns
from reimagina_test_port.indicators.accessibility.model import resolve_access_crs
from reimagina_test_port.indicators.population_access.nodes import DISTANCE_OUTPUT
from reimagina_test_port.indicators.public_space.calculation import (
    GREEN_KEY,
    LPUGS_KEY,
    LPUGS_TYPE,
    NEAR_KEY,
    land_near_lpugs,
    land_shares,
    public_space_areas,
)
from reimagina_test_port.scenario.nodes import node_parameters

OUTPUT = "reimagina_public_space_blocks"


@metric(
    code_revision="1",
    name="reimagina_public_space",
    description=(
        "Large public green space (LPUGS) land-area shares per block, the ULI "
        "sheet's 'LPUGS Accessibility' and 'LPUGS Availability': the share of its "
        "lot area within 500 m over the road network of an LPUGS, and of the land "
        "within 500 m over the road network of the block, the share in green "
        "public spaces (at least 15% canopy) and in LPUGS."
    ),
    inputs={
        "lots": Dependency("reimagina_scenario_lots", producer="reimagina_scenario"),
        "blocks": Dependency(
            "reimagina_built_form_blocks", producer="reimagina_built_form"
        ),
        "pois": Dependency(
            "reimagina_scenario_pois", producer="reimagina_scenario_pois"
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
                    name=NEAR_KEY,
                    nullable=True,
                    description="Share (0-1) of the block's lot area in lots within 500 m over "
                    "the road network of an LPUGS. Null without lot area.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name=GREEN_KEY,
                    nullable=True,
                    description="Of the lot area within 500 m over the road network of the "
                    "block, the share (0-1) in public spaces with at least 15% "
                    "canopy. Null without block geometry or land within reach.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name=LPUGS_KEY,
                    nullable=True,
                    description="Of the lot area within 500 m over the road network of the "
                    "block, the share (0-1) in LPUGS. Null without block geometry "
                    "or land within reach.",
                    metadata={"unit": "dimensionless"},
                ),
            ],
            geometry="geometry",
        )
    },
)
def public_space(
    parameters: node_parameters("reimagina_public_space"),
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    pois: gpd.GeoDataFrame,
    distances: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    context: RunContext,
) -> gpd.GeoDataFrame:
    # pandana only where this metric runs.
    from reimagina_test_port.indicators.accessibility.model import build_network

    crs = resolve_access_crs(blocks)
    lots = lots.to_crs(crs)
    area = lots.geometry.area.fillna(0.0)
    distance = (
        distances.set_index("id")[f"distance_m_{LPUGS_TYPE}"]
        .reindex(lots["id"])
        .astype("float64")
    )
    result = blocks[IDENTITY + ["geometry"]].copy()
    with timed("land near LPUGS", context.logger):
        result[NEAR_KEY] = land_near_lpugs(lots, area, distance, blocks["id"])
    with timed("green and LPUGS land", context.logger):
        network = build_network(nodes, edges)
        shares = land_shares(
            lots,
            area,
            blocks.to_crs(crs),
            public_space_areas(pois.to_crs(crs)),
            network,
        )
    for key, values in shares.items():
        result[key] = values
    return result
