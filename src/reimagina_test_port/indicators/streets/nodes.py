"""Lyra metric reimagina_streets: bike lane, street lighting, tree and sidewalk
coverage per block, from the scenario's right_of_way streets, and street connectivity,
from its road network."""

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import table_schema, timed
from reimagina_test_port.common.schema import IDENTITY, identity_columns
from reimagina_test_port.indicators.accessibility.model import resolve_access_crs
from reimagina_test_port.indicators.streets.calculation import (
    COVERAGE_KEYS,
    MAJOR_ROAD_KEY,
    block_perimeter,
    coverage_by_block,
    intersection_density,
)
from reimagina_test_port.scenario.nodes import BLOCKS, node_parameters

OUTPUT = "reimagina_streets_blocks"


@metric(
    code_revision="1",
    name="reimagina_streets",
    description=(
        "What the streets around each block are like (ULI 'Bicycle lanes "
        "coverage', 'Protected bicycle lanes coverage' and 'Presence of street "
        "lighting'): of the length of the streets (right_of_way) within 500 m "
        "of the block, the share whose bands include a bike lane, of any kind "
        "and protected only, and the share that is lit, under tree canopy and "
        "with a sidewalk; and how connected they "
        "are ('Street connectivity'): intersections per km² within 1 km over the "
        "road network, from the node nearest the block; the block's size "
        "('Block size'): its perimeter; and its proximity to major roads: the "
        "metres of major road within 500 m."
    ),
    inputs={
        # Where blocks are: their geometry, not their built form.
        "blocks": BLOCKS,
        "streets": Dependency(
            "reimagina_scenario_rights_of_way",
            producer="reimagina_scenario_rights_of_way",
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
                    name="bike_lane_coverage",
                    nullable=True,
                    description="Share (0-1) of the street length within 500 m of the block with "
                    "a bike lane band. Null without streets.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name="protected_bike_lane_coverage",
                    nullable=True,
                    description="As bike_lane_coverage, counting only protected bike lanes.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name="street_lighting_coverage",
                    nullable=True,
                    description="Share (0-1) of the street length within 500 m of the block that "
                    "is lit (streetlights weighted by length). Null without streets "
                    "with a value.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name="street_tree_coverage",
                    nullable=True,
                    description="Share (0-1) of the streets within 500 m of the block under tree "
                    "canopy (tree_coverage weighted by length). Null without streets "
                    "with a value.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name="sidewalk_coverage",
                    nullable=True,
                    description="Share (0-1) of the street length within 500 m of the block with "
                    "a sidewalk (sidewalks weighted by length). Null without streets "
                    "with a value.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name=MAJOR_ROAD_KEY,
                    nullable=True,
                    description="Metres of major road (streets with major_road 1) within 500 m "
                    "of the block, the streets' length clipped to that neighbourhood. Null "
                    "where no street around has major_road.",
                    metadata={"unit": "m"},
                ),
                pa.Column(
                    "float64",
                    name="intersection_density",
                    nullable=True,
                    description="Intersections (nodes of three or more streets) within 1 km over "
                    "the road network, per km² of a 1 km circle.",
                    metadata={"unit": "count/km**2"},
                ),
                pa.Column(
                    "float64",
                    name="block_perimeter_m",
                    nullable=True,
                    description="Length of the block's outline (its perimeter). Null without "
                    "geometry.",
                    metadata={"unit": "m"},
                ),
            ],
            geometry="geometry",
        )
    },
)
def streets(
    parameters: node_parameters("reimagina_streets"),
    blocks: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    context: RunContext,
) -> gpd.GeoDataFrame:
    # pandana only where the streets metric runs.
    from reimagina_test_port.indicators.accessibility.model import build_network

    crs = resolve_access_crs(blocks)
    with timed("street coverage", context.logger):
        values = coverage_by_block(blocks, streets, crs)
    result = blocks[IDENTITY + ["geometry"]].copy()
    for key in [*COVERAGE_KEYS, MAJOR_ROAD_KEY]:
        result[key] = values[key].to_numpy()
    with timed("street connectivity", context.logger):
        network = build_network(nodes, edges)
        result["intersection_density"] = intersection_density(blocks, network, edges)
    result["block_perimeter_m"] = block_perimeter(blocks, crs)
    return result
