"""Lyra metric reimagina_land_use: net residential density, commercial land share and
land use mix per block, from its lots' attributes and built form's homes."""

import geopandas as gpd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import table_schema, timed
from reimagina_test_port.common.schema import IDENTITY, identity_columns
from reimagina_test_port.indicators.land_use.calculation import (
    KEYS,
    land_use_by_block,
)
from reimagina_test_port.scenario.nodes import node_parameters

OUTPUT = "reimagina_land_use_blocks"


@metric(
    code_revision="1",
    name="reimagina_land_use",
    description=(
        "Walkability components per block from what its lots are (ULI 'Net "
        "residential density', 'Commercial land use proportion' and 'Land use "
        "mix'): homes per hectare of the lots that hold homes (built form's "
        "num_housing_units, as density and population), the share of lot area in "
        "commerce or office, and the normalised entropy of land uses by area."
    ),
    inputs={
        "lots": Dependency("reimagina_scenario_lots", producer="reimagina_scenario"),
        "homes": Dependency(
            "reimagina_built_form_lots", producer="reimagina_built_form"
        ),
        "blocks": Dependency(
            "reimagina_built_form_blocks", producer="reimagina_built_form"
        ),
    },
    outputs={
        OUTPUT: table_schema(
            columns=[
                *identity_columns(),
                # viv/ha, as density; Lyra has no count/ha unit.
                pa.Column(
                    "float64",
                    name="net_residential_density",
                    nullable=True,
                    description="Homes per hectare of the lots that hold homes (viv/ha), with "
                    "built form's num_housing_units. Null without residential land.",
                    metadata={"unit": None},
                ),
                pa.Column(
                    "float64",
                    name="commercial_land_share",
                    nullable=True,
                    description="Share (0-1) of the block's lot area in commerce or office lots.",
                    metadata={"unit": "dimensionless"},
                ),
                pa.Column(
                    "float64",
                    name="land_use_mix",
                    nullable=True,
                    description="Entropy of the lots' land uses by area over the log of the uses "
                    "present (0-1). Null without lots with a land use.",
                    metadata={"unit": "dimensionless"},
                ),
            ],
            geometry="geometry",
        )
    },
)
def land_use(
    parameters: node_parameters("reimagina_land_use"),
    lots: gpd.GeoDataFrame,
    homes: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> gpd.GeoDataFrame:
    units = homes.set_index("id")["num_housing_units"]
    with timed("land use", context.logger):
        values = land_use_by_block(
            lots.assign(num_housing_units=lots["id"].map(units)), blocks["id"]
        )
    result = blocks[IDENTITY + ["geometry"]].copy()
    for key in KEYS:
        result[key] = values[key].to_numpy()
    return result
