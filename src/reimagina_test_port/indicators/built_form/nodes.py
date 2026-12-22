"""Lyra nodes for built-form indicators: reimagina_lot_built_form (lot formulas)
and reimagina_built_form (lot values summed into their blocks)."""

from typing import Any

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import (
    Parameters,
    parameters_for,
    table_schema,
    timed,
)
from reimagina_test_port.common.schema import (
    ATTRIBUTES,
    IDENTITY,
    UNITS,
    identity_columns,
)
from reimagina_test_port.indicators.built_form.calculation import (
    block_indicators,
    lot_indicators,
)


def built_form_declaration() -> pa.DataFrameSchema:
    """Identity, built-form keys (as indicator_catalog) and geometry."""
    columns = identity_columns()
    for key, unit in UNITS.items():
        description = (
            "Housing density in homes per hectare (viv/ha)."
            if key == "density"
            else key.replace("_", " ")
        )
        columns.append(
            pa.Column(
                "float64",
                name=key,
                nullable=True,
                description=description,
                metadata={"unit": unit},
            )
        )
    return table_schema(columns=columns, geometry="geometry")


def plain_record(row: dict[str, Any]) -> dict[str, Any]:
    """Translate tabular missing values to the source algorithm's nulls."""
    return {key: None if pd.isna(value) else value for key, value in row.items()}


def result_frame(source: gpd.GeoDataFrame, values: list[dict]) -> gpd.GeoDataFrame:
    """Attach indicators positionally, preserving IDs, order, and geometry."""
    result = source[IDENTITY + ["geometry"]].copy()
    for key in UNITS:
        # float64: Lyra checks the declared type; None is NaN.
        result[key] = pd.array([value[key] for value in values], dtype="float64")
    return result


def lot_built_form(lots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Lot indicators; density in viv/ha as indicator_catalog."""
    values = [
        lot_indicators(plain_record(row)) for row in lots[ATTRIBUTES].to_dict("records")
    ]
    return result_frame(lots, values)


def built_form(
    lots: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame
) -> dict[str, gpd.GeoDataFrame]:
    """Aggregate upstream lot values into their blocks."""
    children: dict[str, list[dict]] = {}
    for row in lots[["parent_id", *UNITS]].to_dict("records"):
        record = plain_record(row)
        children.setdefault(record.pop("parent_id"), []).append(record)
    values = [
        block_indicators(children.get(identifier, [])) for identifier in blocks.id
    ]
    return {
        "reimagina_built_form_lots": lots.copy(),
        "reimagina_built_form_blocks": result_frame(blocks, values),
    }


def built_form_metrics(
    parameters_type: Parameters,
    lots: Dependency,
    blocks: Dependency,
) -> list:
    """Built-form metrics over one source's lot and block outputs."""

    def lot_handler(
        parameters, lots: gpd.GeoDataFrame, context: RunContext
    ) -> gpd.GeoDataFrame:
        with timed("lot built-form", context.logger):
            return lot_built_form(lots)

    def block_handler(
        parameters,
        lots: gpd.GeoDataFrame,
        blocks: gpd.GeoDataFrame,
        context: RunContext,
    ) -> dict[str, gpd.GeoDataFrame]:
        with timed("block built-form", context.logger):
            return built_form(lots, blocks)

    block_inputs = {
        "lots": Dependency(
            "reimagina_lot_indicators", producer="reimagina_lot_built_form"
        ),
        "blocks": blocks,
    }
    lot_handler.__annotations__["parameters"] = parameters_for(
        parameters_type, "reimagina_lot_built_form", {"lots": lots}
    )
    block_handler.__annotations__["parameters"] = parameters_for(
        parameters_type, "reimagina_built_form", block_inputs
    )
    return [
        metric(
            code_revision="1",
            name="reimagina_lot_built_form",
            description="Calculate built-form indicators for every lot.",
            inputs={"lots": lots},
            outputs={"reimagina_lot_indicators": built_form_declaration()},
        )(lot_handler),
        metric(
            code_revision="1",
            name="reimagina_built_form",
            description="Return lot indicators and their block aggregates.",
            inputs=block_inputs,
            outputs={
                "reimagina_built_form_lots": built_form_declaration(),
                "reimagina_built_form_blocks": built_form_declaration(),
            },
        )(block_handler),
    ]
