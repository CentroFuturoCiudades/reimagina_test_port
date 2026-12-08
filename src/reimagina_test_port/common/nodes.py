"""Helpers every Lyra node uses: stage timing, nullable table columns and the
table declarations Lyra 0.25 had (TableColumn, TableOutput, Unit), now as the
Pandera schemas Lyra takes."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.engines.geopandas_engine import Geometry

logger = logging.getLogger(__name__)

# Lyra declares one CRS per geometry column: the scenario's, unless a graph's
# tables have another (the snapshots': geometry_crs).
CRS = "EPSG:4326"
_GEOMETRY_CRS = ContextVar("geometry_crs", default=CRS)


@contextmanager
def geometry_crs(crs: str) -> Iterator[None]:
    """Tables declared inside declare their geometry in ``crs``."""
    token = _GEOMETRY_CRS.set(crs)
    try:
        yield
    finally:
        _GEOMETRY_CRS.reset(token)


class Unit:
    """Lyra 0.25's units as Pint expressions."""

    METRE = "m"
    SQUARE_METRE = "m**2"
    COUNT = "count"
    COUNT_PER_SQUARE_KILOMETRE = "count/km**2"
    PERCENT = "percent"
    RATIO = "dimensionless"
    SCORE = "dimensionless"


# The source outputs the indicator factories read -> the node producing them;
# Lyra's Dependency names both.
PRODUCERS = {
    **dict.fromkeys(
        ["reimagina_scenario_lots", "reimagina_scenario_blocks"], "reimagina_scenario"
    ),
    "reimagina_scenario_pois": "reimagina_scenario_pois",
    **dict.fromkeys(
        ["reimagina_road_network_nodes", "reimagina_road_network_edges"],
        "reimagina_road_network",
    ),
    **dict.fromkeys(
        ["reimagina_prepared_lots", "reimagina_prepared_blocks"],
        "reimagina_prepared_snapshot",
    ),
    **dict.fromkeys(
        [
            "reimagina_prepared_pois",
            "reimagina_prepared_network_nodes",
            "reimagina_prepared_network_edges",
        ],
        "reimagina_prepared_accessibility",
    ),
}
DTYPES = {"number": "float64", "integer": "int64", "string": "str", "boolean": "bool"}
NULLABLE_DTYPES = DTYPES | {"integer": "Int64", "boolean": "boolean"}


def TableColumn(
    *, name: str, type: str, unit: str | None, description: str, nullable: bool = False
) -> pa.Column:
    return pa.Column(
        (NULLABLE_DTYPES if nullable else DTYPES)[type],
        name=name,
        nullable=nullable,
        description=description,
        metadata={"unit": unit},
    )


def TableOutput(
    columns: list[pa.Column], geometry: str | None = None, crs: str | None = None
) -> pa.DataFrameSchema:
    schema = {column.name: column for column in columns}
    if geometry is not None:
        schema[geometry] = pa.Column(
            Geometry(crs=crs or _GEOMETRY_CRS.get()),
            # Lyra requires a named geometry check; this accepts what 0.25 did.
            checks=pa.Check(lambda values: values.isna() | True, name="geometry"),
            nullable=True,
            description="Geometry.",
            metadata={"unit": None},
        )
    return pa.DataFrameSchema(schema, strict=True)


def as_declared(frame: Any, schema: pa.DataFrameSchema) -> Any:
    """``frame`` with its columns in the types ``schema`` declares (Lyra checks
    them; 0.25 took ints, objects and empty columns); missing values stay missing.
    Text already held as objects stays so (its None is what the writers expect),
    unless the table is empty: Lyra rejects an empty object column."""
    frame = frame.copy()
    for name, column in schema.columns.items():
        kind = column.dtype.type
        if name not in frame or isinstance(column.dtype, Geometry):
            continue
        text = isinstance(kind, pd.StringDtype)
        if text and frame[name].dtype == object and len(frame):
            continue
        frame[name] = frame[name].astype(kind)
    return frame


@contextmanager
def timed(stage: str, log: Any = logger) -> Iterator[None]:
    """Log how long a stage of a job took (to the job's logger in Lyra)."""
    start = time.perf_counter()
    yield
    log.info("%s: %.2fs", stage, time.perf_counter() - start)


def column(name: str, kind: str, unit: str | None, description: str) -> pa.Column:
    """Nullable column."""
    return TableColumn(
        name=name, type=kind, unit=unit, nullable=True, description=description
    )
