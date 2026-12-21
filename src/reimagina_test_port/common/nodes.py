"""What every Lyra node shares: the origins of live sources, the graph's
geometry CRS, strict Pandera output schemas and stage timing."""

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, MetricParameters, Origin
from pandera.engines.geopandas_engine import Geometry

logger = logging.getLogger(__name__)

# Lyra reuses a node's saved result in a later run when nothing it declares has
# changed. A node that reads Reimagina's database or the data lake declares one of
# these unversioned origins (revision None): Lyra then never reuses it, nor any
# node downstream of it, from another run, as before the cache existed.
DATABASE = Origin(
    id="reimagina-postgres",
    description="Reimagina's Postgres: scenarios, elements and catalogs, read live.",
)
LAKE = Origin(
    id="cfc-data-lake",
    description="The CFC data lake (az://), read live: sources, networks, boundaries.",
)
# One origin for a node that reads or writes both: Lyra keeps a node's origins in
# a set, so two would come out of the manifest in a different order each run.
DATABASE_AND_LAKE = Origin(
    id="reimagina-postgres+cfc-data-lake",
    description="Reimagina's Postgres and the CFC data lake, read live.",
)
SNAPSHOTS = Origin(
    id="reimagina-snapshots",
    description="Bundled or prepared GeoParquet snapshots, read live.",
)

# Lyra declares one CRS per geometry column: the scenario's, unless a graph's
# tables have another (the snapshots': geometry_crs).
CRS = "EPSG:4326"
_GEOMETRY_CRS = ContextVar("geometry_crs", default=CRS)


# A graph's parameters: one model for every node (the snapshot graph's), or a
# function of the node's name and inputs that gives its own (the scenario graph's:
# scenario_id and the revisions it depends on, scenario.revisions).
Parameters = (
    type[MetricParameters]
    | Callable[[str, Mapping[str, Dependency]], type[MetricParameters]]
)


def parameters_for(
    parameters: Parameters, name: str, inputs: Mapping[str, Dependency] | None = None
) -> type[MetricParameters]:
    """The parameter model of node ``name``, with ``inputs``."""
    if isinstance(parameters, type):
        return parameters
    return parameters(name, inputs or {})


@contextmanager
def geometry_crs(crs: str) -> Iterator[None]:
    """Tables declared inside declare their geometry in ``crs``."""
    token = _GEOMETRY_CRS.set(crs)
    try:
        yield
    finally:
        _GEOMETRY_CRS.reset(token)


def table_schema(
    columns: list[pa.Column], geometry: str | None = None, crs: str | None = None
) -> pa.DataFrameSchema:
    """A strict Pandera schema of ``columns`` and, with ``geometry``, a geometry
    column in ``crs`` (by default the graph's, ``geometry_crs``)."""
    schema = {column.name: column for column in columns}
    if geometry is not None:
        schema[geometry] = pa.Column(
            Geometry(crs=crs or _GEOMETRY_CRS.get()),
            # Lyra requires a named geometry check: elements may lack a geometry.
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
