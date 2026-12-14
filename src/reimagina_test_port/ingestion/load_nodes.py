"""Lyra nodes that load a project from a package: ``reimagina_baseline_load``,
``reimagina_child_diff`` and ``reimagina_child_load``.

The package of a scenario is registered in ``scenario_file`` (kind ``load_package``).
The elements come from the package providers (``catalogs.lyra_adapter``); the job's
caller asks for them with a ``LoadPlan``: a baseline loads its whole package, a child
loads its base's package plus the interventions of its own. The database sees only
the project's ids (``uuid5``), never the package prefix.

These nodes are in ``create_loading_plugin`` (they need the providers' resources), not
in the production graph yet.
"""

import geopandas as gpd
import pandas as pd
import psycopg
from lyra.contracts.errors import MetricInputError
from lyra.sdk import LocationDependency, MetricParameters, metric
from pydantic import Field

from reimagina_test_port.catalogs import lyra_adapter, package_cache
from reimagina_test_port.catalogs.changes import ChangeError
from reimagina_test_port.catalogs.contracts import ORDER
from reimagina_test_port.common.nodes import TableOutput, Unit, column
from reimagina_test_port.common.revision import CODE_REVISION, DATABASE
from reimagina_test_port.ingestion import baseline_writer, child_writer
from reimagina_test_port.ingestion.nodes import (
    BASELINE_WRITE_DECLARATION,
    UUID_PATTERN,
    WRITTEN_COLUMNS,
    baseline_attributes,
)
from reimagina_test_port.scenario.source import resolve_dsn

INPUTS = {
    lyra_adapter.INPUT_NAMES[t]: LocationDependency(
        provider=lyra_adapter.provider_id(t)
    )
    for t in ORDER
}


class LoadParameters(MetricParameters):
    """Scenario to fill, created beforehand in the API."""

    project_id: str = Field(pattern=UUID_PATTERN, description="Project UUID.")
    scenario_id: str = Field(pattern=UUID_PATTERN, description="Scenario UUID.")
    dry_run: bool = Field(
        default=False, description="Compute and count the rows, then roll back."
    )
    catalogs: list[str] = Field(
        default_factory=list,
        description=(
            "Catalogs the package has (child load): one with no elements is written "
            "empty, so the child removes all of the base's. The rest are left alone."
        ),
    )


class DiffParameters(MetricParameters):
    scenario_id: str = Field(pattern=UUID_PATTERN, description="Child scenario UUID.")


def _tables(**frames: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    return {t: frames[lyra_adapter.INPUT_NAMES[t]] for t in ORDER}


# ------------------------------------------------------------------ baseline

BASELINE_LOAD_DECLARATION = BASELINE_WRITE_DECLARATION


@metric(
    name="reimagina_baseline_load",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "Write a load package (the elements the package providers return for the "
        "ids given) into an existing baseline scenario of a project, in one "
        "transaction, like reimagina_baseline_write does for the data lake's "
        "city. Running it again replaces the scenario's rows."
    ),
    inputs=INPUTS,
    outputs={"reimagina_baseline_load": BASELINE_LOAD_DECLARATION},
)
def baseline_load(
    parameters: LoadParameters,
    blocks: gpd.GeoDataFrame,
    lots: gpd.GeoDataFrame,
    amenities: gpd.GeoDataFrame,
    establishments: gpd.GeoDataFrame,
    rights_of_way: gpd.GeoDataFrame,
    junctions: gpd.GeoDataFrame,
    bus_stops: gpd.GeoDataFrame,
    stations: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Final node: one summary row."""
    tables = lyra_adapter.writer_tables(
        _tables(
            blocks=blocks,
            lots=lots,
            amenities=amenities,
            establishments=establishments,
            rights_of_way=rights_of_way,
            junctions=junctions,
            bus_stops=bus_stops,
            stations=stations,
        ),
        parameters.project_id,
    )
    attributes = baseline_attributes(
        tables.get("right_of_way", pd.DataFrame()),
        tables.get("junction", pd.DataFrame()),
    )
    try:
        counts = baseline_writer.write_baseline(
            parameters.project_id,
            parameters.scenario_id,
            tables,
            attributes,
            dry_run=parameters.dry_run,
            isolate_ids=True,
        )
    except baseline_writer.BaselineScenarioError as exc:
        raise MetricInputError(
            "reimagina_baseline_load", "parameters.scenario_id", str(exc)
        ) from exc
    by_type = counts.pop("by_type")
    written = {name: by_type.get(t, 0) for t, name in WRITTEN_COLUMNS.items()}
    return pd.DataFrame([{**counts, **written, "dry_run": parameters.dry_run}])


# --------------------------------------------------------------------- child

_COUNT_COLUMNS = [
    column("element_type", "string", None, "Catalog."),
    column("added", "integer", Unit.COUNT, "Elements the child adds."),
    column("updated", "integer", Unit.COUNT, "Elements the child edits."),
    column("removed", "integer", Unit.COUNT, "Elements the child removes."),
]
CHILD_DIFF_DECLARATION = TableOutput(_COUNT_COLUMNS)
CHILD_LOAD_DECLARATION = TableOutput(
    [
        *_COUNT_COLUMNS,
        column("attribute_values", "integer", Unit.COUNT, "Attribute rows written."),
        column("dry_run", "boolean", None, "Whether the changes were rolled back."),
    ]
)

_PARENT = (
    "SELECT parent_scenario_id::text FROM reimagina_urbano.scenarios "
    "WHERE id = %s::uuid AND deleted_at IS NULL"
)


def _counts(summary: dict[str, dict[str, int]]) -> list[dict]:
    return [
        {
            "element_type": t,
            "added": c["add"],
            "updated": c["update"],
            "removed": c["remove"],
        }
        for t, c in summary.items()
    ]


def child_packages(
    scenario_id: str,
) -> tuple[str, package_cache.CachedPackage, package_cache.CachedPackage]:
    """``(base scenario id, base package, child package)`` of a child scenario, from
    scenario_file; the packages are cached.

    Raises:
        MetricInputError: the scenario is not a child or lacks a package.
    """
    name = "parameters.scenario_id"
    with psycopg.connect(resolve_dsn()) as conn:
        row = conn.execute(_PARENT, (scenario_id,)).fetchone()
    if row is None:
        raise MetricInputError(
            "reimagina_child_diff", name, "The scenario does not exist."
        )
    if row[0] is None:
        raise MetricInputError(
            "reimagina_child_diff", name, "The scenario is a baseline."
        )
    found = []
    for owner, what in ((row[0], "its base"), (scenario_id, "the child")):
        registered = package_cache.scenario_package(owner)
        if registered is None:
            raise MetricInputError(
                "reimagina_child_diff", name, f"{what} has no load package."
            )
        found.append(package_cache.materialize(*registered))
    return row[0], found[0], found[1]


@metric(
    name="reimagina_child_diff",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "What a child scenario's load package changes with respect to its base "
        "scenario's package: elements added, edited and removed per catalog. "
        "Fails when an element is left without its parent."
    ),
    outputs={"reimagina_child_diff": CHILD_DIFF_DECLARATION},
)
def child_diff(parameters: DiffParameters) -> pd.DataFrame:
    _, base, child = child_packages(parameters.scenario_id)
    try:
        plan = lyra_adapter.child_plan(base, child)
    except ChangeError as exc:
        raise MetricInputError(
            "reimagina_child_diff", "parameters.scenario_id", str(exc)
        ) from exc
    return pd.DataFrame(_counts(plan.changes.summary()))  # ty: ignore[possibly-missing-attribute]


@metric(
    name="reimagina_child_load",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "Write a child scenario from the city its base package plus the child's "
        "interventions give (the elements the providers return): only what differs "
        "from the base is stored, like a fork edited in the app. Running it again "
        "replaces the child's rows."
    ),
    inputs=INPUTS,
    outputs={"reimagina_child_load": CHILD_LOAD_DECLARATION},
)
def child_load(
    parameters: LoadParameters,
    blocks: gpd.GeoDataFrame,
    lots: gpd.GeoDataFrame,
    amenities: gpd.GeoDataFrame,
    establishments: gpd.GeoDataFrame,
    rights_of_way: gpd.GeoDataFrame,
    junctions: gpd.GeoDataFrame,
    bus_stops: gpd.GeoDataFrame,
    stations: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Final node: one row per catalog."""
    tables = lyra_adapter.writer_tables(
        _tables(
            blocks=blocks,
            lots=lots,
            amenities=amenities,
            establishments=establishments,
            rights_of_way=rights_of_way,
            junctions=junctions,
            bus_stops=bus_stops,
            stations=stations,
        ),
        parameters.project_id,
        keep_empty=parameters.catalogs,
    )
    try:
        result = child_writer.write_child(
            parameters.project_id,
            parameters.scenario_id,
            tables,
            dry_run=parameters.dry_run,
        )
    except (child_writer.ChildScenarioError, ChangeError) as exc:
        raise MetricInputError(
            "reimagina_child_load", "parameters.scenario_id", str(exc)
        ) from exc
    rows = _counts(result.changes.summary())
    for row in rows:
        row["attribute_values"] = result.attribute_values
        row["dry_run"] = parameters.dry_run
    return pd.DataFrame(rows).astype({"dry_run": "boolean"})


LOAD_METRICS = [baseline_load, child_diff, child_load]
