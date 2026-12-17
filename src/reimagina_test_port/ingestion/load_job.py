"""Load a scenario from its registered package: the plan job, then the load job.

This is the contract between whoever launches a load and Lyra:

1. ``reimagina_load_plan`` (parameters ``{"scenario_id": S}``) reads the scenario's
   package and returns three tables: ``reimagina_load_plan_summary`` (one row per
   catalog: ``input``, ``provider``, ``element_type``, ``present``, counts),
   ``reimagina_load_plan_ids`` (``input``, ``provider``, ``record_id``) and
   ``reimagina_load_plan_interventions`` (``catalog``, ``intervention_id``,
   ``revision``, ``action`` ``add`` or ``remove``, ``record_id``, ``row``: the added
   record as JSON).
2. ``load_request`` turns those tables into the body of Lyra's ``POST /jobs`` for
   ``reimagina_baseline_load`` (a baseline) or ``reimagina_child_load`` (a child):
   ``metric``, ``parameters`` (``project_id``, ``scenario_id``, ``catalogs``),
   ``inputs`` (the ids per provider) and ``interventions`` (Lyra's JSON form).

``load_scenario`` runs both here with Lyra's ``LocalRunner``; an API runs the same two
jobs on a Lyra server and builds the second one with the same rules.

3. When the load job succeeds, whoever launched it records it: a ``job_run`` row
   (status ``succeeded``) that the scenario's ``scenario_file`` row points to
   (``job_run_id``). The plan job records the package's hash even when nothing is
   written, so the hash alone does not say the scenario is loaded: a scenario is
   loaded with a package when its ``scenario_file`` has that hash and a succeeded
   ``job_run`` (``loaded_package``). Registering another package, or starting a
   load, clears ``job_run_id``. Until Lyra can
select a whole catalog or read interventions by reference, the ids and the added
records travel in the request, so this only suits small cities.
"""

import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import psycopg
from lyra.contracts.interventions import InterventionSpec
from lyra.data.intervention_records import decode_additions
from lyra.data.interventions import Intervention
from lyra.runtime.local import LocalRunner
from lyra.sdk.provider_schema import ProviderSchema
from psycopg import sql

from reimagina_test_port.catalogs import lyra_adapter, package_cache
from reimagina_test_port.scenario.source import SCHEMA, resolve_dsn

logger = logging.getLogger(__name__)

PLAN_METRIC = "reimagina_load_plan"
BASELINE_LOAD_METRIC = "reimagina_baseline_load"
CHILD_LOAD_METRIC = "reimagina_child_load"
SUMMARY = "reimagina_load_plan_summary"
IDS = "reimagina_load_plan_ids"
INTERVENTIONS = "reimagina_load_plan_interventions"

_SCENARIO = (
    "SELECT project_id::text, parent_scenario_id::text "
    "FROM reimagina_urbano.scenarios WHERE id = %s::uuid AND deleted_at IS NULL"
)

Records = Sequence[Mapping[str, Any]]

EXECUTION_NAME = "test_port"  # job_run.execution_name of a load run from here

_CLEAR_LOADED = sql.SQL(
    "UPDATE {scenario_file} SET job_run_id = NULL "
    "WHERE kind = %s AND scenario_id = %s::uuid"
).format(scenario_file=sql.Identifier(SCHEMA, "scenario_file"))
# The status is a literal: in the API's schema it is an ENUM (job_status).
_JOB_RUN = sql.SQL(
    "INSERT INTO {job_run} (id, scenario_id, execution_name, job_name, status, "
    "start_time, end_time) VALUES (%s::uuid, %s::uuid, %s, %s, 'succeeded', "
    "%s, now())"
).format(job_run=sql.Identifier(SCHEMA, "job_run"))
_MARK_LOADED = sql.SQL(
    "UPDATE {scenario_file} SET job_run_id = %s::uuid "
    "WHERE kind = %s AND scenario_id = %s::uuid"
).format(scenario_file=sql.Identifier(SCHEMA, "scenario_file"))
_LOADED = sql.SQL(
    "SELECT f.content_hash FROM {scenario_file} f JOIN {job_run} j "
    "ON j.id = f.job_run_id WHERE f.kind = %s AND f.scenario_id = %s::uuid "
    "AND j.status::text = 'succeeded' AND j.deleted_at IS NULL"
).format(
    scenario_file=sql.Identifier(SCHEMA, "scenario_file"),
    job_run=sql.Identifier(SCHEMA, "job_run"),
)


class LoadJobError(ValueError):
    """The scenario cannot be loaded, or the plan is not what the load needs."""


def plan_request(scenario_id: str) -> dict[str, Any]:
    """The body of Lyra's ``POST /jobs`` for the scenario's plan job."""
    return {"metric": PLAN_METRIC, "parameters": {"scenario_id": str(scenario_id)}}


def _records(table: pd.DataFrame | Records) -> list[dict[str, Any]]:
    if isinstance(table, pd.DataFrame):
        return table.astype(object).where(table.notna(), None).to_dict("records")
    return [dict(row) for row in table]


def load_request(
    plan_tables: Mapping[str, pd.DataFrame | Records],
    *,
    project_id: str,
    scenario_id: str,
    child: bool,
    dry_run: bool = False,
) -> dict[str, Any]:
    """The body of Lyra's ``POST /jobs`` for the load job, from the plan job's tables
    (data frames here, lists of records from Lyra's HTTP result).

    Raises:
        LoadJobError: a table of the plan is missing.
    """
    missing = [n for n in (SUMMARY, IDS, INTERVENTIONS) if n not in plan_tables]
    if missing:
        msg = f"The load plan lacks {', '.join(missing)}."
        raise LoadJobError(msg)
    summary = _records(plan_tables[SUMMARY])
    inputs: dict[str, dict[str, Any]] = {
        str(row["input"]): {"provider": str(row["provider"]), "ids": []}
        for row in summary
    }
    for row in _records(plan_tables[IDS]):
        inputs[str(row["input"])]["ids"].append(str(row["record_id"]))

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in _records(plan_tables[INTERVENTIONS]):
        key = (str(row["catalog"]), str(row["intervention_id"]), str(row["revision"]))
        intervention = grouped.setdefault(
            key,
            {
                "id": key[1],
                "catalog": key[0],
                "revision": key[2],
                "add": [],
                "remove": [],
            },
        )
        if row["action"] == "add":
            intervention["add"].append(json.loads(row["row"]))
        else:
            intervention["remove"].append(str(row["record_id"]))

    parameters: dict[str, Any] = {
        "project_id": str(project_id),
        "scenario_id": str(scenario_id),
        "catalogs": [str(r["element_type"]) for r in summary if bool(r["present"])],
    }
    if dry_run:
        parameters["dry_run"] = True
    return {
        "metric": CHILD_LOAD_METRIC if child else BASELINE_LOAD_METRIC,
        "parameters": parameters,
        "inputs": inputs,
        "interventions": list(grouped.values()),
    }


def native_interventions(specs: Records) -> list[Intervention]:
    """Lyra's JSON interventions as the ``LocalRunner`` takes them, decoded with the
    providers' schemas as Lyra's server decodes a job's JSON."""
    interventions = []
    for value in specs:
        spec = InterventionSpec.model_validate(dict(value))
        element_type = spec.catalog.removeprefix(lyra_adapter.PROVIDER_PREFIX)
        if element_type not in lyra_adapter.PROVIDERS:
            msg = f"Unknown intervention catalog: {spec.catalog!r}"
            raise LoadJobError(msg)
        add = None
        if spec.add:
            schema = ProviderSchema(lyra_adapter.PROVIDERS[element_type].schema)
            add = decode_additions(spec.add, schema.metadata)
        interventions.append(
            Intervention(
                catalog=spec.catalog,
                id=spec.id,
                revision=spec.revision,
                add=add,
                remove=list(spec.remove) if spec.remove else None,
            )
        )
    return interventions


def scenario_of(scenario_id: str, dsn: str | None = None) -> tuple[str, str | None]:
    """``(project_id, parent_scenario_id)`` of a live scenario.

    Raises:
        LoadJobError: the scenario does not exist.
    """
    with psycopg.connect(dsn or resolve_dsn()) as conn:
        row = conn.execute(_SCENARIO, (scenario_id,)).fetchone()
    if row is None:
        msg = f"Scenario {scenario_id} does not exist; create it first."
        raise LoadJobError(msg)
    return row[0], row[1]


@dataclass
class LoadResult:
    """What a load did: the plan's summary, the load job's table and its request."""

    project_id: str
    scenario_id: str
    child: bool
    plan_summary: pd.DataFrame
    written: pd.DataFrame
    request: dict[str, Any]


def _runner(store: Path) -> LocalRunner:
    from reimagina_test_port.plugin import create_plugin

    return LocalRunner.from_definitions(
        {"reimagina-test-port": create_plugin()},
        result_store_path=store / "results.sqlite3",
    )


def _run(runner: LocalRunner, request: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    target = {k: request[k] for k in ("metric", "inputs", "parameters") if k in request}
    interventions = native_interventions(request.get("interventions", []))
    result = runner.run(
        targets={"t": target}, interventions=interventions or None, reuse=False
    )
    return result.targets["t"].tables


def load_scenario(scenario_id: str, *, dry_run: bool = True) -> LoadResult:
    """Load the scenario from its registered package with Lyra, here: the plan job,
    then the load job it describes. A dry run writes nothing (the plan job may still
    record the package's hash in ``scenario_file``).

    The database is ``REIMAGINA_POSTGRES_DSN``; the package is read as the worker
    reads it (``REIMAGINA_PACKAGE_ACCOUNT``, ``REIMAGINA_PACKAGE_SAS_TOKEN`` or the
    signed-in identity, and the cache in ``REIMAGINA_PACKAGE_CACHE``).

    Raises:
        LoadJobError: no such scenario, or the plan lacks a table.
        lyra.contracts.errors.GraphExecutionError: a job failed (no package, an
            invalid child, a write refused).
    """
    project_id, parent = scenario_of(scenario_id)
    if not dry_run:
        clear_loaded(scenario_id)
    started = pd.Timestamp.now(tz="UTC").to_pydatetime()
    with TemporaryDirectory() as store:
        runner = _runner(Path(store))
        logger.info("plan job: %s", scenario_id)
        plan_tables = _run(runner, plan_request(scenario_id))
        request = load_request(
            plan_tables,
            project_id=project_id,
            scenario_id=scenario_id,
            child=parent is not None,
            dry_run=dry_run,
        )
        logger.info("load job: %s", request["metric"])
        written = _run(runner, request)[request["metric"]]
    if not dry_run:
        mark_loaded(scenario_id, request["metric"], started)
    return LoadResult(
        project_id=project_id,
        scenario_id=scenario_id,
        child=parent is not None,
        plan_summary=plan_tables[SUMMARY],
        written=written,
        request=request,
    )


# ------------------------------------------------------------- the load's record


def clear_loaded(scenario_id: str, dsn: str | None = None) -> None:
    """The scenario is no longer marked as loaded (a load starts)."""
    with psycopg.connect(dsn or resolve_dsn()) as conn:
        conn.execute(_CLEAR_LOADED, (package_cache.LOAD_PACKAGE_KIND, scenario_id))


def mark_loaded(
    scenario_id: str, job_name: str, started, dsn: str | None = None
) -> str:
    """Record a succeeded load of the scenario's registered package: a ``job_run``
    and ``scenario_file.job_run_id``, in one transaction. Its id."""
    job_run_id = str(uuid.uuid4())
    with psycopg.connect(dsn or resolve_dsn()) as conn:
        conn.execute(
            _JOB_RUN, (job_run_id, scenario_id, EXECUTION_NAME, job_name, started)
        )
        conn.execute(
            _MARK_LOADED,
            (job_run_id, package_cache.LOAD_PACKAGE_KIND, scenario_id),
        )
    return job_run_id


def loaded_package(scenario_id: str, dsn: str | None = None) -> str | None:
    """The hash of the package the scenario was last loaded with, when that load
    succeeded and the package is still the registered one; else None."""
    with psycopg.connect(dsn or resolve_dsn()) as conn:
        row = conn.execute(
            _LOADED, (package_cache.LOAD_PACKAGE_KIND, scenario_id)
        ).fetchone()
    return None if row is None else row[0]
