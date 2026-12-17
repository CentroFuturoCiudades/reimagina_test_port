"""Keep a template's projects ready: create what is missing and run only what is
not up to date (``catalogs.templates``).

For each project of the template, in order:

1. the project: by its fixed ``id`` when the template gives one (a project with a
   changes package must have the id that package was made for), else by name in
   the organization; created when missing, with the given users' roles;
2. its areas of interest: those it lacks (by name) are added;
3. its street network: when ``road_network_uri`` is not the H5 the template's
   network file gives on this machine (its name hashes projected coordinates, so
   it may differ from the one the template recorded), the file is loaded with
   reimagina_street_network_write (which uploads the H5 when the lake lacks it
   and points the project at it);
4. each scenario, base first: the baseline is the project's; a child is found by
   name under its parent and is created only once its parent is loaded (a baseline
   with forks cannot be loaded again). Its ``scenario_file`` points at the
   template's package, and it is loaded when its last succeeded load is not of
   that package (``load_job.loaded_package``); a child's ``fork_status`` follows
   its load;
5. each scenario's indicators (reimagina_scenario_write), base first, when the
   last succeeded run is older than its load, was made by other indicator code
   (``indicators_revision``) or the network changed.

At the end, if anything was written, the element and indicator tables are
analyzed. A baseline whose package changed but that already has forks is
``blocked``: loading it would need its forks deleted first, which this never does.
Nothing is written in a dry run. Runs take a lock in the database: a second run
at the same time waits for the first (up to ``LOCK_WAIT_SECONDS``), then finds
done what it did.
"""

import hashlib
import logging
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from reimagina_test_port.catalogs import package_cache, package_upload, templates
from reimagina_test_port.catalogs.templates import (
    Template,
    TemplateProject,
    TemplateScenario,
)
from reimagina_test_port.ingestion import load_job
from reimagina_test_port.scenario.source import SCHEMA, resolve_dsn

logger = logging.getLogger(__name__)

OK = "ok"  # nothing to do
CREATE = "create"  # created (would be, in a dry run)
AREAS = "areas"  # areas of interest added
NETWORK = "network"  # road network set
REGISTER = "register"  # its package registered
LOAD = "load"  # loaded
INDICATORS = "indicators"  # indicators computed
BLOCKED = "blocked"  # cannot go on without a person
FAILED = "failed"  # a step failed

INDICATORS_METRIC = "reimagina_scenario_write"
NETWORK_METRIC = "reimagina_street_network_write"
LOCK_NAME = "reimagina_default_projects"
# How long a run waits for another one to finish. A deploy starts two revisions in
# a row: the first one's run dies with it and its lock goes with its connection,
# seconds later; the second one's run must wait for it instead of giving up.
LOCK_WAIT_SECONDS = 15 * 60
_LOCK_POLL_SECONDS = 5
_PACKAGE = Path(__file__).resolve().parents[1]
# What does not change the indicators: loading, packages and these modules.
_NOT_INDICATORS = ("ingestion", "catalogs", "local.py", "snapshot.py")


@dataclass
class Step:
    project: str
    scenario: str | None  # None: the project itself
    actions: list[str] = field(default_factory=list)
    detail: str = ""
    id: str | None = None

    @property
    def status(self) -> str:
        for status in (FAILED, BLOCKED):
            if status in self.actions:
                return status
        return "+".join(self.actions) if self.actions else OK

    def fail(self, what: str, exc: BaseException) -> None:
        logger.exception("%s %s: %s failed", self.project, self.scenario or "", what)
        self.actions.append(FAILED)
        self.detail = f"{what}: {type(exc).__name__}: {exc}"[:300]


@cache
def indicators_revision() -> str:
    """A hash of the code the indicators run (this package without its loading
    modules): indicators computed by other code are computed again."""
    digest = hashlib.sha256()
    for path in sorted(_PACKAGE.rglob("*")):
        relative = path.relative_to(_PACKAGE)
        if (
            not path.is_file()
            or relative.parts[0] in _NOT_INDICATORS
            or "__pycache__" in relative.parts
            or path.suffix == ".pyc"
        ):
            continue
        digest.update(str(relative).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _t(name: str) -> sql.Identifier:
    return sql.Identifier(SCHEMA, name)


_PROJECT_BY_ID = sql.SQL(
    "SELECT id::text, name, organization_id::text, deleted_at IS NOT NULL "
    "FROM {} WHERE id = %s::uuid"
).format(_t("projects"))
_PROJECT_BY_NAME = sql.SQL(
    "SELECT id::text FROM {} WHERE organization_id = %s::uuid AND name = %s "
    "AND deleted_at IS NULL ORDER BY created_at LIMIT 1"
).format(_t("projects"))
_NEW_PROJECT = sql.SQL(
    "INSERT INTO {} (id, organization_id, name, short_name, description) "
    "VALUES (COALESCE(%s::uuid, uuid_generate_v4()), %s::uuid, %s, %s, %s) "
    "RETURNING id::text"
).format(_t("projects"))
_ROAD_NETWORK = sql.SQL(
    "SELECT NULLIF(road_network_uri, '') FROM {} WHERE id = %s::uuid"
).format(_t("projects"))
_USER = sql.SQL("SELECT id FROM {} WHERE email = %s AND deleted_at IS NULL").format(
    _t("users")
)
_ROLE = sql.SQL(
    "INSERT INTO {roles} (user_id, project_id, name) "
    "VALUES (%s, %s::uuid, %s::{role_type}) ON CONFLICT (user_id, project_id) "
    "DO UPDATE SET name = EXCLUDED.name, deleted_at = NULL, updated_at = now()"
).format(roles=_t("roles"), role_type=_t("user_role"))
_AREA_NAMES = sql.SQL(
    "SELECT name FROM {} WHERE project_id = %s::uuid AND deleted_at IS NULL"
).format(_t("area_of_interest"))
_NEW_AREA = sql.SQL(
    'INSERT INTO {} (project_id, name, type, "order", geometry) '
    "VALUES (%s::uuid, %s, %s::{}, %s, ST_SetSRID(ST_GeomFromWKB(%s), 4326))"
).format(_t("area_of_interest"), _t("area_type"))
_BASELINE = sql.SQL(
    "SELECT id::text FROM {} WHERE project_id = %s::uuid "
    "AND parent_scenario_id IS NULL AND deleted_at IS NULL"
).format(_t("scenarios"))
_CHILD = sql.SQL(
    "SELECT id::text FROM {} WHERE project_id = %s::uuid "
    "AND parent_scenario_id = %s::uuid AND name = %s AND deleted_at IS NULL "
    "ORDER BY created_at LIMIT 1"
).format(_t("scenarios"))
_FORKS = sql.SQL(
    "SELECT count(*) FROM {} WHERE parent_scenario_id = %s::uuid AND deleted_at IS NULL"
).format(_t("scenarios"))
_NEW_SCENARIO = sql.SQL(
    "INSERT INTO {} (project_id, name, parent_scenario_id, fork_status) "
    "VALUES (%s::uuid, %s, %s::uuid, %s) RETURNING id::text"
).format(_t("scenarios"))
_FORK_STATUS = sql.SQL("UPDATE {} SET fork_status = %s::{} WHERE id = %s::uuid").format(
    _t("scenarios"), _t("fork_status")
)
# The last succeeded indicators run of this code, after the scenario's last load.
_INDICATORS_CURRENT = sql.SQL(
    "SELECT EXISTS (SELECT 1 FROM {job_run} i WHERE i.scenario_id = %(s)s::uuid "
    "AND i.job_name = %(job)s AND i.execution_name = %(exe)s "
    "AND i.status::text = 'succeeded' AND i.deleted_at IS NULL "
    "AND i.start_time >= COALESCE((SELECT l.end_time FROM {scenario_file} f "
    "JOIN {job_run} l ON l.id = f.job_run_id WHERE f.scenario_id = %(s)s::uuid "
    "AND f.kind = %(kind)s), '-infinity'))"
).format(job_run=_t("job_run"), scenario_file=_t("scenario_file"))
_NEW_JOB_RUN = sql.SQL(
    "INSERT INTO {} (id, scenario_id, execution_name, job_name, status, start_time) "
    "VALUES (%s::uuid, %s::uuid, %s, %s, 'running', now())"
).format(_t("job_run"))
# The status is a literal in the SQL: in the API's schema it is an ENUM.
_JOB_RUN_DONE = {
    status: sql.SQL(
        f"UPDATE {{}} SET status = '{status}', end_time = now() WHERE id = %s::uuid"
    ).format(_t("job_run"))
    for status in ("succeeded", "failed")
}
_STATISTICS_TABLES = (
    "elements",
    "element_state",
    "element_state_attribute_value",
    "element_state_indicator_value",
)


def _value(conn: psycopg.Connection, query: sql.SQL | sql.Composed, params) -> Any:
    """The first column of the query's single row (an INSERT ... RETURNING, a
    count)."""
    row = conn.execute(query, params).fetchone()
    if row is None:
        msg = "The statement returned no row."
        raise RuntimeError(msg)
    return row[0]


def _short_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _local_runner(store: Path):
    from lyra.runtime.local import LocalRunner

    from reimagina_test_port.plugin import create_plugin

    return LocalRunner.from_definitions(
        {"reimagina-test-port": create_plugin()},
        result_store_path=store / "results.sqlite3",
    )


def run_indicators(scenario_id: str, job_run_id: str) -> None:
    """reimagina_scenario_write for the scenario, here with Lyra's local runner."""
    with tempfile.TemporaryDirectory() as store:
        _local_runner(Path(store)).run(
            INDICATORS_METRIC,
            parameters={"scenario_id": scenario_id, "job_run_id": job_run_id},
        )


def set_network(project_id: str, city: str, network_file: Path) -> str:
    """reimagina_street_network_write with a network file, here: the H5's URI."""
    with tempfile.TemporaryDirectory() as store:
        tables = (
            _local_runner(Path(store))
            .run(
                NETWORK_METRIC,
                parameters={
                    "city": city,
                    "project_id": project_id,
                    "network_uri": str(network_file),
                },
            )
            .tables
        )
    return str(tables[NETWORK_METRIC]["road_network_uri"].iloc[0])


@dataclass
class _Run:
    template: Template
    organization_id: str
    users: Mapping[str, str]
    apply: bool
    load: Callable[[str], object]
    indicators: Callable[[str, str], object]
    network: Callable[[str, str, Path], str]
    h5_uri: Callable[[str, Path], str]
    dsn: str
    options: Mapping[str, Any] | None
    wrote: bool = False


def ensure(
    template: Template,
    *,
    organization_id: str,
    users: Mapping[str, str] | None = None,
    apply: bool = False,
    load: Callable[[str], object] | None = None,
    indicators: Callable[[str, str], object] | None = None,
    network: Callable[[str, str, Path], str] | None = None,
    h5_uri: Callable[[str, Path], str] | None = None,
    dsn: str | None = None,
    storage_options: Mapping[str, Any] | None = None,
    lock_wait: float = LOCK_WAIT_SECONDS,
) -> list[Step]:
    """Bring the template's projects up to date; what was (or, in a dry run, would
    be) done, one step per project and per scenario.

    ``users`` maps an email to its role on each project (admin, editor or viewer);
    every user must exist. ``load``, ``indicators`` and ``network`` run the jobs
    (default: with Lyra here), ``h5_uri`` gives where a network file's H5 goes
    from this machine; ``storage_options`` reads the template's files. A run
    waits up to ``lock_wait`` seconds for another one to finish.
    """
    run = _Run(
        template=template,
        organization_id=organization_id,
        users=users or {},
        apply=apply,
        load=load
        or (lambda scenario_id: load_job.load_scenario(scenario_id, dry_run=False)),
        indicators=indicators or run_indicators,
        network=network or set_network,
        h5_uri=h5_uri or templates.network_h5_uri,
        dsn=dsn or resolve_dsn(),
        options=storage_options,
    )
    with psycopg.connect(run.dsn, autocommit=True) as lock:
        if apply and not _acquire(lock, lock_wait):
            return [
                Step(
                    "*",
                    None,
                    [BLOCKED],
                    f"another run held the lock for {lock_wait:.0f} s",
                )
            ]
        try:
            steps: list[Step] = []
            for project in template.projects:
                steps.extend(_ensure_project(run, project))
            if run.wrote:
                _analyze(run.dsn)
            return steps
        finally:
            if apply:
                lock.execute(
                    sql.SQL("SELECT pg_advisory_unlock(hashtext(%s))"), (LOCK_NAME,)
                )


def _acquire(conn: psycopg.Connection, wait: float) -> bool:
    """Take the runs' lock, waiting up to ``wait`` seconds for another run."""
    deadline = time.monotonic() + wait
    query = sql.SQL("SELECT pg_try_advisory_lock(hashtext(%s))")
    waited = False
    while not _value(conn, query, (LOCK_NAME,)):
        if time.monotonic() >= deadline:
            return False
        if not waited:
            logger.info("another run holds the lock: waiting up to %.0f s", wait)
            waited = True
        time.sleep(_LOCK_POLL_SECONDS)
    return True


def _analyze(dsn: str) -> None:
    """ANALYZE what the API reads, after the writes (the writers' own ANALYZE skips
    a table it cannot lock in 5 s)."""
    with psycopg.connect(dsn, autocommit=True) as conn:
        for name in _STATISTICS_TABLES:
            conn.execute(sql.SQL("ANALYZE {}").format(_t(name)))
    logger.info("analyzed %s", ", ".join(_STATISTICS_TABLES))


def _ensure_project(run: _Run, project: TemplateProject) -> list[Step]:
    step = Step(project.name, None)
    steps = [step]
    with psycopg.connect(run.dsn) as conn:
        project_id = None
        if project.id:
            row = conn.execute(_PROJECT_BY_ID, (project.id,)).fetchone()
            if row is not None:
                _, name, organization, deleted = row
                if deleted:
                    step.actions.append(BLOCKED)
                    step.detail = (
                        f"project {project.id} is deleted; its id is fixed by the "
                        "template's changes package"
                    )
                    return steps
                project_id = row[0]
                if name != project.name or organization != run.organization_id:
                    step.detail = f"exists as {name!r} (organization {organization})"
        else:
            row = conn.execute(
                _PROJECT_BY_NAME, (run.organization_id, project.name)
            ).fetchone()
            project_id = row[0] if row else None
        if project_id is None:
            step.actions.append(CREATE)
            if not run.apply:
                if project.areas:
                    step.actions.append(AREAS)
                if project.network:
                    step.actions.append(NETWORK)
                steps.extend(
                    Step(project.name, s.key, [CREATE, REGISTER, LOAD, INDICATORS])
                    for s in project.scenarios
                )
                return steps
            project_id = _value(
                conn,
                _NEW_PROJECT,
                (
                    project.id,
                    run.organization_id,
                    project.name,
                    _short_name(project.name),
                    project.description,
                ),
            )
            run.wrote = True
        step.id = project_id
        if run.apply:
            for email, role in run.users.items():
                user = conn.execute(_USER, (email,)).fetchone()
                if user is None:
                    msg = f"No user with email {email}."
                    raise ValueError(msg)
                conn.execute(_ROLE, (user[0], project_id, role))

    try:
        _ensure_areas(run, project, project_id, step)
    except Exception as exc:  # noqa: BLE001 - reported in the step; the rest goes on
        step.fail("areas", exc)
    try:
        network_changed = _ensure_network(run, project, project_id, step)
    except Exception as exc:  # noqa: BLE001 - logged by Step.fail; the rest goes on
        step.fail("network", exc)
        return steps

    ids: dict[str, str | None] = {}
    loaded: dict[str, bool] = {}
    scenario_steps = []
    for scenario in project.scenarios:
        scenario_steps.append(
            _ensure_scenario(run, project, project_id, scenario, ids, loaded)
        )
    steps.extend(scenario_steps)
    for scenario, s in zip(project.scenarios, scenario_steps, strict=True):
        if loaded.get(scenario.key) and s.status not in (FAILED, BLOCKED):
            _ensure_indicators(run, s, network_changed)
    return steps


def _ensure_areas(
    run: _Run, project: TemplateProject, project_id: str, step: Step
) -> None:
    if not project.areas:
        return
    import geopandas as gpd
    import shapely

    with psycopg.connect(run.dsn) as conn:
        present = {r[0] for r in conn.execute(_AREA_NAMES, (project_id,)).fetchall()}
        missing = [
            (order, run.template.areas[key])
            for order, key in enumerate(project.areas, start=1)
            if run.template.areas[key].name not in present
        ]
        if not missing:
            return
        step.actions.append(AREAS)
        step.detail = ", ".join(area.name for _, area in missing)
        if not run.apply:
            return
        with tempfile.TemporaryDirectory() as tmp:
            for order, area in missing:
                local = templates.fetch_file(
                    run.template, area.path, area.sha256, Path(tmp), run.options
                )
                polygons = gpd.read_file(local).to_crs(4326)
                geometry = shapely.union_all(polygons.geometry.to_numpy())
                conn.execute(
                    _NEW_AREA,
                    (project_id, area.name, area.type, order, shapely.to_wkb(geometry)),
                )
        run.wrote = True


def _ensure_network(
    run: _Run, project: TemplateProject, project_id: str, step: Step
) -> bool:
    """Whether the project's road network changed (or would)."""
    if not project.network:
        return False
    network = run.template.networks[project.network]
    with psycopg.connect(run.dsn) as conn:
        row = conn.execute(_ROAD_NETWORK, (project_id,)).fetchone()
    current = row[0] if row else None
    with tempfile.TemporaryDirectory() as tmp:
        local = templates.fetch_file(
            run.template, network.path, network.sha256, Path(tmp), run.options
        )
        # The H5's name hashes the projected coordinates, whose last digits depend
        # on the machine (PROJ, CPU): the template's road_network_uri is where it
        # went when published, this machine's may differ. Compare with this one's.
        expected = run.h5_uri(network.city, local)
        if current == expected:
            return False
        step.actions.append(NETWORK)
        if not run.apply:
            return True
        written = run.network(project_id, network.city, local)
    run.wrote = True
    if written != expected:
        msg = f"the network was written to {written}, not {expected}"
        raise RuntimeError(msg)
    return True


def _ensure_scenario(
    run: _Run,
    project: TemplateProject,
    project_id: str,
    scenario: TemplateScenario,
    ids: dict[str, str | None],
    loaded: dict[str, bool],
) -> Step:
    step = Step(project.name, scenario.key)
    package = run.template.packages[scenario.package]
    uri = run.template.package_uri(package.key)
    parent_id = ids.get(scenario.parent) if scenario.parent else None
    if scenario.parent and not loaded.get(scenario.parent):
        ids[scenario.key], loaded[scenario.key] = None, False
        step.actions.append(BLOCKED)
        step.detail = f"its parent {scenario.parent!r} is not loaded"
        return step

    with psycopg.connect(run.dsn) as conn:
        if scenario.parent:
            row = conn.execute(
                _CHILD, (project_id, parent_id, scenario.name)
            ).fetchone()
        else:
            row = conn.execute(_BASELINE, (project_id,)).fetchone()
        scenario_id = row[0] if row else None
        if scenario_id is None:
            step.actions.append(CREATE)
            if run.apply:
                scenario_id = _value(
                    conn,
                    _NEW_SCENARIO,
                    (
                        project_id,
                        scenario.name,
                        parent_id,
                        "generating" if scenario.parent else None,
                    ),
                )
                run.wrote = True
        forks = _value(conn, _FORKS, (scenario_id,)) if scenario_id else 0
    step.id = scenario_id
    ids[scenario.key] = scenario_id

    registered = package_cache.scenario_package(scenario_id) if scenario_id else None
    done = load_job.loaded_package(scenario_id) if scenario_id else None
    # Loaded with the same contents is loaded, wherever its registered copy is (a
    # new template version keeps the packages that did not change).
    if done is not None and done == package.content_hash:
        loaded[scenario.key] = True
        return step
    loaded[scenario.key] = False
    if forks:
        step.actions.append(BLOCKED)
        step.detail = (
            f"not loaded with {package.key} ({(package.content_hash or '')[:12]}) "
            f"and it has {forks} fork(s): delete them to load it again"
        )
        return step
    if registered is None or registered[0].rstrip("/") != uri:
        step.actions.append(REGISTER)
    step.actions.append(LOAD)
    if not run.apply or scenario_id is None:
        loaded[scenario.key] = True  # would be: its children are planned too
        return step
    if REGISTER in step.actions:
        with psycopg.connect(run.dsn) as conn, conn.cursor() as cur:
            package_upload.register(cur, project_id, scenario_id, uri, package.kind)
    run.wrote = True
    try:
        run.load(scenario_id)
    except Exception as exc:  # noqa: BLE001 - logged by Step.fail; the rest goes on
        step.fail("load", exc)
        _set_fork_status(run, scenario, scenario_id, "failed")
        return step
    if load_job.loaded_package(scenario_id) != package.content_hash:
        step.actions.append(FAILED)
        step.detail = "the load ended but the scenario is not marked as loaded"
        return step
    _set_fork_status(run, scenario, scenario_id, "ready")
    loaded[scenario.key] = True
    return step


def _ensure_indicators(run: _Run, step: Step, network_changed: bool) -> None:
    execution = f"test_port:{indicators_revision()}"
    if step.id is not None and not network_changed and LOAD not in step.actions:
        with psycopg.connect(run.dsn) as conn:
            current = _value(
                conn,
                _INDICATORS_CURRENT,
                {
                    "s": step.id,
                    "job": INDICATORS_METRIC,
                    "exe": execution,
                    "kind": package_cache.LOAD_PACKAGE_KIND,
                },
            )
        if current:
            return
    step.actions.append(INDICATORS)
    if not run.apply or step.id is None:
        return
    job_run_id = str(uuid.uuid4())
    with psycopg.connect(run.dsn) as conn:
        conn.execute(_NEW_JOB_RUN, (job_run_id, step.id, execution, INDICATORS_METRIC))
    run.wrote = True
    try:
        run.indicators(step.id, job_run_id)
    except Exception as exc:  # noqa: BLE001 - logged by Step.fail; the rest goes on
        step.fail("indicators", exc)
        status = "failed"
    else:
        status = "succeeded"
    with psycopg.connect(run.dsn) as conn:
        conn.execute(_JOB_RUN_DONE[status], (job_run_id,))


def _set_fork_status(
    run: _Run, scenario: TemplateScenario, scenario_id: str, status: str
) -> None:
    if scenario.parent:
        with psycopg.connect(run.dsn) as conn:
            conn.execute(_FORK_STATUS, (status, scenario_id))


def summary(steps: list[Step]) -> str:
    """The steps as a table, one line each."""
    width = max(len(s.project) for s in steps)
    lines = []
    for s in steps:
        name = s.project if s.scenario is None else f"  {s.scenario}"
        lines.append(
            f"{name:<{width + 2}}  {s.status:<34} {s.id or '':<36}  {s.detail}".rstrip()
        )
    return "\n".join(lines)
