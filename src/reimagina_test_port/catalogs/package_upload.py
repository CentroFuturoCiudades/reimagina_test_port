"""Upload a load package folder to the uploads' storage account and register it.

What the API's upload does, by hand, until it can upload to Azure itself:
the package goes to
``az://<container>/load-packages/<project>/scenarios/<scenario>/uploads/<package>/``
and the scenario's ``scenario_file`` row (``kind = load_package``) points at it, with
no hash, as the API's confirmation leaves it: the load job reads the files and
records the hash. ``ingestion.load_job.load_scenario`` (or an API's load) then
loads the scenario.

The package is validated here first, so a bad one never reaches the storage. Only
the package's files go up: its catalog files and its ``manifest.json``, written
from the folder's name when the folder has none (the package's name is the
manifest's, and the remote folder is named after the package id).
"""

import json
import logging
import os
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from reimagina_test_port.catalogs import package_cache
from reimagina_test_port.catalogs.package import (
    CHANGES,
    FULL,
    MANIFEST,
    Package,
    build_manifest,
    read_package,
)
from reimagina_test_port.scenario.source import SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_CONTAINER = "projects"


class UploadError(RuntimeError):
    """The package cannot go to that place."""


@dataclass(frozen=True)
class Upload:
    uri: str  # az://<container>/.../uploads/<package_id>
    package: Package
    files: tuple[str, ...]  # names uploaded (or to upload), manifest included


def upload_uri(
    project_id: str,
    scenario_id: str,
    package_id: str,
    container: str = DEFAULT_CONTAINER,
) -> str:
    """Where a scenario's package goes; the ids must be UUIDs."""
    for name, value in (
        ("project", project_id),
        ("scenario", scenario_id),
        ("package", package_id),
    ):
        try:
            uuid.UUID(str(value))
        except ValueError:
            msg = f"The {name} id must be a UUID, not {value!r}."
            raise UploadError(msg) from None
    return (
        f"az://{container}/load-packages/{project_id}/scenarios/{scenario_id}"
        f"/uploads/{package_id}"
    )


def storage_options(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """``package_cache.storage_options``, without its fallback to the data lake:
    an upload names its account (or a connection string, for Azurite)."""
    env = os.environ if env is None else env
    if not (
        env.get(package_cache.CONNECTION_STRING_ENV_VAR)
        or env.get(package_cache.ACCOUNT_ENV_VAR)
    ):
        msg = (
            f"Set {package_cache.ACCOUNT_ENV_VAR} (the uploads' storage account) or "
            f"{package_cache.CONNECTION_STRING_ENV_VAR}: packages never go to the "
            "data lake."
        )
        raise UploadError(msg)
    return package_cache.storage_options(env)


def prepare(folder: Path, uri: str, **read_options: Any) -> Upload:
    """Validate the package in ``folder``; raises ``PackageError`` when invalid."""
    if not folder.is_dir():
        msg = f"{folder} is not a folder (zip packages: extract them first)."
        raise UploadError(msg)
    package = read_package(folder, **read_options)
    package.report.raise_for_errors()
    return Upload(uri, package, (MANIFEST, *sorted(package.files)))


def upload(prepared: Upload, folder: Path, options: Mapping[str, Any]) -> None:
    """Copy the package's files to ``prepared.uri``; it must not exist yet."""
    import fsspec

    fs = fsspec.filesystem("az", **options)
    remote = prepared.uri.removeprefix("az://")
    container = remote.split("/", 1)[0]
    if not fs.exists(container):
        msg = f"The container {container!r} does not exist in that account."
        raise UploadError(msg)
    if fs.exists(remote) and fs.ls(remote, detail=False):
        msg = f"{prepared.uri} already has files: use a new package id."
        raise UploadError(msg)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = folder / MANIFEST
        if not manifest.exists():
            manifest = Path(tmp) / MANIFEST
            manifest.write_text(
                json.dumps(build_manifest(folder, prepared.package.name), indent=2)
            )
        for name in prepared.files:
            source = manifest if name == MANIFEST else folder / name
            fs.put_file(str(source), f"{remote}/{name}")
            logger.info("uploaded %s", name)
    uploaded = sorted(p.rsplit("/", 1)[-1] for p in fs.ls(remote, detail=False))
    if uploaded != sorted(prepared.files):
        msg = f"{prepared.uri} has {uploaded}, expected {sorted(prepared.files)}."
        raise UploadError(msg)


_SCENARIO = sql.SQL(
    "SELECT project_id::text, parent_scenario_id IS NOT NULL FROM {scenarios} "
    "WHERE id = %s"
).format(scenarios=sql.Identifier(SCHEMA, "scenarios"))
# As the API's scenario_files.repository.upsert: a new package has no hash yet.
_REGISTER = sql.SQL(
    """
    INSERT INTO {table} (scenario_id, kind, uri, content_hash)
    VALUES (%(scenario)s, %(kind)s, %(uri)s, NULL)
    ON CONFLICT (scenario_id, kind)
    DO UPDATE SET uri = EXCLUDED.uri, content_hash = NULL, updated_at = now()
    """
).format(table=sql.Identifier(SCHEMA, "scenario_file"))


def register_sql(scenario_id: str, uri: str) -> str:
    """The statement ``register`` runs, for running it by hand."""
    literal = uri.replace("'", "''")
    return (
        f"INSERT INTO {SCHEMA}.scenario_file (scenario_id, kind, uri, content_hash)\n"
        f"VALUES ('{scenario_id}', '{package_cache.LOAD_PACKAGE_KIND}', "
        f"'{literal}', NULL)\n"
        "ON CONFLICT (scenario_id, kind)\n"
        "DO UPDATE SET uri = EXCLUDED.uri, content_hash = NULL, updated_at = now();"
    )


def check_scenario(
    cur: psycopg.Cursor,
    project_id: str,
    scenario_id: str,
    package_kind: str | None = None,
) -> None:
    """The scenario exists, is the project's and, with ``package_kind``, takes that
    kind of package: a baseline a full one, a child a changes one.

    Raises:
        UploadError: it does not.
    """
    cur.execute(_SCENARIO, (scenario_id,))
    row = cur.fetchone()
    if row is None:
        msg = f"Scenario {scenario_id} does not exist: create it in the API first."
        raise UploadError(msg)
    if row[0] != str(project_id):
        msg = f"Scenario {scenario_id} is in project {row[0]}, not {project_id}."
        raise UploadError(msg)
    wanted = CHANGES if row[1] else FULL
    if package_kind is not None and package_kind != wanted:
        what = "a child" if row[1] else "a baseline"
        msg = (
            f"Scenario {scenario_id} is {what}: it loads a {wanted!r} package, "
            f"not a {package_kind!r} one."
        )
        raise UploadError(msg)


def register(
    cur: psycopg.Cursor,
    project_id: str,
    scenario_id: str,
    uri: str,
    package_kind: str | None = None,
) -> None:
    """Point the scenario's load package at ``uri``; the scenario must be the
    project's (and take ``package_kind``, when given)."""
    check_scenario(cur, project_id, scenario_id, package_kind)
    cur.execute(
        _REGISTER,
        {"scenario": scenario_id, "kind": package_cache.LOAD_PACKAGE_KIND, "uri": uri},
    )
