"""A local, validated copy of each load package, named by its content hash.

``materialize(source)`` reads a package (a folder, a zip or an ``az://`` folder),
validates it with ``catalogs.package`` and keeps it in ``<cache>/<hash>/`` as
parquet files already in the shape of the Lyra providers (``location_id``, the
identity columns, the attributes, EPSG:4326 geometry) plus ``meta.json``. The hash
is the package's content hash, so a folder in the cache is never stale: the same
hash is always the same contents and it is not read or downloaded again.

Until Lyra reads remote files itself, the adapter's providers read from here.
"""

import contextlib
import fcntl
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import psycopg
from psycopg import sql

from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.catalogs.package import FULL, Package, read_package
from reimagina_test_port.scenario.source import SCHEMA, resolve_dsn

logger = logging.getLogger(__name__)

CACHE_ENV_VAR = "REIMAGINA_PACKAGE_CACHE"
# Where ``az://`` packages are read from. Not the data lake's account: the uploads
# live in their own (``az://<container>/<path>``). Without any of these the lake's
# account and credential are used.
ACCOUNT_ENV_VAR = "REIMAGINA_PACKAGE_ACCOUNT"
SAS_ENV_VAR = "REIMAGINA_PACKAGE_SAS_TOKEN"
CONNECTION_STRING_ENV_VAR = "REIMAGINA_PACKAGE_CONNECTION_STRING"
LOAD_PACKAGE_KIND = "load_package"
# Cached packages beyond this size are removed, least recently used first.
DEFAULT_MAX_BYTES = 8 * 1024**3


class PackageHashError(ValueError):
    """The package read is not the one that was registered."""


class PackageNotFoundError(LookupError):
    """No package with that hash is in the cache or registered in scenario_file."""


@dataclass(frozen=True)
class CachedPackage:
    content_hash: str
    name: str
    path: Path
    catalogs: tuple[str, ...]  # element types the package has
    kind: str = FULL  # FULL (a baseline's) or CHANGES (a child's, with ``op``)

    def file(self, element_type: str) -> Path:
        return self.path / CATALOGS[element_type].filename


def default_cache_dir() -> Path:
    return Path(
        os.environ.get(CACHE_ENV_VAR)
        or Path(tempfile.gettempdir()) / "reimagina_packages"
    )


def _meta(path: Path) -> CachedPackage | None:
    try:
        data = json.loads((path / "meta.json").read_text())
    except (FileNotFoundError, ValueError):
        return None
    return CachedPackage(
        data["content_hash"],
        data["name"],
        path,
        tuple(data["catalogs"]),
        data.get("kind", FULL),
    )


def cached(content_hash: str, cache_dir: Path | None = None) -> CachedPackage | None:
    """The package in the cache with that hash, or None."""
    path = (cache_dir or default_cache_dir()) / content_hash
    package = _meta(path)
    if package is not None:
        os.utime(path / "meta.json")  # recently used
    return package


@contextlib.contextmanager
def _locked(cache_dir: Path, content_hash: str) -> Iterator[None]:
    """One process at a time per hash: two jobs never fetch the same package."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / f".{content_hash}.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def storage_options(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """``adlfs`` options to read the packages' storage account.

    In order: a connection string (Azurite or a key, for local runs), the package
    account with a SAS token (``?`` optional), the package account with the managed
    identity / ``az login`` (``DefaultAzureCredential``), or, with none set, the data
    lake's account and credential.
    """
    env = os.environ if env is None else env
    if connection_string := env.get(CONNECTION_STRING_ENV_VAR):
        return {"connection_string": connection_string}
    account = env.get(ACCOUNT_ENV_VAR)
    if not account:
        from reimagina_test_port.common import lake

        return lake.storage_options()
    if sas_token := env.get(SAS_ENV_VAR):
        return {"account_name": account, "sas_token": sas_token.lstrip("?")}
    from azure.identity import DefaultAzureCredential

    return {"account_name": account, "credential": DefaultAzureCredential()}


def _fetch_azure(uri: str, directory: Path) -> Path:
    import fsspec

    fsspec.filesystem("az", **storage_options()).get(
        uri.rstrip("/") + "/", str(directory), recursive=True
    )
    return directory


def _store(package: Package, destination: Path) -> None:
    destination.mkdir(parents=True)
    for element_type, table in package.tables.items():
        frame = table.rename(columns={"id": "location_id"})
        frame.to_parquet(destination / CATALOGS[element_type].filename)
    (destination / "meta.json").write_text(
        json.dumps(
            {
                "content_hash": package.content_hash,
                "name": package.name,
                "catalogs": list(package.tables),
                "kind": package.kind,
                "report": package.report.as_dict(),
            },
            default=str,
        )
    )


def materialize(
    source: str | Path,
    content_hash: str | None = None,
    *,
    cache_dir: Path | None = None,
    upgrade_legacy: bool = False,
    repair_geometries: bool = False,
    fetch: Callable[[str, Path], Path] | None = None,
) -> CachedPackage:
    """The package at ``source`` (a folder or zip path, or an ``az://`` folder) in the
    cache. With ``content_hash`` it is the package that must be there: a cached copy
    is returned without reading ``source``, and a package with another hash is
    refused and nothing is kept.

    Raises:
        PackageHashError: the contents do not have ``content_hash``.
        PackageError: the package is invalid (its report has the errors).
    """
    cache_dir = cache_dir or default_cache_dir()
    if content_hash and (found := cached(content_hash, cache_dir)):
        return found
    with tempfile.TemporaryDirectory(prefix="package_download_") as tmp:
        text = str(source)
        if text.startswith("az://"):
            local = (fetch or _fetch_azure)(text, Path(tmp))
        else:
            local = Path(text)
        package = read_package(
            local, upgrade_legacy=upgrade_legacy, repair_geometries=repair_geometries
        )
        package.report.raise_for_errors()
        if content_hash and package.content_hash != content_hash:
            msg = (
                f"The package at {text} has hash {package.content_hash[:12]}, "
                f"not {content_hash[:12]}."
            )
            raise PackageHashError(msg)
        with _locked(cache_dir, package.content_hash):
            if found := cached(package.content_hash, cache_dir):
                return found
            staging = cache_dir / f".{package.content_hash}.{os.getpid()}.part"
            shutil.rmtree(staging, ignore_errors=True)
            try:
                _store(package, staging)
                staging.replace(cache_dir / package.content_hash)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    prune(cache_dir, keep=package.content_hash)
    return cached(package.content_hash, cache_dir)  # ty: ignore[invalid-return-type]


def prune(
    cache_dir: Path | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    keep: str | None = None,
) -> list[str]:
    """Remove the least recently used packages while the cache is over ``max_bytes``
    (``keep`` is never removed). Returns the hashes removed."""
    cache_dir = cache_dir or default_cache_dir()
    if not cache_dir.exists():
        return []
    entries = []
    for path in cache_dir.iterdir():
        if path.is_dir() and not path.name.startswith(".") and path.name != keep:
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            used = (
                (path / "meta.json").stat().st_mtime
                if (path / "meta.json").exists()
                else 0
            )
            entries.append((used, size, path))
    total = sum(size for _, size, _ in entries)
    if keep and (cache_dir / keep).exists():
        total += sum(
            f.stat().st_size for f in (cache_dir / keep).rglob("*") if f.is_file()
        )
    removed = []
    for _, size, path in sorted(entries):
        if total <= max_bytes:
            break
        with _locked(cache_dir, path.name):
            shutil.rmtree(path, ignore_errors=True)
        total -= size
        removed.append(path.name)
    return removed


# ----------------------------------------------------------------- scenario_file

_URI_BY_HASH = sql.SQL(
    "SELECT uri FROM {scenario_file} WHERE kind = %s AND content_hash = %s LIMIT 1"
).format(scenario_file=sql.Identifier(SCHEMA, "scenario_file"))

_URI_OF_SCENARIO = sql.SQL(
    "SELECT uri, content_hash FROM {scenario_file} WHERE kind = %s "
    "AND scenario_id = %s::uuid"
).format(scenario_file=sql.Identifier(SCHEMA, "scenario_file"))


def registered_uri(content_hash: str) -> str | None:
    """The URI registered in scenario_file for a package hash, or None."""
    with psycopg.connect(resolve_dsn()) as conn:
        row = conn.execute(_URI_BY_HASH, (LOAD_PACKAGE_KIND, content_hash)).fetchone()
    return None if row is None else row[0]


def scenario_package(scenario_id: str) -> tuple[str, str | None] | None:
    """``(uri, content_hash)`` of the scenario's own load package, or None."""
    with psycopg.connect(resolve_dsn()) as conn:
        row = conn.execute(
            _URI_OF_SCENARIO, (LOAD_PACKAGE_KIND, scenario_id)
        ).fetchone()
    return None if row is None else (row[0], row[1])


_RECORD_HASH = sql.SQL(
    "UPDATE {scenario_file} SET content_hash = %s, updated_at = now() "
    "WHERE kind = %s AND scenario_id = %s::uuid AND content_hash IS NULL"
).format(scenario_file=sql.Identifier(SCHEMA, "scenario_file"))


def package_of(scenario_id: str, cache_dir: Path | None = None) -> CachedPackage | None:
    """The scenario's own load package, in the cache; None when it has none. A
    package registered without a hash (the API does not read the files) gets its
    hash recorded in scenario_file, so any worker can find it by hash."""
    registered = scenario_package(scenario_id)
    if registered is None:
        return None
    uri, content_hash = registered
    package = materialize(uri, content_hash, cache_dir=cache_dir)
    if content_hash is None:
        with psycopg.connect(resolve_dsn()) as conn:
            conn.execute(
                _RECORD_HASH,
                (package.content_hash, LOAD_PACKAGE_KIND, scenario_id),
            )
    return package


def resolve(content_hash: str, cache_dir: Path | None = None) -> CachedPackage:
    """The package with that hash: from the cache, else fetched from where
    scenario_file registers it.

    Raises:
        PackageNotFoundError: it is in neither.
    """
    if found := cached(content_hash, cache_dir):
        return found
    uri = registered_uri(content_hash)
    if uri is None:
        msg = f"No load package with hash {content_hash[:12]} is cached or registered."
        raise PackageNotFoundError(msg)
    return materialize(uri, content_hash, cache_dir=cache_dir)


def read_catalog(package: CachedPackage, element_type: str) -> gpd.GeoDataFrame | None:
    """The cached table of one catalog (``location_id`` ids), None when absent."""
    if element_type not in package.catalogs:
        return None
    return gpd.read_parquet(package.file(element_type))
