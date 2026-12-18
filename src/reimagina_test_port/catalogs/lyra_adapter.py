"""Lyra's side of loading a package: providers, interventions and the way back.

Until Lyra reads remote files and per-job datasets itself, the package travels
in the id: a provider's ``location_id`` is ``<package hash>:<id in the file>``.
The same id always has the same contents, so Lyra may reuse what it computed from it,
and the provider finds the package in the cache by its hash
(``package_cache.resolve``). Postgres never sees the prefix: ``writer_tables`` removes
it before computing ``uuid5(project, type, id)``.

- ``provider_class(element_type)`` / ``PROVIDERS``: one Lyra ``LocationProvider`` per
  catalog, to register in the plugin.
- ``baseline_plan(package)`` and ``child_plan(base, child, project_id)``: the ids to
  ask the providers for and the interventions to apply. A child is its base package
  plus its changes package (``catalogs.apply``), as the changes ``catalogs.changes.diff``
  finds (an edit is a removal plus an addition, until Lyra edits locations).
- ``writer_tables(frames, project_id)``: what the providers returned, as
  ``write_baseline`` and ``write_child`` take it.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import geopandas as gpd
import pandas as pd
from lyra.contracts.resources import IOConfig
from lyra.data.interventions import Intervention
from lyra.sdk import LocationProvider, Origin

from reimagina_test_port.catalogs import package_cache
from reimagina_test_port.catalogs.apply import apply_changes
from reimagina_test_port.catalogs.changes import ChangeSet, diff
from reimagina_test_port.catalogs.contracts import CATALOGS, ORDER
from reimagina_test_port.catalogs.ids import element_uuid
from reimagina_test_port.catalogs.package import CHANGES, FULL
from reimagina_test_port.catalogs.package_cache import CachedPackage

SEPARATOR = ":"
ADDED = "+"
PROVIDER_PREFIX = "reimagina_package_"
# The packages' contents are named by their hash (in the id); the revision only
# changes when the providers' reading changes.
PROVIDER_REVISION = "1"
PROVIDERS_ORIGIN = "reimagina_load_packages"
# Argument of the load metrics that takes each catalog's elements.
INPUT_NAMES = {
    "block": "blocks",
    "lot": "lots",
    "amenity": "amenities",
    "establishment": "establishments",
    "right_of_way": "rights_of_way",
    "junction": "junctions",
    "bus_stop": "bus_stops",
    "station": "stations",
    "neighborhood": "neighborhoods",
    "gate": "gates",
}


def provider_id(element_type: str) -> str:
    return PROVIDER_PREFIX + element_type


def prefixed(content_hash: str, ids) -> list[str]:
    return [f"{content_hash}{SEPARATOR}{i}" for i in ids]


def added_ids(content_hash: str, ids) -> list[str]:
    """Ids of elements a child adds or edits. They carry ``ADDED`` before the hash:
    Lyra requires an added id to be unknown to the provider, and the child's package
    is in the cache (the elements themselves come from the intervention, not from it)."""
    return prefixed(ADDED + content_hash, ids)


def split_id(value: str) -> tuple[str, str]:
    """``(package hash, id in the file)`` of a provider id."""
    content_hash, _, file_id = value.partition(SEPARATOR)
    return content_hash, file_id


def _by_package(ids: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for value in ids:
        content_hash, file_id = split_id(value)
        grouped.setdefault(content_hash, []).append(file_id)
    return grouped


# ------------------------------------------------------------------- providers


class PackageConfig(IOConfig):
    """Where the cached packages are (default: ``package_cache.default_cache_dir``)."""

    cache_dir: str | None = None


class PackageProvider(LocationProvider[PackageConfig]):
    """The elements of one catalog, read from the cached packages."""

    config_model = PackageConfig
    code_revision = PROVIDER_REVISION
    origins = (Origin(id=PROVIDERS_ORIGIN, revision=PROVIDER_REVISION),)
    element_type: ClassVar[str]

    def _cache(self) -> Path | None:
        return Path(self.config.cache_dir) if self.config.cache_dir else None

    def _frame(self, content_hash: str) -> gpd.GeoDataFrame | None:
        frames = self.__dict__.setdefault("_frames", {})
        if content_hash not in frames:
            package = package_cache.resolve(content_hash, self._cache())
            table = package_cache.read_catalog(package, self.element_type)
            frames[content_hash] = (
                None if table is None else table.set_index("location_id", drop=False)
            )
        return frames[content_hash]

    def resolve(self, ids: list[str]) -> gpd.GeoDataFrame:
        parts = []
        for content_hash, file_ids in _by_package(ids).items():
            table = self._frame(content_hash)
            if table is None:
                msg = f"Package {content_hash[:12]} has no {self.element_type}."
                raise LookupError(msg)
            part = table.loc[file_ids].copy()
            part["location_id"] = prefixed(content_hash, part["location_id"])
            parts.append(part.reset_index(drop=True))
        if not parts:
            return gpd.GeoDataFrame(columns=list(self.schema.columns), crs=4326)
        return gpd.GeoDataFrame(
            pd.concat(parts, ignore_index=True), geometry="geometry", crs=4326
        )

    def existing_ids(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for content_hash, file_ids in _by_package(ids).items():
            # Lyra also asks for the ids an intervention adds (another package's):
            # what no cached package has does not exist for this provider.
            package = package_cache.cached(content_hash, self._cache())
            if package is None or self.element_type not in package.catalogs:
                continue
            table = self._frame(content_hash)
            present = set(table.index)  # ty: ignore[possibly-missing-attribute]
            found |= {f"{content_hash}{SEPARATOR}{i}" for i in file_ids if i in present}
        return found


def provider_class(element_type: str) -> type[PackageProvider]:
    """The provider of one catalog: id ``reimagina_package_<type>``."""
    return type(
        f"Package{element_type.title().replace('_', '')}Provider",
        (PackageProvider,),
        {
            "id": provider_id(element_type),
            "element_type": element_type,
            "schema": CATALOGS[element_type].schema(),
        },
    )


PROVIDERS = {element_type: provider_class(element_type) for element_type in ORDER}


def resources() -> dict[str, type[PackageProvider]]:
    """``PluginDefinition(resources=...)``: one resource per catalog."""
    return {f"package_{t}": provider for t, provider in PROVIDERS.items()}


# ----------------------------------------------------------------------- plans


@dataclass
class LoadPlan:
    """What a load asks Lyra for: provider ids per catalog and the interventions."""

    ids: dict[str, list[str]]
    interventions: list[Intervention] = field(default_factory=list)
    changes: ChangeSet | None = None

    @property
    def catalogs(self) -> list[str]:
        """Catalogs the package has, empty ones included: a child that empties one
        (removes all its elements) must still write it."""
        return [t for t in ORDER if t in self.ids]

    def parameters(self) -> dict:
        """The load metrics' parameters the plan fixes."""
        return {"catalogs": self.catalogs}

    def targets_inputs(self) -> dict[str, dict]:
        """``inputs`` of a runner target: every catalog, empty ones included."""
        return {
            INPUT_NAMES[t]: {"provider": provider_id(t), "ids": self.ids.get(t, [])}
            for t in ORDER
        }


def _tables(package: CachedPackage) -> dict[str, gpd.GeoDataFrame]:
    return {
        t: gpd.read_parquet(package.file(t)).rename(columns={"location_id": "id"})
        for t in package.catalogs
    }


def baseline_plan(package: CachedPackage) -> LoadPlan:
    """Every element of the package, no interventions.

    Raises:
        ValueError: the package is a changes one (a child's).
    """
    if package.kind != FULL:
        msg = f"A baseline loads a full package; {package.name!r} is {package.kind!r}."
        raise ValueError(msg)
    return LoadPlan(
        {
            t: prefixed(package.content_hash, table["id"])
            for t, table in _tables(package).items()
        }
    )


def child_plan(base: CachedPackage, child: CachedPackage, project_id: str) -> LoadPlan:
    """The child's city as its base package plus interventions: unchanged elements
    are asked from the base's id space, new and edited ones from the child's.

    Raises:
        ValueError: the base's package is not a full one or the child's is not a
            changes one.
        ChangesError: the changes do not apply to the base.
        ChangeError: the result leaves elements without a parent.
    """
    if base.kind != FULL:
        msg = f"The base's package {base.name!r} is a {base.kind!r} package, not full."
        raise ValueError(msg)
    if child.kind != CHANGES:
        msg = (
            f"The child's package {child.name!r} is a {child.kind!r} package: a child "
            'loads a changes package ("kind": "changes" in its manifest).'
        )
        raise ValueError(msg)
    base_tables = _tables(base)
    child_tables = apply_changes(
        base_tables, _tables(child), project_id, name=child.name
    )
    changes = diff(base_tables, child_tables)
    changes.raise_for_problems()
    plan = LoadPlan({}, changes=changes)
    for element_type, catalog in changes.catalogs.items():
        moved = [*catalog.add["id"], *catalog.update["id"]]
        gone = set(catalog.remove) | set(catalog.update["id"])
        in_child = set(child_tables[element_type]["id"])
        base_ids = (
            base_tables[element_type]["id"] if element_type in base_tables else []
        )
        kept = [i for i in base_ids if i not in gone and i in in_child]
        plan.ids[element_type] = prefixed(base.content_hash, kept) + added_ids(
            child.content_hash, moved
        )
        if not gone and not moved:
            continue
        rows = child_tables[element_type].set_index("id", drop=False).loc[moved]
        new_rows = rows.rename(columns={"id": "location_id"}).copy()
        new_rows["location_id"] = added_ids(child.content_hash, new_rows["location_id"])
        plan.interventions.append(
            Intervention(
                catalog=provider_id(element_type),
                id=f"{child.content_hash[:16]}-{element_type}",
                revision=child.content_hash,
                add=gpd.GeoDataFrame(new_rows.reset_index(drop=True), crs=4326)
                if len(new_rows)
                else None,
                remove=prefixed(base.content_hash, sorted(gone)) if gone else None,
            )
        )
    return plan


# -------------------------------------------------------------------- way back


def _empty_table(element_type: str) -> gpd.GeoDataFrame:
    columns = [
        "id",
        "parent_id",
        "source_record_ref",
        *CATALOGS[element_type].attributes,
    ]
    return gpd.GeoDataFrame(
        {c: pd.Series(dtype=object) for c in columns},
        geometry=gpd.GeoSeries([], crs=4326),
    )


def writer_tables(
    frames: dict[str, gpd.GeoDataFrame],
    project_id: str,
    *,
    cache_dir: Path | None = None,
    keep_empty: tuple[str, ...] | list[str] = (),
) -> dict[str, gpd.GeoDataFrame]:
    """The tables ``write_baseline``/``write_child`` take from what the providers
    returned: ids and parents are the database's (``uuid5(project, type, id)``), the
    package prefix is gone and a missing ``source_record_ref`` is ``<package>:<id>``.
    Catalogs without elements are left out, unless they are in ``keep_empty``."""
    names: dict[str, str] = {}
    out = {}
    for element_type, frame in frames.items():
        if frame is None or not len(frame):
            if element_type in keep_empty:
                out[element_type] = _empty_table(element_type)
            continue
        parts = frame["location_id"].str.partition(SEPARATOR)
        for marked in parts[0].unique():
            content_hash = marked.removeprefix(ADDED)
            if marked not in names:
                package = package_cache.cached(content_hash, cache_dir)
                names[marked] = package.name if package else content_hash[:12]
        file_id = parts[2]
        table = frame.drop(columns="location_id").copy()
        table["id"] = [element_uuid(project_id, element_type, i) for i in file_id]
        parent_type = CATALOGS[element_type].parent_type
        if parent_type is not None:
            table["parent_id"] = [
                None if pd.isna(p) else element_uuid(project_id, parent_type, p)
                for p in table["parent_id"]
            ]
        else:
            table["parent_id"] = None
        parents = table["parent_id"].astype(object)
        table["parent_id"] = parents.where(parents.notna(), None)
        ref = table["source_record_ref"]
        table["source_record_ref"] = ref.where(
            ref.notna(), parts[0].map(names) + SEPARATOR + file_id
        )
        out[element_type] = gpd.GeoDataFrame(
            table, geometry="geometry", crs=frame.crs or 4326
        )
    return out
