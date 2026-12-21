"""Apply a child's changes package to its base's package: the city the child must be.

A changes package names elements by their database ids. Those of the base are
``uuid5(project, type, id)`` of the base package's ids (``catalogs.ids``), so with the
project the base's elements are found again; an element the package adds keeps its
id, marked ``@<uuid>`` (``ids.database_id``).

- ``delete`` removes the element and, in cascade, what hangs from it (a block's lots,
  a lot's amenities and establishments, a neighborhood's gates), as the API deletes a
  fork's elements. A block outlives its neighborhood: it is left without a parent.
- ``edit`` replaces only the values that come: an empty attribute, geometry or
  ``parent_element_id`` leaves the base's (as the API's ``attribute_delta``).
- ``add`` adds the element; its parent is an element of the base or one it adds.

The result has only the catalogs that change (the package's and those a cascade
reaches); ``catalogs.changes.diff`` then finds the child's changes against its base.
"""

from collections.abc import Mapping

import geopandas as gpd
import pandas as pd

from reimagina_test_port.catalogs.contracts import CATALOGS, ORDER
from reimagina_test_port.catalogs.ids import database_id, element_uuid

EXAMPLES = 3


class ChangesError(ValueError):
    """The changes do not apply to the base; ``problems`` says why."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("The changes do not apply to the base: " + "; ".join(problems))


def _problem(problems: list[str], ids, what: str) -> None:
    ids = sorted(set(ids))
    if ids:
        problems.append(f"{len(ids)} {what} (e.g. {ids[:EXAMPLES]})")


def apply_changes(
    base: Mapping[str, gpd.GeoDataFrame],
    changes: Mapping[str, gpd.GeoDataFrame],
    project_id: str,
    *,
    name: str = "changes",
) -> dict[str, gpd.GeoDataFrame]:
    """The child's tables (package ids) of the catalogs that change.

    ``base`` and ``changes`` are tables by element type with an ``id`` column (the
    changes' with ``op``); ``name`` makes an added element's missing
    ``source_record_ref`` (``<name>:<element_id>``).

    Raises:
        ChangesError: an id the base lacks or already has, a parent that does not
            exist, or an element added or moved under one the changes delete.
    """
    problems: list[str] = []
    # Database id -> base package id, per catalog.
    known = {
        t: dict(
            zip(
                (element_uuid(project_id, t, i) for i in table["id"]),
                table["id"],
                strict=True,
            )
        )
        for t, table in base.items()
    }
    added = {
        t: set(table.loc[table["op"].eq("add"), "id"]) for t, table in changes.items()
    }

    deleted: dict[str, set[str]] = {t: set() for t in ORDER}
    for element_type, table in changes.items():
        own = known.get(element_type, {})
        referred = table.loc[table["op"].isin(("edit", "delete")), "id"]
        _problem(
            problems,
            referred[~referred.isin(own)],
            f"{element_type}(s) to edit or delete are not in the base",
        )
        adds = table.loc[table["op"].eq("add"), "id"]
        _problem(
            problems,
            adds[adds.isin(own)],
            f"{element_type}(s) to add are already in the base",
        )
        deleted[element_type] |= {
            own[i] for i in table.loc[table["op"].eq("delete"), "id"] if i in own
        }
    # Cascade, parents first.
    for element_type in ORDER:
        catalog = CATALOGS[element_type]
        parent_type = catalog.parent_type
        if catalog.parent_optional:
            continue  # _target leaves them without a parent
        if parent_type and element_type in base and deleted[parent_type]:
            table = base[element_type]
            hanging = table["parent_id"].isin(deleted[parent_type])
            deleted[element_type] |= set(table.loc[hanging, "id"])

    out: dict[str, gpd.GeoDataFrame] = {}
    for element_type in ORDER:
        catalog = CATALOGS[element_type]
        orphaned = (
            catalog.parent_optional
            and element_type in base
            and bool(deleted[catalog.parent_type])
            and base[element_type]["parent_id"].isin(deleted[catalog.parent_type]).any()
        )
        if element_type not in changes and not deleted[element_type] and not orphaned:
            continue
        target = _target(
            element_type,
            base.get(element_type),
            changes.get(element_type),
            known,
            added,
            deleted,
            name,
            problems,
        )
        if target is not None:
            out[element_type] = target
    if problems:
        raise ChangesError(problems)
    return out


def _parent_ids(
    element_type: str,
    values: pd.Series,
    known: Mapping[str, Mapping[str, str]],
    added: Mapping[str, set[str]],
    problems: list[str],
) -> pd.Series:
    """``parent_element_id`` values as package ids (a base's or ``@<uuid>``)."""
    parent_type = CATALOGS[element_type].parent_type
    if parent_type is None:
        return pd.Series(None, index=values.index, dtype=object)
    base_parents = known.get(parent_type, {})
    new_parents = added.get(parent_type, set())

    def resolve(value):
        if value is None:
            return None
        if value in base_parents:
            return base_parents[value]
        if value in new_parents:
            return database_id(value)
        return pd.NA

    resolved = values.map(resolve)
    _problem(
        problems,
        values[resolved.isna() & values.notna()],
        f"{element_type} parent(s) are neither in the base nor added",
    )
    return resolved.where(resolved.notna(), None).astype(object)


def _target(
    element_type: str,
    base: gpd.GeoDataFrame | None,
    changes: gpd.GeoDataFrame | None,
    known: Mapping[str, Mapping[str, str]],
    added: Mapping[str, set[str]],
    deleted: Mapping[str, set[str]],
    name: str,
    problems: list[str],
) -> gpd.GeoDataFrame | None:
    catalog = CATALOGS[element_type]
    columns = ["id", "parent_id", "source_record_ref", *catalog.attributes, "geometry"]
    if base is None:
        if changes is None:
            return None
        base = gpd.GeoDataFrame(
            {c: pd.Series(dtype=object) for c in columns[:-1]},
            geometry=gpd.GeoSeries([], crs=4326),
        )
    target = base.loc[~base["id"].isin(deleted[element_type]), columns].copy()
    gone_parents = deleted.get(catalog.parent_type or "", set())
    if catalog.parent_optional:
        target.loc[target["parent_id"].isin(gone_parents), "parent_id"] = None
    if changes is None:
        return gpd.GeoDataFrame(target.reset_index(drop=True), crs=4326)
    own = known.get(element_type, {})

    edits = changes.loc[changes["op"].eq("edit")].copy()
    edits = edits.loc[edits["id"].isin(own)]
    edits["id"] = edits["id"].map(own)
    _problem(
        problems,
        edits.loc[edits["id"].isin(deleted[element_type]), "id"],
        f"{element_type}(s) to edit are deleted (they or their parent)",
    )
    edits = edits.loc[edits["id"].isin(target["id"])]
    edits["parent_id"] = _parent_ids(
        element_type, edits["parent_id"], known, added, problems
    )
    _problem(
        problems,
        edits.loc[edits["parent_id"].isin(gone_parents), "id"],
        f"{element_type}(s) moved under a deleted parent",
    )
    target = target.set_index("id", drop=False)
    for column in columns[1:]:
        values = edits.set_index("id")[column]
        present = values.notna()
        if column == "geometry":
            present &= ~values.is_empty
        if present.any():
            target.loc[values.index[present], column] = values[present]

    adds = changes.loc[changes["op"].eq("add")].copy()
    adds["parent_id"] = _parent_ids(
        element_type, adds["parent_id"], known, added, problems
    )
    _problem(
        problems,
        adds.loc[adds["parent_id"].isin(gone_parents), "id"],
        f"{element_type}(s) added under a deleted parent",
    )
    adds["source_record_ref"] = adds["source_record_ref"].where(
        adds["source_record_ref"].notna(), name + ":" + adds["id"]
    )
    adds["id"] = adds["id"].map(database_id)
    combined = pd.concat(
        [target.reset_index(drop=True), adds[columns].reset_index(drop=True)],
        ignore_index=True,
    )
    return gpd.GeoDataFrame(combined, geometry="geometry", crs=4326)
