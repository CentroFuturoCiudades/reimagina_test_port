"""Apply a child's changes package to its base's package: the city the child must be.

A changes package names elements by their database ids. Those of the base are
``uuid5(project, type, id)`` of the base package's ids (``catalogs.ids``), so with the
project the base's elements are found again; an element the package adds keeps its
id, marked ``@<uuid>`` (``ids.database_id``).

- ``delete`` removes the element and, in cascade, what hangs from it (a block's lots,
  a lot's amenities and establishments), as the API deletes a fork's elements.
- ``edit`` replaces only the values that come: an empty attribute, geometry or
  ``parent_element_id`` leaves the base's (as the API's ``attribute_delta``).
- ``add`` adds the element; its parent is an element of the base or one it adds.

The result has only the catalogs that change (the package's and those a cascade
reaches); ``catalogs.changes.diff`` then finds the same changes as from a full
package, and the rest of the load does not know the difference.
"""

import math
from collections.abc import Mapping

import geopandas as gpd
import pandas as pd

from reimagina_test_port.catalogs.changes import diff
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
        parent_type = CATALOGS[element_type].parent_type
        if parent_type and element_type in base and deleted[parent_type]:
            table = base[element_type]
            hanging = table["parent_id"].isin(deleted[parent_type])
            deleted[element_type] |= set(table.loc[hanging, "id"])

    out: dict[str, gpd.GeoDataFrame] = {}
    for element_type in ORDER:
        if element_type not in changes and not deleted[element_type]:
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


def _is_null(value) -> bool:
    """A missing value: None, NaN or an empty geometry."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return bool(getattr(value, "is_empty", False))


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
    if changes is None:
        return gpd.GeoDataFrame(target.reset_index(drop=True), crs=4326)
    own = known.get(element_type, {})
    gone_parents = deleted.get(catalog.parent_type or "", set())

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


# --------------------------------------------------------------- the way there


def added_uuid(project_id: str, element_type: str, location_id: str) -> str:
    """A database id for an element a child adds, stable across runs and never one
    of the base's (``element_uuid`` of ``+<id>``)."""
    return element_uuid(project_id, element_type, "+" + location_id)


def changes_between(
    base: Mapping[str, gpd.GeoDataFrame],
    target: Mapping[str, gpd.GeoDataFrame],
    project_id: str,
) -> dict[str, gpd.GeoDataFrame]:
    """The changes package's tables (``element_id``, ``op``, ``parent_element_id``,
    ...) that turn the base package into ``target`` (a whole city, package ids), for
    the catalogs of ``target``.

    An added element gets ``added_uuid``; an edit carries only what changed.

    Raises:
        ChangesError: ``target`` empties a value of an element of the base (an
            attribute, its geometry or its parent). An edit cannot: give it a value
            in ``target`` instead.
    """
    changes = diff(base, target)
    changes.raise_for_problems()
    problems: list[str] = []
    new_ids: dict[str, dict[str, str]] = {}
    for element_type, catalog in changes.catalogs.items():
        if catalog.changed:
            rows = catalog.update.set_index("id")
            emptied = sorted(
                f"{i} ({', '.join(c for c in columns if _is_null(rows.loc[i, c]))})"
                for i, columns in catalog.changed.items()
                if any(_is_null(rows.loc[i, c]) for c in columns)
            )
            _problem(
                problems,
                emptied,
                f"{element_type}(s) of the base with an emptied value, which an edit "
                "cannot do (give them a value)",
            )
        new_ids[element_type] = {
            i: added_uuid(project_id, element_type, i) for i in catalog.add["id"]
        }
    if problems:
        raise ChangesError(problems)

    def parent_uuid(element_type: str, value):
        parent_type = CATALOGS[element_type].parent_type
        if parent_type is None or value is None:
            return None
        if value in new_ids.get(parent_type, {}):
            return new_ids[parent_type][value]
        return element_uuid(project_id, parent_type, value)

    out = {}
    for element_type, catalog in changes.catalogs.items():
        attributes = list(CATALOGS[element_type].attributes)
        adds, updates, removes = catalog.add, catalog.update, catalog.remove
        rows = []
        for record in adds.to_dict("records"):
            rows.append(
                {
                    **{k: record[k] for k in attributes},
                    "element_id": new_ids[element_type][record["id"]],
                    "op": "add",
                    "parent_element_id": parent_uuid(element_type, record["parent_id"]),
                    "source_record_ref": record["source_record_ref"],
                    "geometry": record["geometry"],
                }
            )
        for record in updates.to_dict("records"):
            columns = catalog.changed[record["id"]]
            rows.append(
                {
                    **{k: record[k] if k in columns else None for k in attributes},
                    "element_id": element_uuid(project_id, element_type, record["id"]),
                    "op": "edit",
                    "parent_element_id": parent_uuid(element_type, record["parent_id"])
                    if "parent_id" in columns
                    else None,
                    "source_record_ref": None,
                    "geometry": record["geometry"] if "geometry" in columns else None,
                }
            )
        for identifier in removes:
            rows.append(
                {
                    **dict.fromkeys(attributes),
                    "element_id": element_uuid(project_id, element_type, identifier),
                    "op": "delete",
                    "parent_element_id": None,
                    "source_record_ref": None,
                    "geometry": None,
                }
            )
        columns = [
            "element_id",
            "element_type",
            "op",
            "parent_element_id",
            "source_record_ref",
            *attributes,
            "geometry",
        ]
        frame = pd.DataFrame(rows).reindex(columns=columns)
        frame["element_type"] = element_type
        out[element_type] = gpd.GeoDataFrame(frame, geometry="geometry", crs=4326)
    return out
