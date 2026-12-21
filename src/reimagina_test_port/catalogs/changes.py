"""What a child scenario changes with respect to its base, per catalog.

``diff(base, target)`` compares two sets of tables (the base's effective elements and
the elements the child must end up with) and returns a ``ChangeSet``: the elements to
``add``, the ones to ``update`` (with the columns that changed) and the ids to
``remove``. Both sets use the same ids, in the same shape: ``id``, ``parent_id``, the
catalog's attributes and ``geometry`` (EPSG:4326).

The same ``ChangeSet`` is what a Lyra intervention carries (add, remove and, until
Lyra edits, an update as a remove plus an add).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from reimagina_test_port.catalogs.contracts import CATALOGS, ORDER

# What distinguishes two values of a number: far below any real change.
RTOL = 1e-9
ATOL = 1e-12
GEOMETRY_TOLERANCE = 1e-9


class ChangeError(ValueError):
    """The changes leave elements without a parent or break a catalog's rules."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Invalid changes: " + "; ".join(problems))


@dataclass
class CatalogChanges:
    element_type: str
    add: gpd.GeoDataFrame
    update: gpd.GeoDataFrame  # the new row of each element that changed
    changed: dict[str, tuple[str, ...]]  # id -> columns that changed
    remove: list[str]

    def counts(self) -> dict[str, int]:
        return {
            "add": len(self.add),
            "update": len(self.update),
            "remove": len(self.remove),
        }


@dataclass
class ChangeSet:
    catalogs: dict[str, CatalogChanges] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not any(any(c.counts().values()) for c in self.catalogs.values())

    def summary(self) -> dict[str, dict[str, int]]:
        return {t: c.counts() for t, c in self.catalogs.items()}

    def raise_for_problems(self) -> None:
        if self.problems:
            raise ChangeError(self.problems)


def _canonical_json(value: Any) -> Any:
    if (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and np.isnan(value))
    ):
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True)


def _different(kind: str, left: pd.Series, right: pd.Series) -> np.ndarray:
    """Where two aligned columns hold different values (null equals null)."""
    if kind == "number":
        a = pd.to_numeric(left, errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(right, errors="coerce").to_numpy(dtype="float64")
        return ~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    if kind == "json":
        a = left.map(_canonical_json)
        b = right.map(_canonical_json)
    else:
        a, b = left, right
    a, b = a.astype(object), b.astype(object)
    return ~((a.isna() & b.isna()) | (a == b)).to_numpy(dtype=bool)


def _different_geometry(left: gpd.GeoSeries, right: gpd.GeoSeries) -> np.ndarray:
    """Different shapes: not equal vertex by vertex nor topologically (the same
    polygon may start its ring at another vertex)."""
    exact = left.geom_equals_exact(right, GEOMETRY_TOLERANCE).to_numpy(dtype=bool)
    out = ~exact
    if out.any():
        pending = np.flatnonzero(out)
        topological = left.iloc[pending].geom_equals(right.iloc[pending])
        out[pending] = ~topological.to_numpy(dtype=bool)
    return out


def _empty(table: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return table.iloc[0:0].copy()


def diff_catalog(
    element_type: str, base: gpd.GeoDataFrame, target: gpd.GeoDataFrame
) -> CatalogChanges:
    """The changes that turn ``base`` into ``target`` for one catalog."""
    attributes = CATALOGS[element_type].attributes
    base = base.set_index("id", drop=False)
    target = target.set_index("id", drop=False)
    added = target.index.difference(base.index, sort=False)
    removed = base.index.difference(target.index, sort=False)
    both = target.index.intersection(base.index, sort=False)

    left, right = base.loc[both], target.loc[both]
    flags = {
        "parent_id": _different("text", left["parent_id"], right["parent_id"]),
        "geometry": _different_geometry(left.geometry, right.geometry),
    }
    for key, kind in attributes.items():
        flags[key] = _different(kind, left[key], right[key])
    frame = pd.DataFrame(flags, index=both)
    moved = frame.any(axis=1)
    changed = {
        identifier: tuple(frame.columns[frame.loc[identifier].to_numpy()])
        for identifier in frame.index[moved]
    }
    return CatalogChanges(
        element_type,
        add=target.loc[added].reset_index(drop=True),
        update=target.loc[list(changed)].reset_index(drop=True)
        if changed
        else _empty(target).reset_index(drop=True),
        changed=changed,
        remove=sorted(removed),
    )


def diff(
    base: Mapping[str, gpd.GeoDataFrame], target: Mapping[str, gpd.GeoDataFrame]
) -> ChangeSet:
    """The changes that turn ``base`` into ``target``, for the catalogs of ``target``.

    Problems are listed in ``ChangeSet.problems`` (``raise_for_problems`` raises):
    an element left under a parent the child removes, or added under one that does
    not exist.
    """
    result = ChangeSet()
    for element_type in ORDER:
        if element_type not in target:
            continue
        result.catalogs[element_type] = diff_catalog(
            element_type,
            base.get(element_type, _empty(target[element_type])),
            target[element_type],
        )
    for element_type in result.catalogs:
        parent_type = CATALOGS[element_type].parent_type
        if parent_type is None:
            continue
        # The parent must exist where the child ends up: in the target.
        if parent_type in target:
            parents = set(target[parent_type]["id"])
        elif parent_type in base:
            parents = set(base[parent_type]["id"]) - set(
                result.catalogs[parent_type].remove
                if parent_type in result.catalogs
                else ()
            )
        else:
            continue
        # Every element that stays, not only the new or edited: a lot that did not
        # change still needs its block.
        present = target[element_type]
        lost = ~present["parent_id"].isin(parents)
        if CATALOGS[element_type].parent_optional:
            lost &= present["parent_id"].notna()
        missing = present.loc[lost, "id"]
        if len(missing):
            result.problems.append(
                f"{len(missing)} {element_type}(s) have no {parent_type} "
                f"(e.g. {sorted(missing)[:3]})"
            )
    return result
