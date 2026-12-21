"""Write a child scenario from files: only what differs from its base.

The child stores what a fork stores when the app edits it (``interventions``'
service in the API): an element it adds has its own row and its attribute values;
one it edits has its own state row and a value row only for the attributes that
changed (an all-NULL row when the child empties one); one it removes has a copy of
the base's state row with ``deleted_at``. Everything else is the base's, which
``scenario.source`` resolves.

Each added or edited element also has its ``intervention`` row, as the app writes
it: ``add`` with the element's attributes, ``edit`` with the ones that changed
(``{}`` when only its geometry or parent did). The API's scenario diff finds the
new and modified elements through them. A removal has none: the app's delete
writes none either (it hides the base's element and drops its interventions).

The target is the whole city the child must be (the package's tables, with the ids
of ``catalogs.ids``): it is compared with the base in the database
(``catalogs.changes.diff``), so the database ends up the same however the changes
were made, and loading the same package again leaves the child as it was.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import geopandas as gpd
import pandas as pd
import psycopg
import shapely
from psycopg import sql

from reimagina_test_port.catalogs import changes as changes_module
from reimagina_test_port.catalogs.changes import ChangeSet
from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.ingestion.baseline_writer import (
    _TABLES as _BASELINE_TABLES,
)
from reimagina_test_port.ingestion.baseline_writer import (
    _encode,
    refresh_element_statistics,
)
from reimagina_test_port.scenario import contract
from reimagina_test_port.scenario.source import SCHEMA, resolve_dsn, touch_scenario

logger = logging.getLogger(__name__)

_TABLES = {
    **_BASELINE_TABLES,
    "intervention": sql.Identifier(SCHEMA, "intervention"),
}


class ChildScenarioError(ValueError):
    """The target is not an existing fork (without forks of its own) of the project."""


@dataclass
class ChildResult:
    changes: ChangeSet
    attribute_values: int
    dry_run: bool
    interventions: int = 0  # rows written to ``intervention`` (adds and edits)

    def counts(self) -> dict:
        return {
            "by_type": self.changes.summary(),
            "attribute_values": self.attribute_values,
            "interventions": self.interventions,
            "dry_run": self.dry_run,
        }


# --------------------------------------------------------------------- reading

_BASE_ELEMENTS = sql.SQL(
    """
    SELECT s.element_id::text, COALESCE(s.parent_element_id, e.parent_element_id)::text,
           e.source_record_ref, e.type::text, ST_AsBinary(s.geometry)
    FROM {element_state} s
    JOIN {elements} e ON e.id = s.element_id
    WHERE s.scenario_id = %(base)s::uuid AND s.deleted_at IS NULL
      AND e.deleted_at IS NULL AND e.type::text = ANY(%(types)s)
    """
).format(**_TABLES)

_BASE_VALUES = sql.SQL(
    """
    SELECT v.element_id::text, ac.element_type::text, ac.key,
           v.value_num, v.value_text, v.value_json
    FROM {element_state_attribute_value} v
    JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
    WHERE v.scenario_id = %(base)s::uuid AND ac.element_type::text = ANY(%(types)s)
    """
).format(**_TABLES)


def read_base(
    cur: psycopg.Cursor, base_id: str, element_types: list[str]
) -> dict[str, gpd.GeoDataFrame]:
    """The base scenario's present elements of ``element_types``, as the package's
    tables are (``id``, ``parent_id``, ``source_record_ref``, attributes, geometry)."""
    cur.execute(_BASE_ELEMENTS, {"base": base_id, "types": element_types})
    rows = cur.fetchall()
    elements = pd.DataFrame(
        rows, columns=["id", "parent_id", "source_record_ref", "type", "wkb"]
    )
    cur.execute(_BASE_VALUES, {"base": base_id, "types": element_types})
    values = pd.DataFrame(
        cur.fetchall(),
        columns=["id", "type", "key", "value_num", "value_text", "value_json"],
    )
    tables = {}
    for element_type in element_types:
        own = elements[elements["type"] == element_type].reset_index(drop=True)
        geometry = gpd.GeoSeries(shapely.from_wkb(own["wkb"].to_numpy()), crs=4326)
        table = gpd.GeoDataFrame(
            own[["id", "parent_id", "source_record_ref"]], geometry=geometry
        )
        mine = values[values["type"] == element_type]
        for key, kind in CATALOGS[element_type].attributes.items():
            rows_of_key = mine[mine["key"] == key].set_index("id")
            column = {
                "number": "value_num",
                "text": "value_text",
                "json": "value_json",
            }[kind]
            table[key] = table["id"].map(rows_of_key[column])
            if kind == "json":
                table[key] = table[key].astype(object)
        tables[element_type] = table
    return tables


# --------------------------------------------------------------------- writing

_COPY_ELEMENTS = sql.SQL(
    "CREATE TEMP TABLE child_elements (id uuid PRIMARY KEY, type text, parent uuid, "
    "ref text, wkb bytea, is_new boolean) ON COMMIT DROP"
)

_COPY_VALUES = sql.SQL(
    "CREATE TEMP TABLE child_values (element_id uuid, attribute_id integer, "
    "value_num double precision, value_text text, value_json jsonb) ON COMMIT DROP"
)

_COPY_REMOVED = sql.SQL(
    "CREATE TEMP TABLE child_removed (id uuid PRIMARY KEY) ON COMMIT DROP"
)

# The child's own rows of the types it writes go first: loading replaces them.
_CLEAR = [
    sql.SQL(
        """
        DELETE FROM {intervention} i
        USING {elements} e
        WHERE i.scenario_id = %(child)s::uuid AND e.id = i.element_id
          AND e.type::text = ANY(%(types)s)
        """
    ),
    sql.SQL(
        """
        DELETE FROM {element_state_indicator_value} v
        USING {elements} e
        WHERE v.scenario_id = %(child)s::uuid AND e.id = v.element_id
          AND e.type::text = ANY(%(types)s)
        """
    ),
    sql.SQL(
        """
        DELETE FROM {element_state_attribute_value} v
        USING {elements} e
        WHERE v.scenario_id = %(child)s::uuid AND e.id = v.element_id
          AND e.type::text = ANY(%(types)s)
        """
    ),
    sql.SQL(
        """
        DELETE FROM {element_state} s
        USING {elements} e
        WHERE s.scenario_id = %(child)s::uuid AND e.id = s.element_id
          AND e.type::text = ANY(%(types)s)
        """
    ),
    sql.SQL(
        """
        DELETE FROM {elements}
        WHERE origin_scenario_id = %(child)s::uuid AND type::text = ANY(%(types)s)
        """
    ),
]

_INSERT_ELEMENTS = sql.SQL(
    """
    INSERT INTO {elements} (id, type, parent_element_id, origin_scenario_id,
                            source_record_ref)
    SELECT id, type::{schema}.element_type, parent, %(child)s::uuid, ref
    FROM child_elements WHERE is_new
    """
).format(schema=sql.Identifier(SCHEMA), **_TABLES)

_INSERT_STATE = sql.SQL(
    """
    INSERT INTO {element_state} (scenario_id, element_id, parent_element_id, geometry)
    SELECT %(child)s::uuid, id, parent, ST_SetSRID(ST_GeomFromWKB(wkb), 4326)
    FROM child_elements
    """
).format(**_TABLES)

_INSERT_TOMBSTONES = sql.SQL(
    """
    INSERT INTO {element_state} (scenario_id, element_id, parent_element_id, geometry,
                                 deleted_at)
    SELECT %(child)s::uuid, b.element_id, b.parent_element_id, b.geometry, now()
    FROM {element_state} b JOIN child_removed r ON r.id = b.element_id
    WHERE b.scenario_id = %(base)s::uuid
    """
).format(**_TABLES)

_INSERT_VALUES = sql.SQL(
    """
    INSERT INTO {element_state_attribute_value}
        (scenario_id, element_id, attribute_id, value_num, value_text, value_json)
    SELECT %(child)s::uuid, element_id, attribute_id, value_num, value_text, value_json
    FROM child_values
    """
).format(**_TABLES)


# One per added or edited element, as the API's interventions service: the delta is
# the values written for it, by attribute key (an emptied one as null).
_INSERT_INTERVENTIONS = sql.SQL(
    """
    WITH delta AS (
        SELECT v.element_id,
               jsonb_object_agg(
                   ac.key,
                   COALESCE(v.value_json, to_jsonb(v.value_num), to_jsonb(v.value_text))
               ) AS attribute_delta
        FROM child_values v JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
        GROUP BY v.element_id
    )
    INSERT INTO {intervention} (scenario_id, element_id, operation, attribute_delta)
    SELECT %(child)s::uuid, c.id, CASE WHEN c.is_new THEN 'add' ELSE 'edit' END,
           COALESCE(d.attribute_delta, '{{}}'::jsonb)
    FROM child_elements c LEFT JOIN delta d ON d.element_id = c.id
    """
).format(**_TABLES)


def _check_child(cur: psycopg.Cursor, project_id: str, scenario_id: str) -> str:
    """The child's base id; raise unless it is a fork of ``project_id`` with no
    forks of its own."""
    cur.execute(
        sql.SQL(
            "SELECT project_id::text, parent_scenario_id::text FROM {scenarios} "
            "WHERE id = %s::uuid AND deleted_at IS NULL"
        ).format(**_TABLES),
        (scenario_id,),
    )
    row = cur.fetchone()
    if row is None:
        msg = f"Scenario {scenario_id} does not exist; create it in the API first."
        raise ChildScenarioError(msg)
    if row[0] != project_id:
        msg = f"Scenario {scenario_id} belongs to project {row[0]}, not {project_id}."
        raise ChildScenarioError(msg)
    if row[1] is None:
        msg = f"Scenario {scenario_id} is a baseline; a child needs a parent."
        raise ChildScenarioError(msg)
    cur.execute(
        sql.SQL(
            "SELECT project_id::text, parent_scenario_id FROM {scenarios} "
            "WHERE id = %s::uuid"
        ).format(**_TABLES),
        (row[1],),
    )
    parent = cur.fetchone()
    if parent is None or parent[1] is not None:
        msg = f"Scenario {scenario_id}'s parent is not a baseline."
        raise ChildScenarioError(msg)
    cur.execute(
        sql.SQL(
            "SELECT count(*) FROM {scenarios} "
            "WHERE parent_scenario_id = %s::uuid AND deleted_at IS NULL"
        ).format(**_TABLES),
        (scenario_id,),
    )
    if cur.fetchone()[0]:
        msg = (
            f"Scenario {scenario_id} has forks; replacing it would orphan their edits."
        )
        raise ChildScenarioError(msg)
    return row[1]


def _text(value: object) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def _rows(
    changes: ChangeSet, attribute_ids: Mapping[tuple[str, str], tuple[int, str]]
) -> tuple[list[tuple], list[tuple], list[str]]:
    """The temp tables' rows: elements to state (added and edited), attribute values
    and ids to remove."""
    elements, values, removed = [], [], []
    for element_type, catalog_changes in changes.catalogs.items():
        attributes = CATALOGS[element_type].attributes
        for is_new, table in (
            (True, catalog_changes.add),
            (False, catalog_changes.update),
        ):
            if not len(table):
                continue
            wkb = shapely.to_wkb(table.geometry.to_numpy())
            records = table.drop(columns="geometry").to_dict("records")
            for record, geometry in zip(records, wkb, strict=True):
                identifier = record["id"]
                elements.append(
                    (
                        identifier,
                        element_type,
                        _text(record["parent_id"]),
                        _text(record["source_record_ref"]),
                        geometry,
                        is_new,
                    )
                )
                # An added element has every value it has; an edited one only the
                # attributes that changed, an emptied one as an all-NULL row.
                keys = (
                    attributes
                    if is_new
                    else [
                        k
                        for k in catalog_changes.changed[identifier]
                        if k in attributes
                    ]
                )
                for key in keys:
                    attribute_id, value_type = attribute_ids[(element_type, key)]
                    encoded = _encode(record[key], value_type)
                    if is_new and not any(part is not None for part in encoded):
                        continue
                    values.append((identifier, attribute_id, *encoded))
        removed.extend(catalog_changes.remove)
    return elements, values, removed


def write_child(
    project_id: str,
    scenario_id: str,
    tables: Mapping[str, gpd.GeoDataFrame],
    *,
    dry_run: bool = False,
) -> ChildResult:
    """Make ``scenario_id`` (a fork of one of ``project_id``'s baselines) the city
    ``tables`` describe, storing only its differences from the baseline.

    ``tables`` is ``{element_type: table}`` as ``Package.to_writer_tables`` gives
    it; the types it holds are the ones written (the child's rows of the others are
    left alone). The child's previous rows of those types are replaced. A dry run
    rolls everything back.

    Raises:
        ChildScenarioError: ``scenario_id`` is not a childless fork of the project.
        ChangeError: the target leaves elements without a parent.
        ContractError: the database's attribute catalog lacks a key.
    """
    element_types = [t for t in CATALOGS if t in tables]
    attributes = {t: dict(CATALOGS[t].attributes) for t in element_types}
    required = {
        (t, key): kind
        for t, columns in attributes.items()
        for key, kind in columns.items()
    }
    enums = {
        (t, key): {str(v) for v in tables[t][key].dropna().unique()}
        for (t, key), kind in required.items()
        if kind == "text"
    }
    params = {"types": element_types}
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        base_id = _check_child(cur, project_id, scenario_id)
        ids = contract.check(cur, "attribute_catalog", required, enums)
        base = read_base(cur, base_id, element_types)
        changes = changes_module.diff(base, {t: tables[t] for t in element_types})
        changes.raise_for_problems()
        elements, values, removed = _rows(changes, ids)

        params |= {"child": scenario_id, "base": base_id}
        for statement in _CLEAR:
            cur.execute(statement.format(**_TABLES), params)
        cur.execute(_COPY_ELEMENTS)
        cur.execute(_COPY_VALUES)
        cur.execute(_COPY_REMOVED)
        with cur.copy(
            "COPY child_elements (id, type, parent, ref, wkb, is_new) FROM STDIN"
        ) as copy:
            for row in elements:
                copy.write_row(row)
        with cur.copy(
            "COPY child_values (element_id, attribute_id, value_num, value_text, "
            "value_json) FROM STDIN"
        ) as copy:
            for row in values:
                copy.write_row(row)
        with cur.copy("COPY child_removed (id) FROM STDIN") as copy:
            for identifier in removed:
                copy.write_row((identifier,))
        # Parents first: an added element's parent may be added in the same statement.
        cur.execute(_INSERT_ELEMENTS, params)
        cur.execute(_INSERT_STATE, params)
        cur.execute(_INSERT_TOMBSTONES, params)
        cur.execute(_INSERT_VALUES, params)
        cur.execute(_INSERT_INTERVENTIONS, params)
        interventions = cur.rowcount
        touch_scenario(cur, scenario_id)
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
            refresh_element_statistics(conn)
    return ChildResult(changes, len(values), dry_run, interventions)
