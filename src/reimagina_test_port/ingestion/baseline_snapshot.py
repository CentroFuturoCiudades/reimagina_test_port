"""A baseline scenario as Parquet files, to load it into another database.

Building a city's baseline (``reimagina_baseline_write`` and then
``reimagina_scenario_write``) takes about half an hour. A snapshot copies the
result: ``export`` reads a baseline that is already written (elements, their
state, attribute and indicator values, areas of interest and the composites'
calibration) into a folder, and ``load`` writes it into another database (stg,
prod) as a new project, in one transaction, in minutes.

Values are stored by catalog key (``element_type``, ``key``), never by id: the
ids of ``attribute_catalog`` and ``indicator_catalog`` differ between databases.
``catalog_differences`` compares the snapshot's catalog rows with the target's
before loading; ``load`` refuses while there is any (``add_missing`` inserts the
rows the target lacks, never changes one it has).

Element ids are the same in every database (uuid5 of their source,
``cadastral.py``): elements the target already has (another baseline of the same
city) are reused, as ``write_baseline`` does. Project and scenario get new ids,
so a project's calibration file (one per project id in the lake) is never shared
between databases.

Layout of a snapshot folder: ``manifest.json`` (project, scenario, areas,
calibration, counts, Alembic revision) and one Parquet per table:
``elements``, ``state``, ``attributes``, ``indicators``, and the catalog rows
the values use (``attribute_catalog``, ``indicator_catalog``,
``indicator_input``).
"""

import hashlib
import json
import logging
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from psycopg import sql

from reimagina_test_port.common import lake
from reimagina_test_port.indicators.composites import calibration as calibrations
from reimagina_test_port.scenario.source import SCHEMA

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
BATCH_ROWS = 200_000
S = sql.Identifier(SCHEMA)


class SnapshotError(ValueError):
    """The snapshot cannot be exported or loaded as asked."""


# --------------------------------------------------------------------- export

# One query per Parquet file, each with the Arrow schema of its rows.
_EXPORTS: dict[str, tuple[str, pa.Schema]] = {
    "elements": (
        """
        SELECT e.id::text, e.type::text, e.parent_element_id::text, e.source_record_ref
        FROM {s}.elements e
        WHERE e.id IN (SELECT element_id FROM {s}.element_state WHERE scenario_id = %(scenario)s)
        """,
        pa.schema([("id", pa.string()), ("type", pa.string()),
                   ("parent_element_id", pa.string()), ("source_record_ref", pa.string())]),
    ),
    "state": (
        """
        SELECT es.element_id::text, es.parent_element_id::text,
               ST_AsBinary(es.geometry), ST_SRID(es.geometry), es.deleted_at IS NOT NULL
        FROM {s}.element_state es
        WHERE es.scenario_id = %(scenario)s
        """,
        pa.schema([("element_id", pa.string()), ("parent_element_id", pa.string()),
                   ("wkb", pa.binary()), ("srid", pa.int32()), ("deleted", pa.bool_())]),
    ),
    "attributes": (
        """
        SELECT v.element_id::text, a.element_type::text, a.key,
               v.value_num, v.value_text, v.value_json::text
        FROM {s}.element_state_attribute_value v
        JOIN {s}.attribute_catalog a ON a.id = v.attribute_id
        WHERE v.scenario_id = %(scenario)s
        """,
        pa.schema([("element_id", pa.string()), ("element_type", pa.string()),
                   ("key", pa.string()), ("value_num", pa.float64()),
                   ("value_text", pa.string()), ("value_json", pa.string())]),
    ),
    "indicators": (
        """
        SELECT v.element_id::text, i.element_type::text, i.key, v.value_num, v.value_text
        FROM {s}.element_state_indicator_value v
        JOIN {s}.indicator_catalog i ON i.id = v.indicator_id
        WHERE v.scenario_id = %(scenario)s
        """,
        pa.schema([("element_id", pa.string()), ("element_type", pa.string()),
                   ("key", pa.string()), ("value_num", pa.float64()),
                   ("value_text", pa.string())]),
    ),
    # The catalog rows the values use, by key.
    "attribute_catalog": (
        """
        SELECT a.element_type::text, a.key, a.value_type::text, a.enum_values,
               a.unit, a.applies_when::text, a.status::text
        FROM {s}.attribute_catalog a
        WHERE a.id IN (SELECT DISTINCT attribute_id FROM {s}.element_state_attribute_value
                       WHERE scenario_id = %(scenario)s)
        """,
        pa.schema([("element_type", pa.string()), ("key", pa.string()),
                   ("value_type", pa.string()), ("enum_values", pa.list_(pa.string())),
                   ("unit", pa.string()), ("applies_when", pa.string()),
                   ("status", pa.string())]),
    ),
    "indicator_catalog": (
        """
        SELECT i.element_type::text, i.key, i.name, i.unit, i.value_type::text,
               i.scope::text, i.job_code, i.status::text, i.poi_type
        FROM {s}.indicator_catalog i
        WHERE i.id IN (SELECT DISTINCT indicator_id FROM {s}.element_state_indicator_value
                       WHERE scenario_id = %(scenario)s)
        """,
        pa.schema([("element_type", pa.string()), ("key", pa.string()),
                   ("name", pa.string()), ("unit", pa.string()),
                   ("value_type", pa.string()), ("scope", pa.string()),
                   ("job_code", pa.string()), ("status", pa.string()),
                   ("poi_type", pa.string())]),
    ),
    "indicator_input": (
        """
        SELECT i.element_type::text, i.key,
               ia.element_type::text, ia.key, ii.element_type::text, ii.key,
               n.external_source::text
        FROM {s}.indicator_input n
        JOIN {s}.indicator_catalog i ON i.id = n.indicator_id
        LEFT JOIN {s}.attribute_catalog ia ON ia.id = n.input_attribute_id
        LEFT JOIN {s}.indicator_catalog ii ON ii.id = n.input_indicator_id
        WHERE n.indicator_id IN (SELECT DISTINCT indicator_id
                                 FROM {s}.element_state_indicator_value
                                 WHERE scenario_id = %(scenario)s)
        """,
        pa.schema([("element_type", pa.string()), ("key", pa.string()),
                   ("attribute_element_type", pa.string()), ("attribute_key", pa.string()),
                   ("indicator_element_type", pa.string()), ("indicator_key", pa.string()),
                   ("external_source", pa.string())]),
    ),
}  # fmt: skip


def _query(text: str) -> sql.Composed:
    return sql.SQL(text).format(s=S)


def _write_parquet(
    conn: psycopg.Connection,
    name: str,
    params: dict,
    folder: Path,
    spec: tuple[str, pa.Schema] | None = None,
) -> int:
    """``spec`` (default ``_EXPORTS[name]``) into ``folder/<name>.parquet`` in
    batches; its rows."""
    text, schema = spec or _EXPORTS[name]
    rows = 0
    with (
        conn.cursor(name=f"export_{name}") as cur,
        pq.ParquetWriter(folder / f"{name}.parquet", schema) as out,
    ):
        cur.execute(_query(text), params)
        while batch := cur.fetchmany(BATCH_ROWS):
            columns = list(zip(*batch, strict=True))
            out.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array(c, type=f.type)
                        for c, f in zip(columns, schema, strict=True)
                    ],
                    schema=schema,
                )
            )
            rows += len(batch)
    return rows


def export_baseline(dsn: str, scenario_id: str, folder: Path) -> dict[str, Any]:
    """Write baseline ``scenario_id`` (read-only) as a snapshot in ``folder``;
    returns its manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        cur = conn.cursor()
        cur.execute(
            _query(
                """
                SELECT s.id::text, s.name, s.description, s.parent_scenario_id,
                       p.id::text, p.organization_id::text, p.name, p.short_name,
                       p.description, p.road_network_uri, p.baseline_dataset_version
                FROM {s}.scenarios s JOIN {s}.projects p ON p.id = s.project_id
                WHERE s.id = %s AND s.deleted_at IS NULL AND p.deleted_at IS NULL
                """
            ),
            (scenario_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise SnapshotError(f"Scenario {scenario_id} does not exist.")
        if row[3] is not None:
            raise SnapshotError(f"Scenario {scenario_id} is a fork, not a baseline.")
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "alembic_revision": cur.execute(
                _query("SELECT version_num FROM {s}.alembic_version")
            ).fetchone()[0],
            "scenario": {"id": row[0], "name": row[1], "description": row[2]},
            "project": dict(
                zip(
                    [
                        "id",
                        "organization_id",
                        "name",
                        "short_name",
                        "description",
                        "road_network_uri",
                        "baseline_dataset_version",
                    ],
                    row[4:],
                    strict=True,
                )
            ),
        }
        manifest["roles"] = [
            {"email": email, "role": role}
            for email, role in cur.execute(
                _query(
                    """
                    SELECT u.email, r.name::text FROM {s}.roles r
                    JOIN {s}.users u ON u.id = r.user_id
                    WHERE r.project_id = %s AND r.deleted_at IS NULL ORDER BY 1
                    """
                ),
                (manifest["project"]["id"],),
            )
        ]
        manifest["areas"] = [
            {"name": name, "type": kind, "order": order, "geometry": geometry}
            for name, kind, order, geometry in cur.execute(
                _query(
                    """
                    SELECT name, type::text, "order", ST_AsEWKT(geometry)
                    FROM {s}.area_of_interest
                    WHERE project_id = %s AND deleted_at IS NULL ORDER BY "order", name
                    """
                ),
                (manifest["project"]["id"],),
            )
        ]
        uri = cur.execute(
            _query(
                "SELECT uri FROM {s}.scenario_file WHERE scenario_id = %s AND kind = %s"
            ),
            (scenario_id, calibrations.KIND),
        ).fetchone()
        # The whole document: its leaves and the element type they score.
        manifest["calibration"] = json.loads(lake.read_text(uri[0])) if uri else None
        params = {"scenario": scenario_id}
        manifest["rows"] = {
            name: _write_parquet(conn, name, params, folder) for name in _EXPORTS
        }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


# A fork's edits as the API stores them (``intervention``), by element.
_INTERVENTIONS = (
    """
    SELECT element_id::text, operation::text, attribute_delta::text,
           deleted_at IS NOT NULL
    FROM {s}.intervention
    WHERE scenario_id = %(scenario)s
    """,
    pa.schema([("element_id", pa.string()), ("operation", pa.string()),
               ("attribute_delta", pa.string()), ("deleted", pa.bool_())]),
)  # fmt: skip


def export_fork(dsn: str, scenario_id: str, folder: Path) -> dict[str, Any]:
    """Write fork ``scenario_id`` (read-only) as a snapshot in ``folder``: only
    its own rows (state, attribute and indicator values, interventions, files
    such as its road network), which ``load_fork`` writes over a baseline loaded
    from the same one. Its elements' ids are the baseline's; those it adds
    travel with it."""
    folder.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        cur = conn.cursor()
        row = cur.execute(
            _query(
                """
                SELECT s.name, s.description, s.fork_status::text,
                       s.parent_scenario_id::text, b.name, p.name
                FROM {s}.scenarios s
                JOIN {s}.scenarios b ON b.id = s.parent_scenario_id
                JOIN {s}.projects p ON p.id = s.project_id
                WHERE s.id = %s AND s.deleted_at IS NULL
                """
            ),
            (scenario_id,),
        ).fetchone()
        if row is None:
            raise SnapshotError(
                f"Scenario {scenario_id} is not a fork (or does not exist)."
            )
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "kind": "fork",
            "alembic_revision": cur.execute(
                _query("SELECT version_num FROM {s}.alembic_version")
            ).fetchone()[0],
            "scenario": {"id": scenario_id, "name": row[0], "description": row[1],
                         "fork_status": row[2]},
            "baseline": {"id": row[3], "name": row[4], "project": row[5]},
            "files": [
                {"kind": kind, "uri": uri, "content_hash": content_hash}
                for kind, uri, content_hash in cur.execute(
                    _query(
                        "SELECT kind, uri, content_hash FROM {s}.scenario_file "
                        "WHERE scenario_id = %s ORDER BY kind"
                    ),
                    (scenario_id,),
                )
            ],
        }  # fmt: skip
        params = {"scenario": scenario_id}
        manifest["rows"] = {
            name: _write_parquet(conn, name, params, folder) for name in _EXPORTS
        }
        manifest["rows"]["interventions"] = _write_parquet(
            conn, "interventions", params, folder, _INTERVENTIONS
        )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------- check


def read_manifest(folder: Path) -> dict[str, Any]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise SnapshotError(
            f"Unknown snapshot format {manifest.get('format_version')}."
        )
    return manifest


def _rows(folder: Path, name: str) -> list[dict[str, Any]]:
    return pq.read_table(folder / f"{name}.parquet").to_pylist()


def _text_values(folder: Path) -> dict[tuple[str, str], set[str]]:
    """The distinct text values of each attribute (element_type, key)."""
    table = pq.read_table(
        folder / "attributes.parquet", columns=["element_type", "key", "value_text"]
    )
    table = table.filter(table["value_text"].is_valid())
    distinct = table.group_by(["element_type", "key", "value_text"]).aggregate([])
    values: dict[tuple[str, str], set[str]] = {}
    for row in distinct.to_pylist():
        values.setdefault((row["element_type"], row["key"]), set()).add(
            row["value_text"]
        )
    return values


def catalog_differences(cur: psycopg.Cursor, folder: Path) -> list[str]:
    """How the target's catalogs differ from what the snapshot's values need:
    rows it lacks, another value type, enum values it doesn't allow, inputs it
    lacks. Empty when the snapshot loads as is."""
    problems = []
    target = {
        (t, k): (vt, set(ev or []))
        for t, k, vt, ev in cur.execute(
            _query(
                "SELECT element_type::text, key, value_type::text, enum_values "
                "FROM {s}.attribute_catalog"
            )
        )
    }
    used_enums = _text_values(folder)
    for row in _rows(folder, "attribute_catalog"):
        key = (row["element_type"], row["key"])
        if key not in target:
            problems.append(f"attribute_catalog lacks {key}")
            continue
        value_type, allowed = target[key]
        if value_type != row["value_type"]:
            problems.append(
                f"attribute_catalog {key}: {value_type} here, {row['value_type']} in the snapshot"
            )
        # A text attribute with enum_values (category) only takes those values.
        if allowed and (extra := used_enums.get(key, set()) - allowed):
            problems.append(f"attribute_catalog {key}: enum lacks {sorted(extra)}")
    indicators = {
        (t, k): vt
        for t, k, vt in cur.execute(
            _query(
                "SELECT element_type::text, key, value_type::text FROM {s}.indicator_catalog"
            )
        )
    }
    for row in _rows(folder, "indicator_catalog"):
        key = (row["element_type"], row["key"])
        if key not in indicators:
            problems.append(f"indicator_catalog lacks {key}")
        elif indicators[key] != row["value_type"]:
            problems.append(
                f"indicator_catalog {key}: {indicators[key]} here, {row['value_type']} in the snapshot"
            )
    inputs = set(
        cur.execute(
            _query(
                """
                SELECT i.element_type::text, i.key, ia.element_type::text, ia.key,
                       ii.element_type::text, ii.key, n.external_source::text
                FROM {s}.indicator_input n
                JOIN {s}.indicator_catalog i ON i.id = n.indicator_id
                LEFT JOIN {s}.attribute_catalog ia ON ia.id = n.input_attribute_id
                LEFT JOIN {s}.indicator_catalog ii ON ii.id = n.input_indicator_id
                """
            )
        ).fetchall()
    )
    for row in _rows(folder, "indicator_input"):
        if tuple(row.values()) not in inputs:
            problems.append(f"indicator_input lacks {tuple(row.values())}")
    return problems


def add_missing_catalog_rows(
    cur: psycopg.Cursor, folder: Path, *, extend_enums: bool = False
) -> dict[str, int]:
    """Insert the catalog rows (and indicator inputs) the target lacks, from the
    snapshot; rows it has are left as they are, except that ``extend_enums``
    appends to an attribute's ``enum_values`` the values the snapshot uses and
    it lacks (``lot.land_use`` = ``industrial``, added by hand in dev)."""
    added = {"attribute_catalog": 0, "indicator_catalog": 0, "indicator_input": 0,
             "enum_values": 0}  # fmt: skip
    if extend_enums:
        for (element_type, key), values in sorted(_text_values(folder).items()):
            cur.execute(
                _query(
                    """
                    UPDATE {s}.attribute_catalog
                    SET enum_values = enum_values || ARRAY(
                        SELECT v FROM unnest(%(values)s::text[]) v
                        WHERE v <> ALL (enum_values) ORDER BY v)
                    WHERE element_type::text = %(element_type)s::text AND key = %(key)s::text
                      AND cardinality(enum_values) > 0
                      AND NOT %(values)s::text[] <@ enum_values
                    RETURNING key
                    """
                ),
                {"values": sorted(values), "element_type": element_type, "key": key},
            )
            if cur.fetchone():
                added["enum_values"] += 1
                logger.info("enum_values of %s.%s extended", element_type, key)
    for row in _rows(folder, "attribute_catalog"):
        cur.execute(
            _query(
                """
                INSERT INTO {s}.attribute_catalog
                    (element_type, key, value_type, enum_values, unit, applies_when, status)
                SELECT %(element_type)s::{s}.element_type, %(key)s,
                       %(value_type)s::{s}.attribute_value_type, %(enum_values)s,
                       %(unit)s, %(applies_when)s::jsonb,
                       %(status)s::{s}.attribute_catalog_status
                WHERE NOT EXISTS (SELECT 1 FROM {s}.attribute_catalog
                                  WHERE element_type::text = %(element_type)s::text AND key = %(key)s::text)
                """
            ),
            row,
        )
        added["attribute_catalog"] += cur.rowcount
    for row in _rows(folder, "indicator_catalog"):
        cur.execute(
            _query(
                """
                INSERT INTO {s}.indicator_catalog
                    (element_type, key, name, unit, value_type, scope, job_code, status, poi_type)
                SELECT %(element_type)s::{s}.element_type, %(key)s, %(name)s, %(unit)s,
                       %(value_type)s::{s}.attribute_value_type,
                       %(scope)s::{s}.indicator_scope, %(job_code)s,
                       %(status)s::{s}.indicator_catalog_status,
                       (SELECT poi_type FROM {s}.poi_catalog WHERE poi_type = %(poi_type)s)
                WHERE NOT EXISTS (SELECT 1 FROM {s}.indicator_catalog
                                  WHERE element_type::text = %(element_type)s::text AND key = %(key)s::text)
                """
            ),
            row,
        )
        added["indicator_catalog"] += cur.rowcount
    for row in _rows(folder, "indicator_input"):
        cur.execute(
            _query(
                """
                INSERT INTO {s}.indicator_input
                    (indicator_id, input_attribute_id, input_indicator_id, external_source)
                SELECT i.id, ia.id, ii.id, %(external_source)s::{s}.indicator_input_source
                FROM {s}.indicator_catalog i
                LEFT JOIN {s}.attribute_catalog ia
                  ON ia.element_type::text = %(attribute_element_type)s::text
                 AND ia.key = %(attribute_key)s::text
                LEFT JOIN {s}.indicator_catalog ii
                  ON ii.element_type::text = %(indicator_element_type)s::text
                 AND ii.key = %(indicator_key)s::text
                WHERE i.element_type::text = %(element_type)s::text AND i.key = %(key)s::text
                  AND NOT EXISTS (
                      SELECT 1 FROM {s}.indicator_input n
                      WHERE n.indicator_id = i.id
                        AND n.input_attribute_id IS NOT DISTINCT FROM ia.id
                        AND n.input_indicator_id IS NOT DISTINCT FROM ii.id
                        AND n.external_source::text IS NOT DISTINCT FROM %(external_source)s::text)
                """
            ),
            row,
        )
        added["indicator_input"] += cur.rowcount
    return added


# ----------------------------------------------------------------------- load


def _batches(folder: Path, name: str) -> Iterator[list[tuple]]:
    for batch in pq.ParquetFile(folder / f"{name}.parquet").iter_batches(BATCH_ROWS):
        yield list(zip(*(column.to_pylist() for column in batch.columns), strict=True))


def _copy(
    cur: psycopg.Cursor, table: str, columns: str, folder: Path, name: str
) -> int:
    """A temporary ``table`` (``columns``, SQL) with the rows of ``name``.parquet."""
    cur.execute(f"CREATE TEMP TABLE {table} ({columns}) ON COMMIT DROP")
    rows = 0
    with cur.copy(f"COPY {table} FROM STDIN") as copy:
        for batch in _batches(folder, name):
            for row in batch:
                copy.write_row(row)
            rows += len(batch)
    return rows


def _write_rows(
    cur: psycopg.Cursor, folder: Path, scenario_id: str, result: dict[str, Any]
) -> None:
    """The snapshot's elements (those the target lacks), state, attribute and
    indicator values, as ``scenario_id``'s rows."""
    params = {"scenario": scenario_id}
    _copy(cur, "snap_elements", "id uuid, type text, parent uuid, ref text",
          folder, "elements")  # fmt: skip
    cur.execute(
        _query(
            """
            SELECT count(*) FROM snap_elements t JOIN {s}.elements e ON e.id = t.id
            WHERE e.type::text <> t.type
            """
        )
    )
    if conflicts := cur.fetchone()[0]:
        raise SnapshotError(f"{conflicts} element ids already exist with another type.")
    cur.execute(
        _query(
            """
            INSERT INTO {s}.elements (id, type, parent_element_id, origin_scenario_id,
                                      source_record_ref)
            SELECT id, type::{s}.element_type, parent, %(scenario)s, ref
            FROM snap_elements
            ON CONFLICT (id) DO NOTHING
            """
        ),
        params,
    )
    result["elements_created"] = cur.rowcount

    result["state"] = _copy(
        cur, "snap_state",
        "element_id uuid, parent uuid, wkb bytea, srid int, deleted boolean",
        folder, "state",
    )  # fmt: skip
    cur.execute(
        _query(
            """
            INSERT INTO {s}.element_state (scenario_id, element_id, geometry,
                                           parent_element_id, deleted_at)
            SELECT %(scenario)s, element_id, ST_SetSRID(ST_GeomFromWKB(wkb), srid),
                   parent, CASE WHEN deleted THEN now() END
            FROM snap_state
            """
        ),
        params,
    )

    expected = _copy(
        cur, "snap_attributes",
        "element_id uuid, element_type text, key text, value_num double precision, "
        "value_text text, value_json jsonb",
        folder, "attributes",
    )  # fmt: skip
    cur.execute(
        _query(
            """
            INSERT INTO {s}.element_state_attribute_value
                (scenario_id, element_id, attribute_id, value_num, value_text, value_json)
            SELECT %(scenario)s, t.element_id, a.id, t.value_num, t.value_text, t.value_json
            FROM snap_attributes t
            JOIN {s}.attribute_catalog a
              ON a.element_type::text = t.element_type AND a.key = t.key
            """
        ),
        params,
    )
    if cur.rowcount != expected:
        raise SnapshotError(
            f"{expected - cur.rowcount} attribute values found no catalog row."
        )
    result["attribute_values"] = expected

    expected = _copy(
        cur, "snap_indicators",
        "element_id uuid, element_type text, key text, value_num double precision, "
        "value_text text",
        folder, "indicators",
    )  # fmt: skip
    cur.execute(
        _query(
            """
            INSERT INTO {s}.element_state_indicator_value
                (scenario_id, element_id, indicator_id, value_num, value_text, computed_at)
            SELECT %(scenario)s, t.element_id, i.id, t.value_num, t.value_text, now()
            FROM snap_indicators t
            JOIN {s}.indicator_catalog i
              ON i.element_type::text = t.element_type AND i.key = t.key
            """
        ),
        params,
    )
    if cur.rowcount != expected:
        raise SnapshotError(
            f"{expected - cur.rowcount} indicator values found no catalog row."
        )
    result["indicator_values"] = expected


def _check_target(
    cur: psycopg.Cursor,
    folder: Path,
    manifest: dict[str, Any],
    result: dict[str, Any],
    *,
    add_missing: bool,
    extend_enums: bool,
    allow_other_revision: bool,
) -> None:
    """The target's Alembic revision and catalogs against the snapshot's."""
    revision = cur.execute(
        _query("SELECT version_num FROM {s}.alembic_version")
    ).fetchone()[0]
    if revision != manifest["alembic_revision"] and not allow_other_revision:
        raise SnapshotError(
            f"Alembic revision {revision} here, {manifest['alembic_revision']} in the snapshot."
        )
    if add_missing or extend_enums:
        result["catalog_added"] = add_missing_catalog_rows(
            cur, folder, extend_enums=extend_enums
        )
    if problems := catalog_differences(cur, folder):
        raise SnapshotError("Catalogs differ:\n- " + "\n- ".join(problems))


def _analyze(conn: psycopg.Connection) -> None:
    """Refresh the planner's statistics of the tables a load writes. Autovacuum
    waits for ~10% of a table to change, and a fork is far less: until then the
    planner does not know the new scenario_id, and the API's overlay and diff
    queries on it take minutes instead of a second."""
    for table in ("elements", "element_state", "element_state_attribute_value",
                  "element_state_indicator_value", "intervention"):  # fmt: skip
        conn.execute(sql.SQL("ANALYZE {}.{}").format(S, sql.Identifier(table)))


def load_baseline(
    dsn: str,
    folder: Path,
    *,
    users: Sequence[tuple[str, str]] = (),
    project_name: str | None = None,
    organization_id: str | None = None,
    add_missing: bool = False,
    extend_enums: bool = False,
    allow_other_revision: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Load the snapshot in ``folder`` as a new project with its baseline, in
    one transaction (rolled back on a dry run).

    ``users`` (email, role) get a role on the project; emails the target lacks
    are skipped. ``project_name`` and ``organization_id`` default to the
    snapshot's. Fails while the
    target's Alembic revision differs from the snapshot's (unless
    ``allow_other_revision``) or its catalogs differ (``catalog_differences``;
    ``add_missing`` adds the rows it lacks first)."""
    manifest = read_manifest(folder)
    if manifest.get("kind", "baseline") != "baseline":
        raise SnapshotError("This snapshot is a fork: load it with load_fork.")
    project = dict(manifest["project"])
    # Organizations have other ids in other databases (prod's Mexicali Org).
    if organization_id:
        project["organization_id"] = organization_id
    result: dict[str, Any] = {"dry_run": dry_run}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        _check_target(
            cur, folder, manifest, result,
            add_missing=add_missing, extend_enums=extend_enums,
            allow_other_revision=allow_other_revision,
        )  # fmt: skip
        if not cur.execute(
            _query("SELECT 1 FROM {s}.organizations WHERE id = %s"),
            (project["organization_id"],),
        ).fetchone():
            raise SnapshotError(
                f"Organization {project['organization_id']} does not exist."
            )

        project_id = cur.execute(
            _query(
                """
                INSERT INTO {s}.projects (organization_id, name, short_name, description,
                                          road_network_uri, baseline_dataset_version)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING id::text
                """
            ),
            (project["organization_id"], project_name or project["name"],
             project["short_name"], project["description"],
             project["road_network_uri"], project["baseline_dataset_version"]),
        ).fetchone()[0]  # fmt: skip
        scenario = manifest["scenario"]
        scenario_id = cur.execute(
            _query(
                "INSERT INTO {s}.scenarios (project_id, name, description) "
                "VALUES (%s, %s, %s) RETURNING id::text"
            ),
            (project_id, scenario["name"], scenario["description"]),
        ).fetchone()[0]
        result |= {"project_id": project_id, "scenario_id": scenario_id}

        result["roles"] = []
        for email, role in users:
            cur.execute(
                _query(
                    """
                    INSERT INTO {s}.roles (user_id, project_id, name)
                    SELECT id, %s, %s::{s}.user_role FROM {s}.users
                    WHERE email = %s AND deleted_at IS NULL
                    """
                ),
                (project_id, role, email),
            )
            if cur.rowcount:
                result["roles"].append(f"{email}:{role}")
            else:
                logger.warning("No user %s: skipped", email)
        for area in manifest["areas"]:
            cur.execute(
                _query(
                    """
                    INSERT INTO {s}.area_of_interest (project_id, name, type, "order", geometry)
                    VALUES (%s, %s, %s::{s}.area_type, %s, ST_GeomFromEWKT(%s))
                    """
                ),
                (
                    project_id,
                    area["name"],
                    area["type"],
                    area["order"],
                    area["geometry"],
                ),
            )

        _write_rows(cur, folder, scenario_id, result)

        # The composites' calibration, as the new project's file (forks read it).
        if manifest["calibration"] is not None:
            source = manifest["calibration"]
            document = calibrations.document(
                calibrations.from_document(source), project_id, scenario_id,
                source.get("element", "blocks"),
            )  # fmt: skip
            text = json.dumps(document, indent=2, sort_keys=True)
            uri = calibrations.calibration_uri(project_id)
            cur.execute(
                _query(
                    "INSERT INTO {s}.scenario_file (scenario_id, kind, uri, content_hash) "
                    "VALUES (%s, %s, %s, %s)"
                ),
                (scenario_id, calibrations.KIND, uri,
                 hashlib.sha256(text.encode()).hexdigest()),
            )  # fmt: skip
            result["calibration_uri"] = uri
            if not dry_run:
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f"{project_id}.json"
                    path.write_text(text, encoding="utf-8")
                    lake.upload(path, uri, overwrite=True)
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
            _analyze(conn)
    return result


def load_fork(
    dsn: str,
    folder: Path,
    baseline_id: str,
    *,
    name: str | None = None,
    add_missing: bool = False,
    extend_enums: bool = False,
    allow_other_revision: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Load the fork snapshot in ``folder`` as a new fork of ``baseline_id``, in
    one transaction (rolled back on a dry run): the target baseline must hold
    the same elements as the fork's source baseline (loaded from its snapshot).
    Checks as ``load_baseline``; the fork's files (its road network) keep their
    URIs."""
    manifest = read_manifest(folder)
    if manifest.get("kind") != "fork":
        raise SnapshotError("This snapshot is a baseline: load it with load_baseline.")
    result: dict[str, Any] = {"dry_run": dry_run}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        _check_target(
            cur, folder, manifest, result,
            add_missing=add_missing, extend_enums=extend_enums,
            allow_other_revision=allow_other_revision,
        )  # fmt: skip
        row = cur.execute(
            _query(
                "SELECT project_id::text, parent_scenario_id FROM {s}.scenarios "
                "WHERE id = %s AND deleted_at IS NULL"
            ),
            (baseline_id,),
        ).fetchone()
        if row is None or row[1] is not None:
            raise SnapshotError(f"{baseline_id} is not a baseline here.")
        scenario = manifest["scenario"]
        scenario_id = cur.execute(
            _query(
                """
                INSERT INTO {s}.scenarios (project_id, parent_scenario_id, name,
                                           description, fork_status)
                VALUES (%s, %s, %s, %s, %s::{s}.fork_status) RETURNING id::text
                """
            ),
            (row[0], baseline_id, name or scenario["name"], scenario["description"],
             scenario["fork_status"]),
        ).fetchone()[0]  # fmt: skip
        result |= {"project_id": row[0], "scenario_id": scenario_id}
        # Every element the fork edits must be in the target: the baseline's, or
        # added by the fork (they travel in elements.parquet).
        _write_rows(cur, folder, scenario_id, result)

        operation = cur.execute(
            """
            SELECT format('%%I.%%I', udt_schema, udt_name) FROM information_schema.columns
            WHERE table_schema = %s AND table_name = 'intervention' AND column_name = 'operation'
            """,
            (SCHEMA,),
        ).fetchone()[0]
        expected = _copy(
            cur, "snap_interventions",
            "element_id uuid, operation text, attribute_delta jsonb, deleted boolean",
            folder, "interventions",
        )  # fmt: skip
        cur.execute(
            _query(
                f"""
                INSERT INTO {{s}}.intervention (scenario_id, element_id, operation,
                                                attribute_delta, deleted_at)
                SELECT %(scenario)s, element_id, operation::{operation}, attribute_delta,
                       CASE WHEN deleted THEN now() END
                FROM snap_interventions
                """
            ),
            {"scenario": scenario_id},
        )
        result["interventions"] = expected
        for file in manifest["files"]:
            cur.execute(
                _query(
                    "INSERT INTO {s}.scenario_file (scenario_id, kind, uri, content_hash) "
                    "VALUES (%s, %s, %s, %s)"
                ),
                (scenario_id, file["kind"], file["uri"], file["content_hash"]),
            )
        result["files"] = [f["kind"] for f in manifest["files"]]
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
            _analyze(conn)
    return result
