"""Load the master plan as a scenario (fork) of a project already loaded from a base
folder: what the plan folder changes, written over the project's baseline.

    uv run python scripts/load_plan_scenario.py                  # dry run
    uv run python scripts/load_plan_scenario.py --apply          # writes

--base is the folder the project's baseline was loaded from
(``mexicali_actualizado/``) and --plan the same city with the plan merged in
(``mexicali_actualizado_plan_maestro/``, built from --base: same ids for what it
keeps). Element by element, as the API's interventions store a fork's edits:

- in --base only: hidden in the fork (a copy of its baseline state with
  ``deleted_at``, as the API's delete of an inherited element);
- in --plan only: added (``elements`` row, state and attribute values; an
  ``add`` intervention). Ids that already exist (the plan project's elements)
  are reused, as the baseline writer reuses them;
- in both, with another geometry, parent or attribute value: the fork's own state
  and the changed attribute values (an all-NULL row when a value is gone); an
  ``edit`` intervention with the changed attributes.

The fork also gets the plan's road network: a ``scenario_file`` row of kind
``road_network`` with the H5 of --plan's ``resumen_calles.json`` (or --h5-uri),
which ``scenario.source.read_road_network_uri`` prefers over the project's. Then
its indicators are computed (``reimagina_scenario_write``; --skip-indicators to
leave it for later).

A fork with --name that already exists is refused unless --replace, which first
removes all of its rows (its edits in the web included). Without --apply
everything runs and is rolled back. The database is REIMAGINA_POSTGRES_DSN, else
the local Docker container; its host and database are logged first.
"""

import argparse
import json
import logging
import math
import multiprocessing
import os
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from load_mexicali_plan_maestro import (
    CITY,
    FILES,
    LOCAL_DSN,
    PLUGIN,
    ROOT,
    SCHEMA,
    land_uses,
    read_tables,
)
from new_project import run

PROJECT = "Mexicali actualizado"
NAME = "Plan maestro"
DESCRIPTION = (
    "Mexicali actualizado con el plan maestro integrado (lotes, manzanas, "
    "equipamientos, comercios y calles del plan); red vial combinada."
)

logger = logging.getLogger("load_plan_scenario")


def encoded(value: object, kind: str) -> tuple:
    """The value as the database stores it (``baseline_writer._encode``)."""
    from reimagina_test_port.ingestion.baseline_writer import _encode

    return _encode(value, kind)


def json_safe(value: object) -> object:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def diff(
    base: dict[str, gpd.GeoDataFrame],
    plan: dict[str, gpd.GeoDataFrame],
    attributes: dict[str, dict[str, str]],
) -> dict[str, dict]:
    """Per element type: ``removed`` ids, ``added`` rows and ``changed`` rows with
    their changed attribute keys."""
    result = {}
    for element_type in FILES:
        b = base[element_type].set_index("id")
        p = plan[element_type].set_index("id")
        removed = sorted(set(b.index) - set(p.index))
        added = p.loc[sorted(set(p.index) - set(b.index))]
        common = sorted(set(b.index) & set(p.index))
        bc, pc = b.loc[common], p.loc[common]
        moved = ~shapely.equals_exact(
            bc.geometry.to_numpy(), pc.geometry.to_numpy(), 1e-9
        ) | (
            bc["parent_id"].fillna("").to_numpy()
            != pc["parent_id"].fillna("").to_numpy()
        )
        keys = attributes[element_type]
        changed_keys: dict[str, list[str]] = {}
        for key, kind in keys.items():
            before = [encoded(v, kind) for v in bc[key]]
            after = [encoded(v, kind) for v in pc[key]]
            for i, x, y in zip(common, before, after, strict=True):
                if x != y and not (kind == "number" and _close(x[0], y[0])):
                    changed_keys.setdefault(i, []).append(key)
        changed_ids = sorted(set(pd.Index(common)[moved]) | set(changed_keys))
        result[element_type] = {
            "removed": removed,
            "added": added,
            "changed": pc.loc[changed_ids],
            "changed_keys": {i: changed_keys.get(i, []) for i in changed_ids},
        }
    return result


def _close(x: float | None, y: float | None) -> bool:
    return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-9)


def write_fork(
    cur,
    project: str,
    baseline: str,
    args: argparse.Namespace,
    changes: dict[str, dict],
    attributes: dict[str, dict[str, str]],
) -> tuple[str, dict]:
    """Create (or replace) the fork and write ``changes``; returns its id and counts."""
    from psycopg import sql

    from reimagina_test_port.scenario import contract

    t = {
        n: sql.Identifier(SCHEMA, n)
        for n in (
            "scenarios",
            "elements",
            "element_state",
            "element_state_attribute_value",
            "element_state_indicator_value",
            "intervention",
            "scenario_file",
        )
    }
    row = cur.execute(
        sql.SQL(
            "SELECT id::text FROM {scenarios} WHERE project_id = %s::uuid "
            "AND parent_scenario_id = %s::uuid AND name = %s AND deleted_at IS NULL"
        ).format(**t),
        (project, baseline, args.name),
    ).fetchone()
    if row and not args.replace:
        raise SystemExit(
            f"1. Fork {args.name!r} exists ({row[0]}): pass --replace to rewrite it "
            "(its edits in the web are lost)."
        )
    if row:
        fork = row[0]
        for table in (
            "element_state_indicator_value",
            "element_state_attribute_value",
            "intervention",
            "element_state",
            "scenario_file",
        ):
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE scenario_id = %s::uuid").format(t[table]),
                (fork,),
            )
        cur.execute(
            sql.SQL(
                "DELETE FROM {elements} WHERE origin_scenario_id = %s::uuid"
            ).format(**t),
            (fork,),
        )
        cur.execute(
            sql.SQL(
                "UPDATE {scenarios} SET description = %s, updated_at = now() "
                "WHERE id = %s::uuid"
            ).format(**t),
            (args.description, fork),
        )
        logger.info("1. Fork %r exists: %s, its rows removed", args.name, fork)
    else:
        fork = cur.execute(
            sql.SQL(
                "INSERT INTO {scenarios} (project_id, parent_scenario_id, name, "
                "description, fork_status) VALUES (%s::uuid, %s::uuid, %s, %s, "
                "'ready') RETURNING id::text"
            ).format(**t),
            (project, baseline, args.name, args.description),
        ).fetchone()[0]
        logger.info("1. Fork created: %s", fork)

    required = {
        (e, k): kind for e, columns in attributes.items() for k, kind in columns.items()
    }
    enums = {
        (e, k): {str(v) for v in changes[e]["added"][k].dropna().unique()}
        | {str(v) for v in changes[e]["changed"][k].dropna().unique()}
        for (e, k), kind in required.items()
        if kind == "text"
    }
    ids = contract.check(cur, "attribute_catalog", required, enums)

    cur.execute(
        "CREATE TEMP TABLE fork_elements (id uuid PRIMARY KEY, type text, "
        "parent uuid, ref text, wkb bytea, op text) ON COMMIT DROP"
    )
    cur.execute(
        "CREATE TEMP TABLE fork_attributes (element_id uuid, attribute_id integer, "
        "value_num double precision, value_text text, value_json jsonb) ON COMMIT DROP"
    )
    cur.execute(
        "CREATE TEMP TABLE fork_interventions (element_id uuid, operation text, "
        "delta jsonb) ON COMMIT DROP"
    )
    counts: dict[str, dict[str, int]] = {}
    element_rows, attribute_rows, intervention_rows = [], [], []
    for element_type, change in changes.items():
        keys = attributes[element_type]
        for op, table in (("add", change["added"]), ("edit", change["changed"])):
            wkbs = shapely.to_wkb(table.geometry.to_numpy())
            for (i, r), wkb in zip(table.iterrows(), wkbs, strict=True):
                element_rows.append(
                    (i, element_type, r["parent_id"], r["source_record_ref"], wkb, op)
                )
                written = keys if op == "add" else change["changed_keys"][i]
                delta = {}
                for key in written:
                    attribute_id, value_type = ids[(element_type, key)]
                    value = encoded(r[key], value_type)
                    if op == "add" and all(v is None for v in value):
                        continue
                    attribute_rows.append((i, attribute_id, *value))
                    delta[key] = json_safe(r[key])
                intervention_rows.append((i, op, json.dumps(delta, default=str)))
        element_rows += [
            (i, element_type, None, None, None, "delete") for i in change["removed"]
        ]
        counts[element_type] = {
            "added": len(change["added"]),
            "changed": len(change["changed"]),
            "removed": len(change["removed"]),
        }
    for statement, rows in (
        (
            "COPY fork_elements (id, type, parent, ref, wkb, op) FROM STDIN",
            element_rows,
        ),
        (
            (
                "COPY fork_attributes (element_id, attribute_id, value_num, "
                "value_text, value_json) FROM STDIN"
            ),
            attribute_rows,
        ),
        (
            "COPY fork_interventions (element_id, operation, delta) FROM STDIN",
            intervention_rows,
        ),
    ):
        with cur.copy(statement) as copy:
            for row in rows:
                copy.write_row(row)
    cur.execute("ANALYZE fork_elements")
    p = {"fork": fork, "baseline": baseline}
    cur.execute(
        sql.SQL(
            "INSERT INTO {elements} (id, type, parent_element_id, origin_scenario_id, "
            "source_record_ref) SELECT id, type::{schema}.element_type, parent, "
            "%(fork)s::uuid, ref FROM fork_elements WHERE op = 'add' "
            "ON CONFLICT (id) DO NOTHING"
        ).format(schema=sql.Identifier(SCHEMA), **t),
        p,
    )
    created = cur.rowcount
    conflicts = cur.execute(
        sql.SQL(
            "SELECT count(*) FROM fork_elements f JOIN {elements} e ON e.id = f.id "
            "WHERE e.type::text <> f.type"
        ).format(**t)
    ).fetchone()[0]
    if conflicts:
        raise SystemExit(f"1. {conflicts} element ids exist with another type")
    # Added and edited: the fork's own state. Removed: its baseline state, hidden.
    cur.execute(
        sql.SQL(
            "INSERT INTO {element_state} (scenario_id, element_id, parent_element_id, "
            "geometry) SELECT %(fork)s::uuid, id, parent, "
            "ST_SetSRID(ST_GeomFromWKB(wkb), 4326) FROM fork_elements "
            "WHERE op IN ('add', 'edit')"
        ).format(**t),
        p,
    )
    cur.execute(
        sql.SQL(
            "INSERT INTO {element_state} (scenario_id, element_id, parent_element_id, "
            "geometry, deleted_at) SELECT %(fork)s::uuid, b.element_id, "
            "b.parent_element_id, b.geometry, now() FROM {element_state} b "
            "JOIN fork_elements f ON f.id = b.element_id AND f.op = 'delete' "
            "WHERE b.scenario_id = %(baseline)s::uuid AND b.deleted_at IS NULL"
        ).format(**t),
        p,
    )
    hidden = cur.rowcount
    missing = sum(len(c["removed"]) for c in changes.values()) - hidden
    if missing:
        raise SystemExit(
            f"1. {missing} elements to remove are not in the baseline: "
            "is --base the folder the project was loaded from?"
        )
    absent = cur.execute(
        sql.SQL(
            "SELECT count(*) FROM fork_elements f WHERE f.op = 'edit' AND NOT EXISTS "
            "(SELECT 1 FROM {element_state} b WHERE b.scenario_id = %(baseline)s::uuid "
            "AND b.element_id = f.id AND b.deleted_at IS NULL)"
        ).format(**t),
        p,
    ).fetchone()[0]
    if absent:
        raise SystemExit(f"1. {absent} elements to edit are not in the baseline")
    cur.execute(
        sql.SQL(
            "INSERT INTO {element_state_attribute_value} (scenario_id, element_id, "
            "attribute_id, value_num, value_text, value_json) SELECT %(fork)s::uuid, "
            "element_id, attribute_id, value_num, value_text, value_json "
            "FROM fork_attributes"
        ).format(**t),
        p,
    )
    values = cur.rowcount
    cur.execute(
        sql.SQL(
            "INSERT INTO {intervention} (scenario_id, element_id, operation, "
            "attribute_delta) SELECT %(fork)s::uuid, element_id, operation, delta "
            "FROM fork_interventions"
        ).format(**t),
        p,
    )
    cur.execute(
        sql.SQL(
            "INSERT INTO {scenario_file} (scenario_id, kind, uri) "
            "VALUES (%(fork)s::uuid, 'road_network', %(uri)s) "
            "ON CONFLICT (scenario_id, kind) DO UPDATE SET uri = EXCLUDED.uri, "
            "updated_at = now()"
        ).format(**t),
        p | {"uri": args.h5_uri},
    )
    return fork, {
        "by_type": counts,
        "elements_created": created,
        "hidden": hidden,
        "attribute_values": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    parser.add_argument("--base", type=Path, default=PLUGIN / "mexicali_actualizado")
    parser.add_argument(
        "--plan", type=Path, default=PLUGIN / "mexicali_actualizado_plan_maestro"
    )
    parser.add_argument(
        "--plan-ids", type=Path, default=PLUGIN / "plan_maestro",
        help="the master plan's own folder (source_record_ref origin)",
    )  # fmt: skip
    parser.add_argument("--project", default=PROJECT, help="default: %(default)s")
    parser.add_argument("--name", default=NAME, help="fork name (default: %(default)s)")
    parser.add_argument("--description", default=DESCRIPTION)
    parser.add_argument("--h5-uri", help="default: --plan's resumen_calles.json")
    parser.add_argument("--organization-id")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--skip-indicators", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs", "rasterio", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.platform == "darwin":
        multiprocessing.set_start_method("fork", force=True)
        os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)
    from urllib.parse import urlparse

    target = urlparse(os.environ["REIMAGINA_POSTGRES_DSN"])
    logger.info("Database: %s:%s%s", target.hostname, target.port, target.path)

    import psycopg
    from load_mexicali_plan_maestro import find, organization

    from reimagina_test_port.common import lake
    from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES
    from reimagina_test_port.scenario.source import resolve_dsn

    args.h5_uri = (
        args.h5_uri
        or json.loads((args.plan / "resumen_calles.json").read_text())["h5"]["lake_uri"]
    )
    if not lake.exists(args.h5_uri):
        raise SystemExit(f"0. {args.h5_uri} is not in the lake")
    logger.info("0. Plan H5 in the lake: %s", args.h5_uri)

    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        allowed = land_uses(cur)
        org = organization(cur, args.organization_id)
        found = find(cur, org, args.project)
    if not found or not found[1]:
        raise SystemExit(f"0. Project {args.project!r} or its baseline not found")
    project, baseline = found
    logger.info("0. Project %s, baseline %s", project, baseline)

    base = read_tables(args.base, args.plan_ids, allowed)
    plan = read_tables(args.plan, args.plan_ids, allowed)
    attributes = {t: BASELINE_ATTRIBUTES[t] for t in FILES}
    changes = diff(base, plan, attributes)
    for element_type, change in changes.items():
        logger.info(
            "0. %s: %d added, %d changed, %d removed",
            element_type,
            len(change["added"]),
            len(change["changed"]),
            len(change["removed"]),
        )

    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        fork, counts = write_fork(cur, project, baseline, args, changes, attributes)
        if args.apply:
            conn.commit()
        else:
            conn.rollback()
    logger.info("1. %s: %s", "Written" if args.apply else "Dry run", counts)
    if not args.apply:
        logger.info("Dry run: everything rolled back.")
        return
    if args.skip_indicators:
        logger.info("2. Skipped: reimagina_scenario_write with scenario_id %s", fork)
    else:
        logger.info("2. Indicators")
        run(
            "reimagina_scenario_write",
            {"scenario_id": fork},
            ROOT / ".cache/baseline" / CITY,
        )
    logger.info("Done: project %s, fork %s", project, fork)


if __name__ == "__main__":
    main()
