"""Add a city's public transport stops (bus_stop, station) to an existing baseline,
without replacing its other elements.

    uv run python scripts/load_transit_stops.py <baseline_scenario_id>           # dry run
    uv run python scripts/load_transit_stops.py <baseline_scenario_id> --apply   # writes

The stops are ``transit.build`` (ingestion/transit.py: the city's own layer,
``sources.transit_stops``, pooled with OpenStreetMap's, ``sources.osm_transit_stops``),
as ``reimagina_baseline_write`` writes them. Unlike ``baseline_writer.write_baseline``,
which replaces the whole scenario and refuses a baseline with forks, this only
touches the baseline's bus_stop and station rows:

1. adds the ``attribute_catalog`` rows it needs (``source``, ``name``) when missing;
2. creates the elements (ids are stable per city and stop, so a stop already
   written for another project is reused);
3. replaces the baseline's own bus_stop and station state and attribute values
   with these (stops no longer in the sources are removed from the baseline).

Forks store only what differs from their baseline, so they see the stops too.
Indicators are not computed: run ``scripts/compute_indicators.py`` on the baseline
(and on each fork) afterwards.

Without --apply everything runs in one transaction that is rolled back, and the
report says what the baseline would hold. The database is REIMAGINA_POSTGRES_DSN,
else the local container; its host is logged first. The lake needs ``az login``.
"""

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DSN = "postgresql://postgres:postgres@localhost:5432/geodb?sslmode=disable"
SCHEMA = "reimagina_urbano"
TYPES = ("bus_stop", "station")

logger = logging.getLogger("load_transit_stops")

# Stop rows of the baseline not among the new stops: removed first.
_STALE = """
    SELECT s.element_id FROM {schema}.element_state s
    JOIN {schema}.elements e ON e.id = s.element_id
    WHERE s.scenario_id = %(scenario)s::uuid AND e.type::text = ANY(%(types)s)
      AND NOT EXISTS (SELECT 1 FROM stops n WHERE n.id = s.element_id)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenario", help="baseline scenario id")
    parser.add_argument("--city", default="mexicali")
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)
    target = urlparse(os.environ["REIMAGINA_POSTGRES_DSN"])
    logger.info("Database: %s:%s%s", target.hostname, target.port, target.path)

    import psycopg
    import shapely

    from reimagina_test_port.ingestion import catalogs, transit
    from reimagina_test_port.ingestion.baseline_writer import _encode
    from reimagina_test_port.ingestion.cities import CITIES
    from reimagina_test_port.scenario import contract
    from reimagina_test_port.scenario.source import resolve_dsn

    stops = transit.build(CITIES[args.city], ROOT / ".cache/transit" / args.city)
    logger.info(
        "Stops built: %d %s",
        len(stops),
        stops.groupby(["source", "element_type"]).size().to_dict(),
    )
    present = [t for t in TYPES if (stops["element_type"] == t).any()]
    attributes = {t: dict(transit.TRANSIT_ATTRIBUTES) for t in present}
    required = {(t, k): kind for t, cols in attributes.items() for k, kind in cols.items()}
    params = {"scenario": args.scenario, "types": list(TYPES)}
    s = SCHEMA

    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        row = cur.execute(
            f"SELECT sc.parent_scenario_id, sc.name, p.name, sc.project_id::text "
            f"FROM {s}.scenarios sc JOIN {s}.projects p ON p.id = sc.project_id "
            "WHERE sc.id = %s::uuid AND sc.deleted_at IS NULL",
            (args.scenario,),
        ).fetchone()
        if row is None:
            raise SystemExit(f"Scenario {args.scenario} does not exist.")
        if row[0] is not None:
            raise SystemExit(f"Scenario {args.scenario} is a fork, not a baseline.")
        forks = cur.execute(
            f"SELECT id::text, name FROM {s}.scenarios "
            "WHERE parent_scenario_id = %s::uuid AND deleted_at IS NULL",
            (args.scenario,),
        ).fetchall()
        logger.info("Project %r, baseline %r; forks: %s", row[2], row[1], forks or "none")

        before = dict(
            cur.execute(
                f"SELECT e.type::text, count(*) FROM {s}.element_state st "
                f"JOIN {s}.elements e ON e.id = st.element_id "
                "WHERE st.scenario_id = %(scenario)s::uuid AND st.deleted_at IS NULL "
                "GROUP BY 1",
                params,
            ).fetchall()
        )

        added = catalogs.upsert(cur, attributes)
        ids = contract.check(cur, "attribute_catalog", required, {})

        cur.execute(
            "CREATE TEMP TABLE stops (id uuid PRIMARY KEY, type text, ref text, "
            "wkb bytea) ON COMMIT DROP"
        )
        cur.execute(
            "CREATE TEMP TABLE stop_values (element_id uuid, attribute_id integer, "
            "value_num double precision, value_text text, value_json jsonb) "
            "ON COMMIT DROP"
        )
        with cur.copy("COPY stops (id, type, ref, wkb) FROM STDIN") as copy:
            for row_ in zip(
                stops["id"],
                stops["element_type"],
                stops["source_record_ref"],
                shapely.to_wkb(stops.geometry.to_numpy()),
                strict=True,
            ):
                copy.write_row(row_)
        values = 0
        with cur.copy(
            "COPY stop_values (element_id, attribute_id, value_num, value_text, "
            "value_json) FROM STDIN"
        ) as copy:
            for element_type in present:
                table = stops[stops["element_type"] == element_type]
                for key in transit.TRANSIT_ATTRIBUTES:
                    attribute_id, value_type = ids[(element_type, key)]
                    for identifier, value in zip(table["id"], table[key], strict=True):
                        encoded = _encode(value, value_type)
                        if any(part is not None for part in encoded):
                            copy.write_row((identifier, attribute_id, *encoded))
                            values += 1

        cur.execute(
            f"INSERT INTO {s}.elements (id, type, parent_element_id, "
            "origin_scenario_id, source_record_ref) "
            f"SELECT id, type::{s}.element_type, NULL, %(scenario)s::uuid, ref "
            "FROM stops ON CONFLICT (id) DO NOTHING",
            params,
        )
        created = cur.rowcount
        conflicts = cur.execute(
            f"SELECT count(*) FROM stops n JOIN {s}.elements e ON e.id = n.id "
            "WHERE e.type::text <> n.type"
        ).fetchone()[0]
        if conflicts:
            raise SystemExit(f"{conflicts} stop ids already exist with another type.")

        stale = _STALE.format(schema=s)
        for table in ("element_state_indicator_value", "element_state_attribute_value"):
            cur.execute(
                f"DELETE FROM {s}.{table} WHERE scenario_id = %(scenario)s::uuid "
                f"AND element_id IN ({stale})",
                params,
            )
        cur.execute(
            f"DELETE FROM {s}.element_state WHERE scenario_id = %(scenario)s::uuid "
            f"AND element_id IN ({stale})",
            params,
        )
        removed = cur.rowcount
        cur.execute(
            f"DELETE FROM {s}.element_state_attribute_value "
            "WHERE scenario_id = %(scenario)s::uuid "
            "AND element_id IN (SELECT id FROM stops)",
            params,
        )
        cur.execute(
            f"INSERT INTO {s}.element_state (scenario_id, element_id, "
            "parent_element_id, geometry) "
            "SELECT %(scenario)s::uuid, id, NULL, ST_SetSRID(ST_GeomFromWKB(wkb), 4326) "
            "FROM stops ON CONFLICT (scenario_id, element_id) DO UPDATE "
            "SET parent_element_id = NULL, geometry = EXCLUDED.geometry, "
            "deleted_at = NULL",
            params,
        )
        cur.execute(
            f"INSERT INTO {s}.element_state_attribute_value (scenario_id, element_id, "
            "attribute_id, value_num, value_text, value_json) "
            "SELECT %(scenario)s::uuid, element_id, attribute_id, value_num, "
            "value_text, value_json FROM stop_values",
            params,
        )

        after = dict(
            cur.execute(
                f"SELECT e.type::text, count(*) FROM {s}.element_state st "
                f"JOIN {s}.elements e ON e.id = st.element_id "
                "WHERE st.scenario_id = %(scenario)s::uuid AND st.deleted_at IS NULL "
                "GROUP BY 1",
                params,
            ).fetchall()
        )
        # Where the stops fall: inside the baseline's blocks' extent, and the
        # distance to the nearest lot of the baseline.
        placement = cur.execute(
            f"""
            WITH extent AS (
                SELECT ST_SetSRID(ST_Extent(st.geometry)::geometry, 4326) AS box
                FROM {s}.element_state st JOIN {s}.elements e ON e.id = st.element_id
                WHERE st.scenario_id = %(scenario)s::uuid AND e.type = 'block'
                  AND st.deleted_at IS NULL
            ), near AS (
                -- Nearest lot within ~1 km (NULL when none).
                SELECT n.id, n.type, (
                    SELECT min(ST_Distance(st.geometry::geography,
                                           ST_GeomFromWKB(n.wkb, 4326)::geography))
                    FROM {s}.element_state st
                    JOIN {s}.elements e ON e.id = st.element_id
                    WHERE st.scenario_id = %(scenario)s::uuid AND e.type = 'lot'
                      AND st.deleted_at IS NULL
                      AND st.geometry && ST_Expand(ST_GeomFromWKB(n.wkb, 4326), 0.01)
                ) AS d,
                ST_Within(ST_GeomFromWKB(n.wkb, 4326), (SELECT box FROM extent)) AS inside
                FROM stops n
            )
            SELECT count(*) FILTER (WHERE inside), count(*) FILTER (WHERE NOT inside),
                   round(percentile_cont(0.5) WITHIN GROUP (ORDER BY d)::numeric, 1),
                   round(max(d)::numeric, 1),
                   count(*) FILTER (WHERE d IS NULL OR d > 300)
            FROM near
            """,
            params,
        ).fetchone()
        fork_overrides = cur.execute(
            f"SELECT count(*) FROM {s}.element_state st JOIN {s}.scenarios sc "
            "ON sc.id = st.scenario_id WHERE sc.parent_scenario_id = %(scenario)s::uuid "
            "AND st.element_id IN (SELECT id FROM stops)",
            params,
        ).fetchone()[0]

        logger.info("1. attribute_catalog rows added: %s", added)
        logger.info(
            "2. Elements: %d stops, %d new, %d reused", len(stops), created,
            len(stops) - created,
        )
        logger.info(
            "3. Baseline stops removed (no longer in the sources): %d; attribute "
            "values written: %d", removed, values,
        )
        logger.info(
            "   Baseline bus_stop/station: before %s, after %s",
            {t: before.get(t, 0) for t in TYPES},
            {t: after.get(t, 0) for t in TYPES},
        )
        changed = {t: (before.get(t, 0), n) for t, n in after.items()
                   if t not in TYPES and before.get(t, 0) != n}
        logger.info("   Other types changed: %s", changed or "none")
        logger.info(
            "   Placement: %d inside the blocks' extent, %d outside; nearest lot "
            "median %s m, max %s m, %d with no lot within 300 m",
            *placement,
        )
        logger.info("   Fork rows over these stops: %d", fork_overrides)
        if args.apply:
            conn.commit()
            logger.info(
                "Written. Next: scripts/compute_indicators.py %s (and each fork: %s)",
                args.scenario, [f[0] for f in forks] or "none",
            )
        else:
            conn.rollback()
            logger.info("Dry run: everything rolled back.")


if __name__ == "__main__":
    main()
