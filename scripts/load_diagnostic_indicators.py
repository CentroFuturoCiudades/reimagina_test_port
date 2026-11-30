"""Write a city's diagnostic block indicators on a baseline, from an external layer.

    uv run python scripts/load_diagnostic_indicators.py <baseline_scenario_id> \
        --gpkg final_indicators.gpkg                     # dry run
    uv run python scripts/load_diagnostic_indicators.py <baseline_scenario_id> \
        --gpkg final_indicators.gpkg --apply             # writes
    uv run python scripts/load_diagnostic_indicators.py <baseline_scenario_id> \
        --source uli --gpkg mexicali_uli_ghsci_results.gpkg [--apply]

The layer (``manzanas`` of ``final_indicators.gpkg``) has no block key: its blocks
are matched to the baseline's by geometry (``ingestion/diagnostic.py``); the ULI
results (``--source uli``) are matched the same way, with their own columns. Then:

1. adds the ``indicator_catalog`` rows of the ``diag_*`` keys on blocks
   (``scope = 'diagnostic'``, ``job_code = 'diagnostic'``) when missing; a key
   already there with another scope stops the load;
2. replaces the baseline's values of the source's keys with the matched blocks' ones
   (a block no longer matched loses its value).

Only the baseline is written: forks read its values (they store only what differs),
and the scenario writer never touches these keys, so no recompute is needed.

Without --apply everything runs in one transaction that is rolled back, and the
report says what the baseline would hold. The database is REIMAGINA_POSTGRES_DSN,
else the local container; its host is logged first.
"""

import argparse
import logging
import os
from urllib.parse import urlparse

LOCAL_DSN = "postgresql://postgres:postgres@localhost:5432/geodb?sslmode=disable"
SCHEMA = "reimagina_urbano"

logger = logging.getLogger("load_diagnostic_indicators")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenario", help="baseline scenario id")
    parser.add_argument(
        "--source",
        choices=["final_indicators", "uli"],
        default="final_indicators",
        help="which columns the layer carries (default final_indicators)",
    )
    parser.add_argument("--gpkg", required=True, help="the source's gpkg")
    parser.add_argument("--layer", default="manzanas")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.5,
        help="share of a baseline block a source block must cover (default 0.5)",
    )
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)
    target = urlparse(os.environ["REIMAGINA_POSTGRES_DSN"])
    logger.info("Database: %s:%s%s", target.hostname, target.port, target.path)

    import geopandas as gpd
    import psycopg
    import shapely

    from reimagina_test_port.ingestion import catalogs, diagnostic
    from reimagina_test_port.scenario.source import resolve_dsn

    indicators = diagnostic.SOURCES[args.source]
    source = diagnostic.read_source(args.gpkg, args.layer, indicators)
    logger.info("Source: %d blocks in %s:%s", len(source), args.gpkg, args.layer)
    keys = [i.key for i in indicators]
    s = SCHEMA
    params = {"scenario": args.scenario, "keys": keys}

    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        row = cur.execute(
            f"SELECT sc.parent_scenario_id, sc.name, p.name "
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
        logger.info(
            "Project %r, baseline %r; forks: %s", row[2], row[1], forks or "none"
        )

        records = cur.execute(
            f"SELECT st.element_id::text, ST_AsBinary(st.geometry) "
            f"FROM {s}.element_state st JOIN {s}.elements e ON e.id = st.element_id "
            "WHERE st.scenario_id = %(scenario)s::uuid AND e.type = 'block' "
            "AND st.deleted_at IS NULL AND e.deleted_at IS NULL "
            "AND st.geometry IS NOT NULL",
            params,
        ).fetchall()
        blocks = gpd.GeoDataFrame(
            {"id": [r[0] for r in records]},
            geometry=shapely.from_wkb([bytes(r[1]) for r in records]),
            crs=4326,
        )
        matched = diagnostic.match(blocks, source, args.min_coverage)
        shared = (matched["source_index"].value_counts() > 1).sum()
        logger.info(
            "Match: %d of %d baseline blocks (%.1f%%), IoU >= 0.9: %d; source blocks "
            "used: %d of %d, %d of them split between baseline blocks",
            len(matched),
            len(blocks),
            100 * len(matched) / max(len(blocks), 1),
            (matched["iou"] >= 0.9).sum(),
            matched["source_index"].nunique(),
            len(source),
            shared,
        )
        table = diagnostic.values(matched, source, indicators)

        # 1. Catalog rows (the same ones a baseline write registers).
        added = catalogs.register_diagnostic(cur)
        catalog = cur.execute(
            f"SELECT key, id, scope::text, value_type::text FROM {s}.indicator_catalog "
            "WHERE element_type = 'block' AND key = ANY(%(keys)s)",
            params,
        ).fetchall()
        wrong = [
            k
            for k, _, scope, kind in catalog
            if (scope, kind) != ("diagnostic", "number")
        ]
        if wrong:
            raise SystemExit(
                f"Keys already in indicator_catalog as non-diagnostic: {wrong}"
            )
        ids = {k: i for k, i, _, _ in catalog}

        # 2. Values: the baseline's rows of these keys are replaced.
        cur.execute(
            f"DELETE FROM {s}.element_state_indicator_value "
            "WHERE scenario_id = %(scenario)s::uuid AND indicator_id = ANY(%(ids)s)",
            {**params, "ids": list(ids.values())},
        )
        removed = cur.rowcount
        with cur.copy(
            f"COPY {s}.element_state_indicator_value "
            "(scenario_id, element_id, indicator_id, value_num, computed_at) "
            "FROM STDIN"
        ) as copy:
            for element_id, key, value in table.itertuples(index=False):
                copy.write_row(
                    (args.scenario, element_id, ids[key], float(value), "now")
                )
        written = len(table)

        summary = cur.execute(
            f"SELECT c.key, count(*), min(v.value_num), max(v.value_num), "
            "sum(v.value_num) "
            f"FROM {s}.element_state_indicator_value v "
            f"JOIN {s}.indicator_catalog c ON c.id = v.indicator_id "
            "WHERE v.scenario_id = %(scenario)s::uuid AND c.key = ANY(%(keys)s) "
            "AND c.element_type = 'block' GROUP BY 1 ORDER BY 1",
            params,
        ).fetchall()
        fork_rows = cur.execute(
            f"SELECT count(*) FROM {s}.element_state_indicator_value v "
            f"JOIN {s}.scenarios sc ON sc.id = v.scenario_id "
            "WHERE sc.parent_scenario_id = %(scenario)s::uuid "
            "AND v.indicator_id = ANY(%(ids)s)",
            {**params, "ids": list(ids.values())},
        ).fetchone()[0]

        logger.info(
            "1. indicator_catalog rows added: %d of %d (both sources)",
            added,
            len(diagnostic.ALL_INDICATORS),
        )
        logger.info("2. Values: %d removed, %d written", removed, written)
        by_column = {i.key: i for i in indicators}
        for key, n, low, high, total in summary:
            column = source[by_column[key].column]
            extra = (
                f"; sum {total:,.1f} (source {column.sum():,.1f})"
                if by_column[key].extensive
                else ""
            )
            logger.info(
                "   %-34s n=%5d  min %.4g  max %.4g (source %.4g..%.4g)%s",
                key,
                n,
                low,
                high,
                column.min(),
                column.max(),
                extra,
            )
        logger.info("   Fork rows of these keys (should be 0): %d", fork_rows)
        if args.apply:
            conn.commit()
            logger.info("Written.")
        else:
            conn.rollback()
            logger.info("Dry run: everything rolled back.")


if __name__ == "__main__":
    main()
