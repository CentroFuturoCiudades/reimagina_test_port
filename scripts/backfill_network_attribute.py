"""One-off: write the ``network`` attribute of a baseline's right_of_way elements from the
project's road network H5.

A baseline loaded before ``network`` existed has no edges stored on its streets. Each
street's ``source_record_ref`` names the network nodes it joins (``<lo>-<hi>``, or
``dual:<a>-<b>|<c>-<d>``); the H5 gives their coordinates and the edges' lengths, so the
attribute is written as ``ingestion.streets.network_attribute`` does at load.

    REIMAGINA_POSTGRES_DSN=... uv run python scripts/backfill_network_attribute.py \\
        BASELINE_SCENARIO_ID H5_PATH [--crs EPSG:32611] [--apply]

Without --apply it reports what would be written and rolls back. Only a baseline
(a scenario without parent) is written: a fork reads its baseline's values. Running it
again replaces the values; elements it cannot match keep none.
"""

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import psycopg

from reimagina_test_port.indicators.accessibility.network import read_network
from reimagina_test_port.ingestion.streets import network_attribute
from reimagina_test_port.scenario.source import resolve_dsn

SCHEMA = "reimagina_urbano"

_SCENARIO = f"""
SELECT parent_scenario_id::text FROM {SCHEMA}.scenarios
WHERE id = %s::uuid AND deleted_at IS NULL
"""
_STREETS = f"""
SELECT e.id::text, e.source_record_ref
FROM {SCHEMA}.element_state es
JOIN {SCHEMA}.elements e ON e.id = es.element_id
WHERE es.scenario_id = %s::uuid AND es.deleted_at IS NULL AND e.deleted_at IS NULL
  AND e.type = 'right_of_way'
"""
_CATALOG = f"""
INSERT INTO {SCHEMA}.attribute_catalog (element_type, key, value_type)
VALUES ('right_of_way', 'network', 'json')
ON CONFLICT (element_type, key) DO UPDATE SET status = 'active'
RETURNING id
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenario")
    parser.add_argument("h5", type=Path)
    parser.add_argument("--crs", default="EPSG:32611", help="the H5's CRS (metres)")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    network = read_network(args.h5)
    dsn = resolve_dsn()
    print("Database:", psycopg.conninfo.conninfo_to_dict(dsn).get("host"))
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(_SCENARIO, (args.scenario,))
        row = cur.fetchone()
        if row is None:
            print("The scenario does not exist.")
            return 1
        if row[0] is not None:
            print("Not a baseline: a fork reads its baseline's values.")
            return 1
        cur.execute(_STREETS, (args.scenario,))
        streets = pd.DataFrame(cur.fetchall(), columns=["id", "ref"])
        got = network_attribute(
            streets["ref"], network["nodes"], network["edges"], args.crs
        )
        streets["network"] = got.to_numpy()
        found = streets.dropna(subset=["network"])
        print(
            f"Streets: {len(streets)}, with edges: {len(found)}, "
            f"without: {len(streets) - len(found)}"
        )
        used = set()
        for ref in streets["ref"]:
            parts = ref.removeprefix("dual:").split("|")
            used.update(tuple(sorted(int(n) for n in p.split("-"))) for p in parts)
        edges = network["edges"]
        pairs = set(
            zip(
                edges[["from", "to"]].min(axis=1),
                edges[["from", "to"]].max(axis=1),
                strict=True,
            )
        )
        print(
            f"Edges of the H5: {len(pairs)}, in a street: {len(pairs & used)}, "
            f"in none: {len(pairs - used)}"
        )
        cur.execute(_CATALOG)
        attribute_id = cur.fetchone()[0]
        cur.execute(
            f"DELETE FROM {SCHEMA}.element_state_attribute_value "
            "WHERE scenario_id = %s::uuid AND attribute_id = %s",
            (args.scenario, attribute_id),
        )
        buffer = io.StringIO()
        for element_id, value in zip(found["id"], found["network"], strict=True):
            escaped = value.replace("\\", "\\\\")
            buffer.write(f"{args.scenario}\t{element_id}\t{attribute_id}\t{escaped}\n")
        buffer.seek(0)
        with cur.copy(
            f"COPY {SCHEMA}.element_state_attribute_value "
            "(scenario_id, element_id, attribute_id, value_json) FROM STDIN"
        ) as copy:
            copy.write(buffer.read())
        cur.execute(f"ANALYZE {SCHEMA}.element_state_attribute_value")
        if args.apply:
            conn.commit()
            print(f"Written: {len(found)} values.")
        else:
            conn.rollback()
            print(f"Dry run: {len(found)} values would be written. Rolled back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
