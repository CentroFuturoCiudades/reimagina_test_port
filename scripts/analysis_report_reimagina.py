"""Reports on a Reimagina scenario: reads it from Reimagina's database into snapshots
and hands them to analysis_report.py, which knows nothing about Reimagina.

    uv run python scripts/analysis_report_reimagina.py --scenario <uuid> --name Mexicali
    uv run python scripts/analysis_report_reimagina.py --scenario <uuid> --name Mexicali \\
        --dsn postgresql://.../now --compare "Lyra 0.25=postgresql://.../before"

The database is --dsn or REIMAGINA_POSTGRES_DSN; it is only read. Each --compare is the
same scenario in another database. --save-snapshot DIR keeps this version as a snapshot
folder, which analysis_report.py can report on or compare with later, with no database.
The descriptions and units beside each variable come from the plugin's manifest
(--manifest, default lyra.plugin.json).
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import psycopg
from analysis_report import (
    Snapshot,
    add_report_options,
    combine,
    default_out,
    parse_compare,
    report_options,
    write_report,
    write_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = """
SELECT st.element_id::text AS id, e.type::text AS type,
       ST_X(ST_PointOnSurface(st.geometry)) AS lon, ST_Y(ST_PointOnSurface(st.geometry)) AS lat,
       ST_Area(st.geometry::geography) AS area_m2
FROM element_state st JOIN elements e ON e.id = st.element_id
WHERE st.scenario_id = %(s)s AND st.deleted_at IS NULL
"""
GEOMETRIES = """
SELECT st.element_id::text AS id, ST_AsBinary(st.geometry) AS wkb
FROM element_state st
WHERE st.scenario_id = %(s)s AND st.deleted_at IS NULL
"""
ATTRIBUTES = """
SELECT v.element_id::text AS id, a.element_type::text AS type, a.key,
       a.value_type::text AS value_type, v.value_num AS num, v.value_text AS text,
       v.value_json::text AS json
FROM element_state_attribute_value v JOIN attribute_catalog a ON a.id = v.attribute_id
WHERE v.scenario_id = %(s)s
"""
INDICATORS = """
SELECT v.element_id::text AS id, c.element_type::text AS type, c.key,
       c.value_type::text AS value_type, v.value_num AS num, v.value_text AS text,
       NULL AS json
FROM element_state_indicator_value v JOIN indicator_catalog c ON c.id = v.indicator_id
WHERE v.scenario_id = %(s)s
"""
STRUCTURE = {"id", "parent_id", "source_record_ref", "geometry"}


def query(dsn: str, scenario: str, text: str) -> pd.DataFrame:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SET search_path TO reimagina_urbano, public")
        cur.execute(text, {"s": scenario})
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def manifest_meta(path: Path) -> dict[str, dict]:
    """Each variable's description and unit from the plugin's manifest: indicators from
    the metrics' outputs, attributes from the baseline's."""
    meta: dict[str, dict] = {}

    def bare(column):  # a description that only repeats the name says nothing
        return (
            column["description"].strip().lower()
            == column["name"].replace("_", " ").lower()
        )

    for node in json.loads(path.read_text())["nodes"]:
        for output, schema in (node.get("outputs") or {}).items():
            scope = (
                "attribute" if output.startswith("reimagina_baseline") else "indicator"
            )
            for column in schema["columns"]:
                if column["name"] in STRUCTURE:
                    continue
                entry = meta.get(f"{scope}:{column['name']}")
                if entry is None or (entry["bare"] and not bare(column)):
                    meta[f"{scope}:{column['name']}"] = {
                        "description": column["description"], "unit": column["unit"], "bare": bare(column),
                    }  # fmt: skip
    for entry in meta.values():
        entry.pop("bare")
    return meta


def read_scenario(dsn: str, scenario: str, meta: dict | None = None) -> Snapshot:
    """A scenario's elements, attribute and indicator values and shapes, as a snapshot."""
    elements = query(dsn, scenario, ELEMENTS)
    if elements.empty:
        raise SystemExit(f"Scenario {scenario} has no elements in that database.")
    return Snapshot(
        elements=elements,
        attributes=query(dsn, scenario, ATTRIBUTES),
        indicators=query(dsn, scenario, INDICATORS),
        geometries=query(dsn, scenario, GEOMETRIES).set_index("id")["wkb"],
        meta=meta or {},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", required=True, help="Scenario UUID.")
    parser.add_argument("--dsn", default=os.environ.get("REIMAGINA_POSTGRES_DSN"))
    parser.add_argument(
        "--city",
        action="append",
        default=[],
        metavar="LABEL=DSN",
        help="Instead of --dsn: the scenario in each of several databases, combined into "
        "one report; the page offers each LABEL as an area (repeatable).",
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="LABEL=DSN",
        help="The same scenario in another database, to compare with (repeatable).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "lyra.plugin.json",
        help="The plugin manifest the descriptions and units come from.",
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        metavar="DIR",
        help="Also keep this version as a snapshot folder.",
    )
    add_report_options(parser)
    parser.set_defaults(areas_layer="region")
    args = parser.parse_args()
    if not args.dsn and not args.city:
        parser.error("--dsn (or REIMAGINA_POSTGRES_DSN) or --city is required")
    meta = manifest_meta(args.manifest) if args.manifest.exists() else {}
    if args.city:
        snapshot = combine(
            {
                label: read_scenario(dsn, args.scenario, meta)
                for label, dsn in parse_compare(args.city)
            }
        )
    else:
        snapshot = read_scenario(args.dsn, args.scenario, meta)
    if args.save_snapshot:
        write_snapshot(snapshot, args.save_snapshot)
    previous = [
        (label, read_scenario(dsn, args.scenario))
        for label, dsn in parse_compare(args.compare)
    ]
    options = report_options(args)
    options["source"] = options["source"] or f"scenario {args.scenario}"
    write_report(snapshot, default_out(args), previous=previous, **options)


if __name__ == "__main__":
    main()
