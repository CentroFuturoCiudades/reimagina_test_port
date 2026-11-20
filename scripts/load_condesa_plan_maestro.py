"""Load ``mexicali_condesa_plan_maestro`` into the local Reimagina database.

    uv run python scripts/load_condesa_plan_maestro.py                  # dry run
    uv run python scripts/load_condesa_plan_maestro.py --apply          # writes

The folder (blocks, lots, amenities, establishments .parquet, EPSG:4326) is the
master plan already integrated into Mexicali and cropped to Condesa. It is written
with ``baseline_writer.write_baseline``, the same writer the pipeline uses, into
the baseline of a project that is created (or reused) by name.

Lots with a land_use the catalog lacks (industrial) load without it.

Not loaded: ``road_segments`` and ``intersections`` (raw streets, not the
``right_of_way`` elements the writer takes; those come from the street network
pipeline) and ``blocks.geojson`` (a copy of blocks.parquet).

Without ``--apply`` everything runs in a transaction that is rolled back, except
the project and its baseline, which a dry run only reports. The database is
REIMAGINA_POSTGRES_DSN, else the local container (postgres/postgres on
localhost:5432/geodb).
"""

import argparse
import logging
import os
from pathlib import Path

import geopandas as gpd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "data/share/lyra/plugins/reimagina-test-port/mexicali_condesa_plan_maestro"
)
LOCAL_DSN = "postgresql://postgres:postgres@localhost:5432/geodb?sslmode=disable"
SCHEMA = "reimagina_urbano"

# lot.land_use values of the database's attribute_catalog.
LAND_USES = {"single_family", "multifamily", "mixed_use", "amenity", "commerce", "office"}

logger = logging.getLogger("load_condesa_plan_maestro")


def read(name: str) -> gpd.GeoDataFrame:
    table = gpd.read_parquet(DATA / f"{name}.parquet").to_crs(4326)
    table["id"] = table["id"].astype(str)
    table["parent_id"] = table["parent_id"].astype(object).where(
        table["parent_id"].notna(), None
    )
    table["source_record_ref"] = "plan_maestro:" + table["id"]
    return table


def drop_orphans(tables: dict[str, gpd.GeoDataFrame]) -> None:
    """Remove lots whose block is not in the crop, then the points of those lots
    (the crop keeps what touches Condesa's polygon, so a few blocks fall out)."""
    for name, parent in (
        ("lot", "block"),
        ("amenity", "lot"),
        ("establishment", "lot"),
    ):
        table = tables[name]
        keep = table["parent_id"].isin(set(tables[parent]["id"]))
        if not keep.all():
            logger.warning(
                "%d %ss dropped: their %s is not in the data",
                int((~keep).sum()),
                name,
                parent,
            )
            tables[name] = table[keep].copy()


def check(tables: dict[str, gpd.GeoDataFrame]) -> None:
    """Ids unique and geometries present, the invariants the database needs."""
    ids = [i for t in tables.values() for i in t["id"]]
    problems = []
    if len(set(ids)) != len(ids):
        problems.append("repeated ids")
    if any(t.geometry.isna().any() or t.geometry.is_empty.any() for t in tables.values()):
        problems.append("empty geometries")
    if problems:
        raise SystemExit("Data: " + ", ".join(problems))


def project_baseline(dsn: str, name: str, organization: str | None) -> tuple[str, str]:
    """Ids of the project called ``name`` and of its baseline; created if missing."""
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        row = cur.execute(
            f"SELECT id::text, organization_id::text FROM {SCHEMA}.projects "
            "WHERE name = %s AND deleted_at IS NULL",
            (name,),
        ).fetchone()
        if row:
            project = row[0]
        else:
            if organization is None:
                organization = cur.execute(
                    f"SELECT organization_id::text FROM {SCHEMA}.projects "
                    "WHERE deleted_at IS NULL ORDER BY created_at LIMIT 1"
                ).fetchone()[0]
            project = cur.execute(
                f"INSERT INTO {SCHEMA}.projects (organization_id, name, short_name, "
                "description) VALUES (%s::uuid, %s, %s, %s) RETURNING id::text",
                (
                    organization,
                    name,
                    name.strip().lower().replace(" ", "_"),
                    "Plan maestro integrado en Mexicali, recortado a Condesa.",
                ),
            ).fetchone()[0]
            logger.info("Project created: %s", project)
        row = cur.execute(
            f"SELECT id::text FROM {SCHEMA}.scenarios WHERE project_id = %s::uuid "
            "AND parent_scenario_id IS NULL AND deleted_at IS NULL",
            (project,),
        ).fetchone()
        if row:
            baseline = row[0]
        else:
            baseline = cur.execute(
                f"INSERT INTO {SCHEMA}.scenarios (project_id, name) "
                "VALUES (%s::uuid, 'Base plan maestro') RETURNING id::text",
                (project,),
            ).fetchone()[0]
            logger.info("Baseline created: %s", baseline)
        conn.commit()
    return project, baseline


def copy_areas(dsn: str, project: str, source_name: str) -> int:
    """Areas of interest of the project called ``source_name`` that ``project``
    lacks, by name (the web scopes its queries to them). Returns how many."""
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO {SCHEMA}.area_of_interest (project_id, name, type, \"order\", "
            "geometry) SELECT %s::uuid, a.name, a.type, a.\"order\", a.geometry "
            f"FROM {SCHEMA}.area_of_interest a JOIN {SCHEMA}.projects p "
            "ON p.id = a.project_id WHERE p.name = %s AND p.deleted_at IS NULL "
            "AND a.deleted_at IS NULL AND NOT EXISTS (SELECT 1 FROM "
            f"{SCHEMA}.area_of_interest b WHERE b.project_id = %s::uuid "
            "AND b.name = a.name AND b.deleted_at IS NULL)",
            (project, source_name, project),
        )
        added = cur.rowcount
        conn.commit()
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true", help="commit (default: dry run)")
    parser.add_argument("--project", default="Mexicali Condesa plan maestro")
    parser.add_argument(
        "--areas-from",
        default="Mexicali plan maestro",
        help="project whose areas of interest are copied (default: %(default)s)",
    )
    parser.add_argument("--organization-id", help="default: the first project's")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)

    # Imported after the DSN is set; the writer reads it when it connects.
    from reimagina_test_port.ingestion.baseline_writer import write_baseline
    from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES
    from reimagina_test_port.scenario.source import resolve_dsn

    tables = {
        "block": read("blocks"),
        "lot": read("lots"),
        "amenity": read("amenities"),
        "establishment": read("establishments"),
    }
    # The writer takes every attribute column of the baseline; the plan lacks some
    # (commerce_type, tree_coverage...): they stay empty.
    for element_type, table in tables.items():
        for column in BASELINE_ATTRIBUTES[element_type]:
            if column not in table:
                table[column] = None
    # The database's land_use catalog has no "industrial": those lots keep their
    # geometry and other attributes, without land use.
    lots = tables["lot"]
    known = lots["land_use"].isin(LAND_USES) | lots["land_use"].isna()
    if not known.all():
        logger.warning(
            "%d lots with land_use %s left without it",
            int((~known).sum()),
            sorted(lots.loc[~known, "land_use"].unique()),
        )
        lots["land_use"] = lots["land_use"].where(known, None)
    est = tables["establishment"]
    est["scian_sector"] = est["scian_code"].astype("string").str[:2]
    drop_orphans(tables)
    check(tables)
    logger.info({t: len(table) for t, table in tables.items()})

    dsn = resolve_dsn()
    if args.apply:
        project, baseline = project_baseline(dsn, args.project, args.organization_id)
        logger.info("Areas of interest added: %d", copy_areas(dsn, project, args.areas_from))
    else:
        with psycopg.connect(dsn) as conn:
            row = conn.execute(
                f"SELECT s.project_id::text, s.id::text FROM {SCHEMA}.scenarios s "
                f"JOIN {SCHEMA}.projects p ON p.id = s.project_id WHERE p.name = %s "
                "AND p.deleted_at IS NULL AND s.parent_scenario_id IS NULL "
                "AND s.deleted_at IS NULL",
                (args.project,),
            ).fetchone()
        if row is None:
            logger.info(
                "Dry run: project %r does not exist yet; run with --apply to create "
                "it. Nothing was written.",
                args.project,
            )
            return
        project, baseline = row
    counts = write_baseline(
        project, baseline, tables, BASELINE_ATTRIBUTES, dry_run=not args.apply
    )
    logger.info("%s: %s", "Written" if args.apply else "Dry run (rolled back)", counts)
    if args.apply:
        logger.info("project %s, baseline %s", project, baseline)
        logger.info("Indicators: reimagina_scenario_write with scenario_id above.")


if __name__ == "__main__":
    main()
