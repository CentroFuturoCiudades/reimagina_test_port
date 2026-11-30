"""Create a project with its baseline from ``mexicali_plan_maestro/`` (Mexicali with
the master plan) and its street network H5, already in the lake.

    uv run python scripts/load_mexicali_plan_maestro.py            # dry run
    uv run python scripts/load_mexicali_plan_maestro.py --apply    # writes

The folder is built by the scripts its README lists (blocks, lots, amenities,
establishments, right_of_way .parquet, resumen.json, resumen_calles.json). The H5
must already be at ``resumen_calles.json``'s ``h5.lake_uri`` (or --h5-uri): this
script does not upload it. Settings (project, users, areas) are below. In order:

0. checks, before writing anything: the folder's files and checks
   (``resumen.json``), the H5 and the areas' files in the lake, and the tables
   ready for the writer (ids unique, parents present, geometries present);
1. creates the project in ORGANIZATION_ID (or reuses the one with that name),
   gives USERS their role, adds the AREAS it lacks and creates its baseline (or
   reuses it), in one transaction;
2. sets the project's ``road_network_uri`` to the H5;
3. writes the elements into the baseline (``baseline_writer.write_baseline``, as
   ``reimagina_baseline_write``): blocks, lots, amenities, establishments and
   right_of_way;
4. computes and writes the baseline's indicators (``reimagina_scenario_write``,
   run here as the worker would; --skip-indicators leaves it for later).

Without --apply nothing is written: step 0 runs, and when the project already
exists steps 2 and 3 run as dry runs (rolled back). The database is
REIMAGINA_POSTGRES_DSN, else the local Docker container (``LOCAL_DSN``:
postgres/postgres on localhost:5432/geodb); its host and database are logged
first. The lake needs ``az login``.

The tables get what the writer needs and the folder's parquets lack:
``source_record_ref`` (``<origin>:<id>``, origin ``actual`` or ``plan_maestro``
by the master plan's ids), the attribute columns of ``BASELINE_ATTRIBUTES`` they
miss (empty; amenities' ``capacity`` is the city's ``default_capacity``) and
establishments' ``scian_sector``. Lots whose ``land_use`` is not in the target
database's ``attribute_catalog`` (``lot``/``land_use`` ``enum_values``: the online
database has ``industrial``, a local one may not) are written without it.
"""

import argparse
import json
import logging
import multiprocessing
import os
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from load_condesa_plan_maestro import check, drop_orphans
from new_project import MEXICALI_ORG as ORGANIZATION_ID
from new_project import ZONES, run

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "data/share/lyra/plugins/reimagina-test-port"
LOCAL_DSN = "postgresql://postgres:postgres@localhost:5432/geodb?sslmode=disable"

# --------------------------------------------------------------------- settings

PROJECT = "Mexicali plan maestro v2"
DESCRIPTION = (
    "Mexicali actual (catastro, DENUE, IMIP) con el plan maestro integrado; "
    "red vial combinada."
)
BASELINE = "Base Mexicali con plan maestro"
CITY = "mexicali"

# email -> role (admin, editor or viewer). Each email must be a user already.
USERS: dict[str, str] = {"ana@example.com": "admin"}  # default user for now

# Areas of interest: (name, polygon file), in the order the web lists them.
AREAS = [
    ("Condesa", f"{ZONES}/condesa.fgb"),
    ("Extensión Condesa", f"{ZONES}/extension_condesa.fgb"),
    ("Zona Poniente", f"{ZONES}/zona_poniente.fgb"),
]

# ------------------------------------------------------------------------------

SCHEMA = "reimagina_urbano"
FILES = {
    "block": "blocks",
    "lot": "lots",
    "amenity": "amenities",
    "establishment": "establishments",
    "right_of_way": "right_of_way",
}

logger = logging.getLogger("load_mexicali_plan_maestro")


def land_uses(cur) -> set[str]:
    """The ``land_use`` values the database accepts (``attribute_catalog``)."""
    row = cur.execute(
        f"SELECT enum_values FROM {SCHEMA}.attribute_catalog "
        "WHERE element_type::text = 'lot' AND key = 'land_use'"
    ).fetchone()
    if row is None or not row[0]:
        raise SystemExit("0. attribute_catalog has no lot land_use values")
    return set(row[0])


def read_tables(
    folder: Path, plan: Path, allowed_land_uses: set[str]
) -> dict[str, gpd.GeoDataFrame]:
    """The folder's tables, ready for ``write_baseline``; lots' ``land_use`` outside
    ``allowed_land_uses`` is emptied."""
    from reimagina_test_port.ingestion.cities import CITIES
    from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES

    plan_ids = {
        i
        for name in ("blocks", "lots", "amenities", "establishments")
        for i in pd.read_parquet(plan / f"{name}.parquet", columns=["id"])["id"]
    }
    tables = {}
    for element_type, name in FILES.items():
        table = gpd.read_parquet(folder / f"{name}.parquet").to_crs(4326)
        table["id"] = table["id"].astype(str)
        table["parent_id"] = (
            table["parent_id"].astype(object).where(table["parent_id"].notna(), None)
        )
        if "source_record_ref" not in table:
            origin = (
                table["id"].isin(plan_ids).map({True: "plan_maestro", False: "actual"})
            )
            table["source_record_ref"] = origin + ":" + table["id"]
        for column in BASELINE_ATTRIBUTES[element_type]:
            if column not in table:
                table[column] = None
        tables[element_type] = table

    tables["amenity"]["capacity"] = float(CITIES[CITY].default_capacity)
    est = tables["establishment"]
    est["scian_sector"] = est["scian_code"].astype("string").str[:2]
    lots = tables["lot"]
    known = lots["land_use"].isin(allowed_land_uses) | lots["land_use"].isna()
    if not known.all():
        logger.warning(
            "0. %d lots with land_use %s, not in the database: written without it",
            int((~known).sum()),
            sorted(lots.loc[~known, "land_use"].unique()),
        )
        lots["land_use"] = lots["land_use"].where(known, None)
    drop_orphans(tables)
    check(tables)
    return tables


def preflight(folder: Path, h5_uri: str) -> None:
    """Step 0's checks of the folder and the lake; exits on the first problem."""
    from reimagina_test_port.common import lake

    missing = [
        f"{name}.parquet"
        for name in FILES.values()
        if not (folder / f"{name}.parquet").exists()
    ]
    if missing:
        raise SystemExit(f"0. {folder} lacks {missing}")
    summary = json.loads((folder / "resumen.json").read_text())
    failed = [k for k, ok in summary["verificaciones"].items() if not ok]
    if failed:
        raise SystemExit(f"0. resumen.json checks failed: {failed}")
    if not lake.exists(h5_uri):
        raise SystemExit(
            f"0. {h5_uri} is not in the lake: upload the H5 first (README, step 1)."
        )
    logger.info("0. H5 in the lake: %s", h5_uri)
    for name, uri in AREAS:
        if not lake.exists(uri):
            raise SystemExit(f"0. Area {name}: {uri} is not in the lake")
    logger.info("0. Areas: %s", [name for name, _ in AREAS])


def organization(cur, given: str | None) -> str:
    """``given``, else new_project's ORGANIZATION_ID when the database has it, else
    the organization of the oldest project (a local copy has other ids)."""
    if given:
        found = cur.execute(
            f"SELECT name FROM {SCHEMA}.organizations WHERE id = %s::uuid", (given,)
        ).fetchone()
        if found is None:
            raise SystemExit(f"No organization {given}")
        logger.info("Organization: %s (%s)", found[0], given)
        return given
    row = (
        cur.execute(
            f"SELECT id::text, name FROM {SCHEMA}.organizations WHERE id = %s::uuid",
            (ORGANIZATION_ID,),
        ).fetchone()
        or cur.execute(
            f"SELECT o.id::text, o.name FROM {SCHEMA}.projects p JOIN "
            f"{SCHEMA}.organizations o ON o.id = p.organization_id "
            "WHERE p.deleted_at IS NULL ORDER BY p.created_at LIMIT 1"
        ).fetchone()
    )
    if row is None:
        raise SystemExit("No organization found: pass --organization-id")
    logger.info("Organization: %s (%s)", row[1], row[0])
    return row[0]


def find(cur, org: str, project_name: str) -> tuple[str, str | None] | None:
    row = cur.execute(
        f"SELECT p.id::text, s.id::text FROM {SCHEMA}.projects p "
        f"LEFT JOIN {SCHEMA}.scenarios s ON s.project_id = p.id "
        "AND s.parent_scenario_id IS NULL AND s.deleted_at IS NULL "
        "WHERE p.organization_id = %s::uuid AND p.name = %s AND p.deleted_at IS NULL",
        (org, project_name),
    ).fetchone()
    return None if row is None else (row[0], row[1])


def setup(org: str, name: str, description: str, baseline_name: str) -> tuple[str, str]:
    """Step 1 in one transaction: the project's and baseline's ids."""
    import psycopg
    import shapely

    from reimagina_test_port.common import lake
    from reimagina_test_port.scenario.source import resolve_dsn

    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        found = find(cur, org, name)
        if found:
            project = found[0]
            logger.info("1. Project %s exists: %s", name, project)
        else:
            project = cur.execute(
                f"INSERT INTO {SCHEMA}.projects (organization_id, name, short_name, "
                "description) VALUES (%s::uuid, %s, %s, %s) RETURNING id::text",
                (
                    org,
                    name,
                    name.strip().lower().replace(" ", "_"),
                    description,
                ),
            ).fetchone()[0]
            logger.info("1. Project created: %s", project)
        for email, role in USERS.items():
            user = cur.execute(
                f"SELECT id FROM {SCHEMA}.users WHERE email = %s AND deleted_at IS NULL",
                (email,),
            ).fetchone()
            if user is None:
                raise SystemExit(f"1. No user with email {email}")
            cur.execute(
                f"INSERT INTO {SCHEMA}.roles (user_id, project_id, name) "
                f"VALUES (%s, %s::uuid, %s::{SCHEMA}.user_role) "
                "ON CONFLICT (user_id, project_id) DO UPDATE SET "
                "name = EXCLUDED.name, deleted_at = NULL, updated_at = now()",
                (user[0], project, role),
            )
            logger.info("1. %s: %s", email, role)
        workdir = ROOT / ".cache/areas"
        for order, (area_name, uri) in enumerate(AREAS, start=1):
            if cur.execute(
                f"SELECT 1 FROM {SCHEMA}.area_of_interest WHERE project_id = %s::uuid "
                "AND name = %s AND deleted_at IS NULL",
                (project, area_name),
            ).fetchone():
                logger.info("1. Area %s exists", area_name)
                continue
            polygons = gpd.read_file(lake.download(uri, workdir)).to_crs(4326)
            area = shapely.union_all(polygons.geometry.to_numpy())
            cur.execute(
                f'INSERT INTO {SCHEMA}.area_of_interest (project_id, name, type, "order", '
                f"geometry) VALUES (%s::uuid, %s, 'analysis'::{SCHEMA}.area_type, %s, "
                "ST_SetSRID(ST_GeomFromWKB(%s), 4326))",
                (project, area_name, order, shapely.to_wkb(area)),
            )
            logger.info("1. Area %s added", area_name)
        baseline = found[1] if found and found[1] else None
        if baseline:
            logger.info("1. Baseline exists: %s", baseline)
        else:
            baseline = cur.execute(
                f"INSERT INTO {SCHEMA}.scenarios (project_id, name) "
                "VALUES (%s::uuid, %s) RETURNING id::text",
                (project, baseline_name),
            ).fetchone()[0]
            logger.info("1. Baseline created: %s", baseline)
    return project, baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    parser.add_argument("--folder", type=Path, default=PLUGIN / "mexicali_plan_maestro")
    parser.add_argument("--plan", type=Path, default=PLUGIN / "plan_maestro")
    parser.add_argument("--h5-uri", help="default: resumen_calles.json's h5.lake_uri")
    parser.add_argument("--project", default=PROJECT, help="default: %(default)s")
    parser.add_argument("--skip-indicators", action="store_true")
    parser.add_argument(
        "--description",
        default=DESCRIPTION,
        help="project description, used when it is created",
    )
    parser.add_argument(
        "--baseline",
        default=BASELINE,
        help="baseline scenario name, used when it is created (default: %(default)s)",
    )
    parser.add_argument(
        "--organization-id",
        help="default: new_project's ORGANIZATION_ID if the database has it, else "
        "the oldest project's",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs", "rasterio", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Indicators may run in worker processes: forked, as on the Linux worker.
    if sys.platform == "darwin":
        multiprocessing.set_start_method("fork", force=True)
        os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)
    from urllib.parse import urlparse

    target = urlparse(os.environ["REIMAGINA_POSTGRES_DSN"])
    logger.info("Database: %s:%s%s", target.hostname, target.port, target.path)

    import psycopg

    from reimagina_test_port.ingestion import network
    from reimagina_test_port.ingestion.baseline_writer import write_baseline
    from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES
    from reimagina_test_port.scenario.source import resolve_dsn

    h5_uri = (
        args.h5_uri
        or json.loads((args.folder / "resumen_calles.json").read_text())["h5"][
            "lake_uri"
        ]
    )
    preflight(args.folder, h5_uri)
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        allowed = land_uses(cur)
        org = organization(cur, args.organization_id)
        found = find(cur, org, args.project)
    logger.info("0. land_use in the database: %s", sorted(allowed))
    tables = read_tables(args.folder, args.plan, allowed)
    logger.info("0. Tables: %s", {t: len(table) for t, table in tables.items()})
    if args.apply:
        project, baseline = setup(org, args.project, args.description, args.baseline)
    else:
        if not found or not found[1]:
            logger.info(
                "Dry run: project %r (or its baseline) does not exist yet; --apply "
                "creates it. Nothing was written.",
                args.project,
            )
            return
        project, baseline = found
        logger.info("Dry run over project %s, baseline %s", project, baseline)

    previous = network.set_road_network_uri(project, h5_uri, dry_run=not args.apply)
    logger.info("2. road_network_uri: %s -> %s", previous, h5_uri)

    counts = write_baseline(
        project, baseline, tables, BASELINE_ATTRIBUTES, dry_run=not args.apply
    )
    by_type = counts.pop("by_type")
    logger.info("3. %s: %s", "Written" if args.apply else "Dry run", counts)
    logger.info("3. In the baseline: %s", by_type)

    if not args.apply:
        logger.info("Dry run: everything rolled back.")
        return
    if args.skip_indicators:
        logger.info(
            "4. Skipped: reimagina_scenario_write with scenario_id %s", baseline
        )
    else:
        logger.info("4. Indicators")
        run(
            "reimagina_scenario_write",
            {"scenario_id": baseline},
            ROOT / ".cache/baseline" / CITY,
        )
    logger.info("Done: project %s, baseline %s", project, baseline)


if __name__ == "__main__":
    main()
