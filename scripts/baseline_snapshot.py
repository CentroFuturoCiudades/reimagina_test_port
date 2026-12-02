"""Copy a written baseline, or a fork of it, to another database through Parquet files.

    uv run python scripts/baseline_snapshot.py export SCENARIO_ID FOLDER
    uv run python scripts/baseline_snapshot.py export-fork SCENARIO_ID FOLDER
    uv run python scripts/baseline_snapshot.py check FOLDER
    uv run python scripts/baseline_snapshot.py load FOLDER [--user EMAIL:ROLE ...]
        [--project-name NAME] [--organization-id ID] [--add-missing] [--extend-enums]
        [--allow-other-revision] [--apply]
    uv run python scripts/baseline_snapshot.py load-fork FOLDER BASELINE_ID
        [--name NAME] [--add-missing] [--extend-enums] [--allow-other-revision] [--apply]

``export`` and ``export-fork`` read from the database of REIMAGINA_POSTGRES_DSN;
``check``, ``load`` and ``load-fork`` work on it (``check`` only reads).
``load`` creates a new project with the baseline; ``load-fork`` a new fork of
BASELINE_ID, a baseline loaded from the fork's source baseline. Both roll back
unless ``--apply``. See ``ingestion/baseline_snapshot.py``.

After loading into an environment whose API caches baselines, restart the API:
the cache keys on the scenario's jobs, and this load runs none.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import psycopg

from reimagina_test_port.ingestion import baseline_snapshot as snapshot
from reimagina_test_port.scenario.source import resolve_dsn


def _catalog_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--add-missing", action="store_true",
                        help="insert the catalog rows the target lacks")  # fmt: skip
    parser.add_argument("--extend-enums", action="store_true",
                        help="append the enum values the target lacks")  # fmt: skip
    parser.add_argument("--allow-other-revision", action="store_true")
    parser.add_argument(
        "--apply", action="store_true", help="commit (default: dry run)"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("export", "baseline → folder"),
        ("export-fork", "fork → folder"),
    ):
        export = commands.add_parser(name, help=help_text)
        export.add_argument("scenario_id")
        export.add_argument("folder", type=Path)
    check = commands.add_parser("check", help="compare the target's catalogs")
    check.add_argument("folder", type=Path)
    load = commands.add_parser("load", help="folder → new project")
    load.add_argument("folder", type=Path)
    load.add_argument("--user", action="append", default=[], metavar="EMAIL:ROLE")
    load.add_argument("--project-name")
    load.add_argument("--organization-id", help="default: the snapshot's")
    _catalog_options(load)
    load_fork = commands.add_parser("load-fork", help="folder → new fork of a baseline")
    load_fork.add_argument("folder", type=Path)
    load_fork.add_argument("baseline_id")
    load_fork.add_argument("--name", help="default: the snapshot's")
    _catalog_options(load_fork)
    args = parser.parse_args()
    dsn = resolve_dsn()

    if args.command in ("export", "export-fork"):
        export = (
            snapshot.export_baseline
            if args.command == "export"
            else snapshot.export_fork
        )
        manifest = export(dsn, args.scenario_id, args.folder)
        print(
            json.dumps({k: manifest[k] for k in ("alembic_revision", "rows")}, indent=2)
        )
    elif args.command == "check":
        manifest = snapshot.read_manifest(args.folder)
        with psycopg.connect(dsn) as conn, conn.cursor() as cur:
            conn.read_only = True
            revision = cur.execute(
                f"SELECT version_num FROM {snapshot.SCHEMA}.alembic_version"
            ).fetchone()[0]
            problems = snapshot.catalog_differences(cur, args.folder)
        print(
            f"Alembic: {revision} here, {manifest['alembic_revision']} in the snapshot"
        )
        print("\n".join(f"- {p}" for p in problems) or "Catalogs match.")
        sys.exit(1 if problems or revision != manifest["alembic_revision"] else 0)
    elif args.command == "load-fork":
        result = snapshot.load_fork(
            dsn, args.folder, args.baseline_id, name=args.name,
            add_missing=args.add_missing, extend_enums=args.extend_enums,
            allow_other_revision=args.allow_other_revision,
            dry_run=not args.apply,
        )  # fmt: skip
        print(json.dumps(result, indent=2))
    else:
        users = []
        for spec in args.user:
            email, _, role = spec.partition(":")
            users.append((email, role or "admin"))
        result = snapshot.load_baseline(
            dsn, args.folder, users=users, project_name=args.project_name,
            organization_id=args.organization_id,
            add_missing=args.add_missing, extend_enums=args.extend_enums,
            allow_other_revision=args.allow_other_revision,
            dry_run=not args.apply,
        )  # fmt: skip
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
